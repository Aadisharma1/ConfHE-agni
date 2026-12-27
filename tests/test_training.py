import numpy as np
import pytest
import torch
from torch import nn
from src import backbone2 as b
from src.data import source


def config(epochs=2):
    return dict(dataset='dermamnist', smoke=True, workers=0, batch=4, seed=12, epochs=epochs)


def model():
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.1), nn.Linear(3, 7))


def test_no_test_before_selection_and_test_mutation_invariance(tmp_path, monkeypatch):
    cfg = config()
    get_split = source('dermamnist', True, cfg['seed'])
    original = b.fit
    events = []
    def selecting(*args, **kwargs):
        events.append('fit')
        chosen = original(*args, **kwargs)
        events.append('frozen')
        return chosen
    monkeypatch.setattr(b, 'fit', selecting)
    snapshots = []
    for index in (0, 1):
        events.clear()
        def guarded(split):
            if split == 'test':
                assert events == ['train', 'val', 'fit', 'frozen']
            events.append(split)
            data = get_split(split)
            if split == 'test' and index:
                data.tensors[0].zero_()
                data.tensors[1].fill_(0)
            return data
        b.seed_all(12)
        net = model()
        location = tmp_path / str(index)
        chosen = b.train_and_extract(net, guarded, cfg, 'cpu', location, False)
        with np.load(location / 'logits.npz') as cache:
            snapshots.append((chosen, net.state_dict(), cache['val_logits'], cache['logits']))
        assert events[-1] == 'test'
    first, second = snapshots
    assert first[0] == second[0]
    assert all(torch.equal(first[1][k], second[1][k]) for k in first[1])
    assert np.array_equal(first[2], second[2])
    assert not np.array_equal(first[3], second[3])


def test_interrupted_checkpoint_is_deterministic(tmp_path, monkeypatch):
    cfg = config()
    get_split = source('dermamnist', True, cfg['seed'])
    train, val = get_split('train'), get_split('val')
    b.seed_all(23)
    ref = model()
    b.fit(ref, train, val, cfg, 'cpu', tmp_path/'full.pt', False)
    b.seed_all(23)
    interrupted = model()
    original = b.loader
    def interrupt(data, cfg, epoch=None):
        if epoch == 1:
            raise InterruptedError()
        return original(data, cfg, epoch)
    monkeypatch.setattr(b, 'loader', interrupt)
    checkpoint = tmp_path/'restart.pt'
    with pytest.raises(InterruptedError):
        b.fit(interrupted, train, val, cfg, 'cpu', checkpoint, False)
    monkeypatch.setattr(b, 'loader', original)
    resumed = model()
    b.fit(resumed, train, val, cfg, 'cpu', checkpoint, True)
    for key, value in ref.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
    complete, restored = [torch.load(p, weights_only=True) for p in (tmp_path/'full.pt', checkpoint)]
    assert all(torch.equal(restored['model'][k], v) for k, v in complete['model'].items())
    with pytest.raises(ValueError, match='configuration'):
        b.fit(resumed, train, val, config(3), 'cpu', checkpoint, True)


def test_no_cuda_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='cu128'):
        b.verify_cuda()
