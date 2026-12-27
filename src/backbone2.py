"""DenseNet-121, validation-only selection and deferred test extraction."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import DenseNet121_Weights, densenet121

from .data import source
from .experiment import CLASSES, ROOT, atomic, save_json
from .resources import GIB, verify_cuda, watch_memory


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(data, cfg, epoch=None):
    generator = torch.Generator().manual_seed(cfg['seed'] + (epoch or 0))
    return DataLoader(data, batch_size=cfg['batch'], shuffle=epoch is not None,
                      num_workers=cfg['workers'], generator=generator, worker_init_fn=seed_worker,
                      pin_memory=not cfg['smoke'])


def normalize(images, device):
    x = images.to(device, non_blocking=True).float().div_(255)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return x.sub_(mean).div_(std)


@torch.inference_mode()
def predict(model, data, cfg, device):
    model.eval()
    y, z = [], []
    for images, labels in loader(data, cfg):
        z.append(model(normalize(images, device)).cpu())
        y.append(labels)
    logits = torch.cat(z)
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite logits')
    return logits.numpy(), torch.cat(y).numpy()


def fit(model, train, val, cfg, device, checkpoint, resume):
    classes = CLASSES[cfg['dataset']]
    counts = torch.bincount(train.labels, minlength=classes).clamp_min(1)
    weight = (len(train) / (classes * counts)).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    start, best, correct, selected = 0, None, -1, None
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['config'] != cfg:
            raise ValueError('Checkpoint configuration mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, best, correct, selected = (state[k] for k in ('epoch', 'best', 'correct', 'selected'))
        del state
    for epoch in range(start, cfg['epochs']):
        # Epoch-indexed seeding makes restarts independent of previous iterator construction.
        seed_all(cfg['seed'] + epoch)
        model.train()
        batches = 0
        for images, labels in loader(train, cfg, epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                logits = model(normalize(images, device))
                loss = nn.functional.cross_entropy(logits, labels.to(device), weight=weight)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            batches += 1
            if device == 'cuda' and torch.cuda.max_memory_reserved() > 34 * GIB:
                raise MemoryError('CUDA reservation exceeded 34 GiB')
        z, y = predict(model, val, cfg, device)
        score = int((z.argmax(1) == y).sum())
        if score > correct:
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            correct, selected = score, epoch + 1
        with atomic(checkpoint) as tmp:
            torch.save(dict(config=cfg, epoch=epoch+1, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), best=best,
                            correct=correct, selected=selected), tmp)
        print(f"{cfg['dataset']} epoch={epoch+1} train_batches={batches} selected_epoch={selected}", flush=True)
    model.load_state_dict(best)
    return selected


def train_and_extract(model, get_split, cfg, device, directory, resume):
    train, val = get_split('train'), get_split('val')
    selected = fit(model, train, val, cfg, device, directory / 'checkpoint.pt', resume)
    del train
    val_logits, val_labels = predict(model, val, cfg, device)
    test_logits, test_labels = predict(model, get_split('test'), cfg, device)
    with atomic(directory / 'logits.npz') as tmp, tmp.open('wb') as f:
        np.savez_compressed(f, logits=test_logits, labels=test_labels,
                            val_logits=val_logits, val_labels=val_labels,
                            selected_epoch=selected, config=json.dumps(cfg, sort_keys=True))
    return selected


def run(cfg, root, resume):
    name = cfg['dataset']
    directory = root / name
    smoke = cfg['smoke']
    cache = directory / 'logits.npz'
    done = directory / 'complete.json'
    if resume and cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            if json.loads(str(arrays['config'])) != cfg:
                raise ValueError('Logit configuration mismatch')
            selected = int(arrays['selected_epoch'])
            for key in ('logits', 'labels', 'val_logits', 'val_labels'):
                if not np.isfinite(arrays[key]).all():
                    raise ValueError('Invalid logit cache')
        if done.exists() and (directory / 'evaluation.json').exists():
            if json.loads(done.read_text())['config'] != cfg:
                raise ValueError('Completion configuration mismatch')
            print(f'{name} SKIP completed --resume train_batches=0', flush=True)
            return
    else:
        if not resume and directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'{directory} is not empty. Use --resume or a fresh --output')
        seed_all(cfg['seed'])
        device = 'cpu' if smoke else 'cuda'
        fresh = not (resume and (directory / 'checkpoint.pt').exists())
        weights = DenseNet121_Weights.DEFAULT if fresh and not smoke else None
        model = densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, CLASSES[name])
        model.to(device)
        selected = train_and_extract(model, source(name, smoke, cfg['seed']), cfg, device, directory, resume)
        del model
        if not smoke:
            torch.cuda.empty_cache()
    from .confhe.run_v4 import replay
    stats, rows = replay(name, cache, seed=cfg['seed'], smoke=smoke)
    save_json(directory / 'evaluation.json', dict(stats, evaluations=rows, config=cfg, selected_epoch=selected))
    save_json(done, dict(config=cfg, selected_epoch=selected, rows=len(rows)))
    print(f"{name} DenseNet-121 {'smoke' if smoke else 'CUDA'} complete rows={len(rows)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', '--smoke-test', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dataset', choices=CLASSES)
    p.add_argument('--workers', type=int, choices=range(5), default=2)
    p.add_argument('--output', type=Path, default=ROOT / 'results')
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.smoke:
        verify_cuda()
        watch_memory()
    root = args.output / 'smoke' if args.smoke else args.output
    names = [args.dataset] if args.dataset else (['pathmnist'] if args.smoke else list(CLASSES))
    for name in names:
        cfg = dict(dataset=name, seed=0, epochs=1 if args.smoke else (3 if name == 'pathmnist' else 5),
                   workers=0 if args.smoke else args.workers, batch=4 if args.smoke else 32,
                   smoke=args.smoke, model='densenet121')
        run(cfg, root, args.resume)
        if not args.smoke:
            from .report import comparison
            comparison(root)


if __name__ == '__main__':
    main()
