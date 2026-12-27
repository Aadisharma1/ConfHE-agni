import json
import sys
import pytest
from src.confhe.run_v4 import replay
from src.experiment import REFERENCE, CLASSES


@pytest.mark.parametrize('dataset', CLASSES)
def test_exact_frozen_resnet18(dataset):
    reference = json.loads((REFERENCE / 'confhe_v4_summary.json').read_text(encoding='utf-8'))
    actual, rows = replay(dataset, REFERENCE / (dataset + '.npz'), seed=reference['seed'])
    assert len(rows) == 240
    expected = reference['datasets'][dataset]
    if sys.platform == 'linux':
        # The validation NLL minimizer differs by <8e-14 on the Linux 3.12 replay.
        assert actual.pop('T_cal') == pytest.approx(expected.pop('T_cal'), rel=0, abs=1e-12)
    assert json.loads(json.dumps(actual, allow_nan=False)) == expected
