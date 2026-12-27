import json
from src.experiment import REFERENCE, CLASSES, save_json
from src.report import comparison
from src.serial import stats


def test_render_all_methods_from_frozen_fixture(tmp_path):
    reference = json.loads((REFERENCE / 'confhe_v4_summary.json').read_text(encoding='utf-8'))
    for name in CLASSES:
        save_json(tmp_path/name/'evaluation.json', dict(reference['datasets'][name], evaluations=[]))
    comparison(tmp_path)
    comparison_json = json.loads((tmp_path/'backbone2_summary.json').read_text())
    md = (tmp_path/'backbone2_summary.md').read_text(encoding='utf-8')
    for name in CLASSES:
        assert comparison_json[name]['resnet18'] == reference['datasets'][name]
        assert comparison_json[name]['densenet121'] == comparison_json[name]['resnet18']
    assert md.count('signed_pairwise_df') == 12 and md.count('softmax_lac') == 12


def test_nearest_rank_and_population_std():
    assert stats([4, 2]) == dict(median=3, mean=3, std=1, p95=4)
    assert stats(list(range(1, 21)))['p95'] == 19
