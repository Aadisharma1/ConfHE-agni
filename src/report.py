import json
from .experiment import CLASSES, REFERENCE, atomic, save_json


def comparison(root):
    baseline = json.loads((REFERENCE / 'confhe_v4_summary.json').read_text(encoding='utf-8'))
    out = {}
    lines = ['# Frozen ConfHE v4 comparison', '',
             '20 splits. Inflation uses the Softmax LAC baseline for each backbone. PASS requires all splits applicable, coverage >= 1 - alpha and inflation <= 10%.',
             '', '| Dataset | Backbone | Top-1 | Balanced acc | AUROC | T | M-pair | OOD fraction |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    gates = ['', '| Dataset | Alpha | eps | Method | ResNet-18 cov / size / inflation / gate | DenseNet-121 cov / size / inflation / gate |',
             '|---|---:|---:|---|---|---|']

    def fmt(x):
        return 'NA' if x is None else f'{x:.6g}'

    def cell(row):
        metrics = [fmt(row[k]) for k in ('coverage', 'mean_set_size', 'inflation_pct')]
        return ' / '.join(metrics + ['PASS' if row['primary_pass'] else 'FAIL'])

    for name in CLASSES:
        path = root / name / 'evaluation.json'
        if not path.is_file():
            continue
        dense = json.loads(path.read_text(encoding='utf-8'))
        dense.pop('evaluations')
        res = baseline['datasets'][name]
        out[name] = {'resnet18': res, 'densenet121': dense}
        for model, result in out[name].items():
            scores = result['model_metrics']
            vals = [scores[k] for k in ('top1_acc', 'balanced_acc', 'macro_auroc')]
            vals.extend(result[k] for k in ('T_cal', 'M_pair', 'pair_ood_fraction'))
            lines.append('| ' + ' | '.join([name, model, *map(fmt, vals)]) + ' |')
        for a, b in zip(res['summary'], dense['summary'], strict=True):
            if any(a[k] != b[k] for k in ('alpha', 'eps_s', 'method')):
                raise ValueError('Misaligned evaluator rows')
            gates.append(f"| {name} | {a['alpha']} | {a['eps_s']} | {a['method']} | {cell(a)} | {cell(b)} |")
    save_json(root / 'backbone2_summary.json', out)
    with atomic(root / 'backbone2_summary.md') as path:
        path.write_text('\n'.join(lines + gates) + '\n', encoding='utf-8')
