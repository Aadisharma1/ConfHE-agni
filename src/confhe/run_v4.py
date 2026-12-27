"""Local FP64 evaluation of v4 asymmetric thresholds on cached logits."""
import hashlib
import json
from src.experiment import COUNTS, CLASSES, REFERENCE
import numpy as np
from src.common.metrics import evaluate_classification
from .conformal_eval import fit_public_parameters, softmax_lac, margin_df, conformal_quantile, evaluate_sets
from .v3 import fit_pair_scale, pairwise_differences, client_decode
from .v4 import certificate, conservative_quantile_v4, online_threshold, pairwise_indicator_v4

def evaluate(logits, labels, public, seed=0, splits=20, *, bounds=None):
    z=np.asarray(logits,dtype=np.float64)/public['T_cal']
    labels=np.asarray(labels,dtype=int).reshape(-1)
    if z.ndim != 2 or len(labels)!=len(z) or np.any((labels<0)|(labels>=z.shape[1])):
        raise ValueError('invalid logits or labels')
    pairs=pairwise_differences(z,public['M_pair'])
    scores=pairs.max(axis=2)
    oracle=softmax_lac(z)
    legacy=margin_df(z,public['M_clip'],clip=True)
    rng=np.random.default_rng(seed); rows=[]
    for split in range(splits):
        indices=rng.permutation(len(labels)); cal,test=np.split(indices,[len(indices)//2])
        cal_ood=float(np.mean(np.abs(pairs[cal])>1)); test_ood=float(np.mean(np.abs(pairs[test])>1))
        for alpha in (.1,.05):
            q_exact=conformal_quantile(scores[cal,labels[cal]],alpha)
            q_oracle=conformal_quantile(oracle[cal,labels[cal]],alpha)
            q_legacy=conformal_quantile(legacy[cal,labels[cal]],alpha)
            baseline=evaluate_sets(oracle[test],labels[test],q_oracle)
            try:
                quant=conservative_quantile_v4(scores[cal,labels[cal]],alpha,bounds=bounds)
            except ValueError as exc:
                quant={'q_hi':None,'include_all':False,'reason':str(exc),'rotations':None}
            for eps in (1e-4,1e-3):
                if quant['include_all']:
                    threshold={'q_cal':None,'q_online':None,'include_all':True,'reason':quant['reason']}
                elif quant['q_hi'] is None:
                    threshold={'q_cal':None,'q_online':None,'include_all':False,'reason':quant['reason']}
                else:
                    threshold=online_threshold(quant['q_hi'],z.shape[1],eps,bounds=bounds)
                included=None
                if threshold['include_all']:
                    included=np.ones_like(oracle[test],dtype=bool)
                elif threshold['q_online'] is not None:
                    try: included=client_decode(pairwise_indicator_v4(z[test],public['M_pair'],threshold['q_online']))
                    except ValueError: pass
                signed = evaluate_sets(~included,labels[test],0) if included is not None else None
                for method,metrics in [('softmax_lac',baseline),('margin_df_legacy',evaluate_sets(legacy[test],labels[test],q_legacy)),('signed_pairwise_df',signed)]:
                    denom=baseline['mean_set_size']
                    row={'split':split,'alpha':alpha,'eps_s':eps,'method':method,'metrics':metrics,
                         'inflation_pct':100*(metrics['mean_set_size']/denom-1) if metrics and denom else None}
                    if method=='signed_pairwise_df':
                        row.update({'q_hi':quant['q_hi'],**threshold,'quantile_rotations':quant['rotations'],
                            'output_set_digest':hashlib.sha256(included.tobytes()).hexdigest() if included is not None else None,
                            'q_hi_minus_exact':(quant['q_hi']-q_exact) if quant['q_hi'] is not None else None,
                            'slack':(threshold['q_online']-quant['q_hi']) if quant['q_hi'] is not None and threshold['q_online'] is not None else None,
                            'observed_lower_bound':(quant['q_hi']+(1+abs(quant['q_hi']))*.0035>=q_exact) if quant['q_hi'] is not None else None,
                            'calibration_pair_ood':cal_ood,'test_pair_ood':test_ood,
                            'guarantee_applicable':bool(included is not None and (threshold['include_all'] or (cal_ood==0 and test_ood==0)))})
                    rows.append(row)
    return rows,float(np.mean(np.abs(pairs)>1))

def summarize(rows):
    groups={}
    for row in rows: groups.setdefault((row['method'],row['alpha'],row['eps_s']),[]).append(row)
    out=[]
    for (method,alpha,eps),group in groups.items():
        available=[r for r in group if r['metrics'] is not None]
        def mean(items):
            data=[float(x) for x in items if x is not None]
            return float(np.mean(data)) if data else None
        coverage=mean(r['metrics']['coverage'] for r in available)
        inflation=mean(r['inflation_pct'] for r in available)
        applicable=len(available)==len(group) and (method!='signed_pairwise_df' or all(r.get('guarantee_applicable',False) for r in group))
        out.append({'method':method,'alpha':alpha,'eps_s':eps,'coverage':coverage,
            'mean_set_size':mean(r['metrics']['mean_set_size'] for r in available),
            'inflation_pct':inflation,'selective_accuracy':mean(r['metrics']['selective_accuracy'] for r in available),
            'mean_slack':mean(r.get('slack') for r in group),
            'max_slack':max((r['slack'] for r in group if r.get('slack') is not None),default=None),
            'available_splits':len(available),'total_splits':len(group),'guarantee_applicable':applicable,
            'primary_pass':bool(applicable and coverage is not None and coverage>=1-alpha and inflation is not None and inflation<=10)})
    return out


def replay(dataset, path, seed=0, smoke=False):
    with np.load(path, allow_pickle=False) as cache:
        logits, labels = cache['logits'], cache['labels']
        val, vl = cache['val_logits'], cache['val_labels']
    for x, y, n in ((val, vl, COUNTS[dataset][1]), (logits, labels, COUNTS[dataset][2])):
        if (x.shape != (len(y), CLASSES[dataset]) or (not smoke and n != len(x))
                or not np.isfinite(x).all()):
            raise ValueError("Invalid split or class count")
    public = fit_public_parameters(val, vl)
    public['M_pair'] = fit_pair_scale(val/public['T_cal'])
    if smoke:
        # Only synthetic runs reuse the saved certificate. Regression tests regenerate it.
        frozen = json.loads((REFERENCE / 'confhe_v4_summary.json').read_text(encoding='utf-8'))
        bounds = frozen['datasets'][dataset]['certificate']
        bounds['online'] = {int(c): entry for c, entry in bounds['online'].items()}
    else:
        bounds = certificate()
    rows, ood = evaluate(logits, labels, public, seed, 2 if smoke else 20, bounds=bounds)
    model = evaluate_classification(labels, 1-softmax_lac(logits/public['T_cal']))
    return {
        'dataset': dataset, 'T_cal': public['T_cal'], 'M_pair': public['M_pair'],
        'pair_ood_fraction': ood, 'model_metrics': model, 'certificate': bounds,
        'path_top1_gate': bool(model['top1_acc'] > .88) if dataset == 'pathmnist' else None,
        'scope': 'FP64 simulation, plaintext count controller, precomputed calibration scores; CKKS and floating-point error bounds assumed, not established',
        'summary': summarize(rows)
    }, rows
