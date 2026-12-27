import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

def evaluate_classification(labels, probabilities):
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probabilities)
    if p.ndim != 2 or len(y) != len(p) or p.shape[1] < 2:
        raise ValueError('Expected labels (N,) and probabilities (N,C), C >= 2')
    if not len(y) or not np.isfinite(p).all():
        raise ValueError('Expected nonempty finite probabilities')
    pred = p.argmax(axis=1)
    result = {'top1_acc': float(accuracy_score(y, pred)),
              'balanced_acc': float(balanced_accuracy_score(y, pred)),
              'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0))}
    try:
        result['macro_auroc'] = float(roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class='ovr', average='macro'))
    except ValueError:
        result['macro_auroc'] = None
    if result['macro_auroc'] is not None and not np.isfinite(result['macro_auroc']):
        result['macro_auroc'] = None
    if p.shape[1] == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        result['sensitivity'] = float(tp / (tp + fn)) if tp + fn else None
        result['specificity'] = float(tn / (tn + fp)) if tn + fp else None
    return result
