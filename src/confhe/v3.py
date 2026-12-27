import numpy as np

def pairwise_differences(logits, scale):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2 or not np.isfinite(z).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Expected finite logits and positive finite scale')
    diff = (z[:, None, :] - z[:, :, None]) / scale
    return diff[:, ~np.eye(z.shape[1], dtype=bool)].reshape(len(z), z.shape[1], z.shape[1]-1)

def fit_pair_scale(train_val_logits):
    z = np.asarray(train_val_logits, dtype=np.float64)
    if z.ndim != 2 or len(z) == 0 or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError('Expected finite train/validation logits')
    return max(1.25 * float(np.ptp(z, axis=1).max()), 1e-12)

def client_decode(indicators):
    """Decode only finite indicator vectors. No logits or domain input accepted."""
    x = np.asarray(indicators, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('indicators must be a finite (N,C) array in [0,1]')
    return x >= .5
