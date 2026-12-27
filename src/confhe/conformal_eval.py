"""Finite-sample split conformal prediction primitives."""
import math
import numpy as np


def fit_temperature(validation_logits, validation_labels):
    """Minimize validation NLL over positive temperatures."""
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    logits = np.asarray(validation_logits, dtype=np.float64)
    labels = np.asarray(validation_labels, dtype=int).reshape(-1)
    if logits.ndim != 2 or not len(logits) or len(labels) != len(logits):
        raise ValueError("Expected aligned validation logits and labels")
    if not np.isfinite(logits).all() or np.any((labels < 0) | (labels >= logits.shape[1])):
        raise ValueError("Invalid validation logits or labels")

    def nll(log_temperature):
        scaled = logits * np.exp(-log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))

    result = minimize_scalar(nll, bounds=(-5, 5), method="bounded")
    if not result.success:
        raise RuntimeError("Validation temperature fit failed")
    return float(np.exp(result.x))


def center_logits(scaled_logits):
    values = np.asarray(scaled_logits, dtype=np.float64)
    return values - values.mean(axis=1, keepdims=True)


def squared_exponential(centered, polynomial, squarings):
    """Evaluate a quartic with two product levels, then repeatedly square."""
    argument = centered / (2 ** squarings)
    constant, linear, quadratic, cubic, quartic = polynomial.coef
    square = argument * argument
    value = constant + linear * argument + square * (quadratic + cubic * argument + quartic * square)
    for _ in range(squarings):
        value = value * value
    return value


def fit_public_parameters(validation_logits, validation_labels):
    """Fit all public constants from the official validation split."""
    temperature = fit_temperature(validation_logits, validation_labels)
    scaled = np.asarray(validation_logits, dtype=np.float64) / temperature
    centered = center_logits(scaled)
    bound = max(float(np.quantile(np.abs(centered), .995)), 1e-6)
    margins = scaled.max(axis=1, keepdims=True) - scaled
    margin_clip = max(float(np.quantile(margins, .90)), 1e-6)
    clipped = np.clip(centered, -bound, bound)
    fits = {}
    for squarings in (2, 3):
        scale = 2 ** squarings
        radius = bound / scale
        polynomial = np.polynomial.Chebyshev.interpolate(
            np.exp, 4, domain=[-radius, radius]
        ).convert(kind=np.polynomial.Polynomial)
        # The relative error extrema lie at endpoints or roots of P' - P.
        roots = (polynomial.deriv() - polynomial).roots()
        interior = roots.real[(np.abs(roots.imag) < 1e-10) & (np.abs(roots.real) <= radius)]
        points = np.concatenate(([-bound, bound], scale * interior, np.linspace(-bound, bound, 10001)))
        approximation = squared_exponential(points, polynomial, squarings)
        empirical = float(np.max(np.abs(approximation / np.exp(points) - 1)))
        # Chebyshev-node interpolation remainder, compounded through squaring.
        base_error = np.exp(2 * radius) * radius ** 5 / (16 * math.factorial(5))
        certified = float(np.expm1(scale * np.log1p(base_error)) + 1e-12)
        if not np.isfinite(certified):
            raise ValueError(f"Validation bound B={bound:.6g} is too wide for k={squarings}")
        values = squared_exponential(clipped, polynomial, squarings)
        fits[squarings] = {
            "polynomial": polynomial,
            "eta_e": empirical,
            "eta_bound": max(empirical + 1e-12, certified),
            "U_norm": float(np.quantile(values.sum(axis=1), .995)),
            "ct_ct_depth": 2 + squarings,
        }
    return {"T_cal": temperature, "B": bound, "M_clip": margin_clip, "fits": fits}


def division_free_exp_margin(exponentials, quantile, eta, u_norm):
    """Preserve exact LAC inclusions within the fitted domain."""
    # When the bound is at least one, a zero threshold includes every class.
    adjusted_probability = max(0., (1 - eta) / (1 + eta)) * (1 - quantile)
    return (exponentials - adjusted_probability * exponentials.sum(axis=1, keepdims=True)) / u_norm


def softmax_lac(logits):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError('Expected finite two-dimensional logits')
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return 1 - exp / exp.sum(axis=1, keepdims=True)

def margin_df(logits, max_margin, *, clip=False):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all() or not np.isfinite(max_margin) or max_margin <= 0:
        raise ValueError('Expected finite logits and positive public max_margin')
    result = (z.max(axis=1, keepdims=True) - z) / max_margin
    if clip:
        return np.minimum(result, 1.)
    if np.any(result > 1):
        raise ValueError('Public max_margin does not bound observed margins')
    return result

def conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not len(scores) or not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError('Finite nonempty scores and 0 < alpha < 1 required')
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return float('inf') if rank > len(scores) else float(np.partition(scores, rank - 1)[rank - 1])

def evaluate_sets(scores, labels, threshold):
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if scores.ndim != 2 or len(scores) != len(labels) or np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError('Invalid scores or labels')
    included = scores <= threshold
    size = included.sum(axis=1)
    singleton = size == 1
    correct = included[np.arange(len(labels)), labels]
    return {'coverage': float(correct.mean()), 'mean_set_size': float(size.mean()),
            'abstention_rate': float((~singleton).mean()),
            'selective_accuracy': float(correct[singleton].mean()) if singleton.any() else None}
