"""Asymmetric-margin FP64 research simulator with rational range certificates.

Guarantees are conditional on score and polynomial input domains, a bounded
score error, and a bounded raw count error. Ciphertext noise is not simulated.
"""
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from .quantile_sim import MINIMAX_STAGES, sign7, rotate_add_sum
from .v3 import pairwise_differences

# Extra first stage increases transition slope without altering v3 coefficients.
STAGES = (MINIMAX_STAGES[0],) + MINIMAX_STAGES
ONLINE_STAGES = MINIMAX_STAGES
TAU_BS = .0035
EPS_COUNT = .05
EPS_ONLINE = .0001
# Conservative rational upper bounds, not claimed to be the exact minima.
A1 = {2: .000001, 7: .00189, 9: .00213}
A1_LOWER = {2: .00000038, 7: .001884, 9: .002118}

def sign_v4(x):
    for stage in STAGES:
        x = sign7(x, stage)
    return x

def sign_online_v4(x):
    for stage in ONLINE_STAGES:
        x = sign7(x, stage)
    return x

@lru_cache(maxsize=32)
def certify_interval(lo_text, hi_text, kind='bs'):
    """Rational Bernstein enclosure of the composed sign on an interval.

    Decimal coefficients and endpoints are exact rationals. Stage bounds are
    rounded outward onto a 2^-48 grid. No floating-point or CKKS error is included.
    """
    lo, hi = Fraction(lo_text), Fraction(hi_text)
    if lo > hi or lo < -1 or hi > 1:
        raise ValueError('invalid polynomial input interval')
    denominator = 1 << 48
    if kind not in ('bs','online'):
        raise ValueError('unknown sign circuit')
    for stage in STAGES if kind == 'bs' else ONLINE_STAGES:
        coeff = [Fraction(0),Fraction(str(stage[0])),0,Fraction(str(stage[1])),0,
                 Fraction(str(stage[2])),0,Fraction(str(stage[3]))]
        coeff = [v/Fraction('1.000001') for v in coeff]
        low, high = None, None
        for sub in range(128):
            left=lo+(hi-lo)*sub/128; width=(hi-lo)/128
            power=[sum(coeff[j]*math.comb(j,i)*left**(j-i)*width**i for j in range(i,8)) for i in range(8)]
            bern=[sum(power[i]*Fraction(math.comb(j,i),math.comb(7,i)) for i in range(j+1)) for j in range(8)]
            mn,mx=min(bern),max(bern)
            low=mn if low is None else min(low,mn)
            high=mx if high is None else max(high,mx)
        lo=Fraction((low*denominator).__floor__(), denominator)
        hi=Fraction(-((-high*denominator).__floor__()), denominator)
    return lo, hi

@lru_cache(maxsize=1)
def certificate():
    lower, upper = certify_interval(str(TAU_BS),'1')
    all_lower, all_upper = certify_interval('-1','1')
    on_all_lower, on_all_upper = certify_interval('-1','1','online')
    negative_lower, negative_upper = certify_interval('-1','-0.0001','online')
    online_low, online_high = certify_interval('0.005','1','online')
    delta = max(abs(1-(1+lower)/2), abs(1-(1+upper)/2))
    online = {}
    for classes,a in A1.items():
        sign_lower,_ = certify_interval(str(a),'1','online')
        _,point_upper = certify_interval(str(A1_LOWER[classes]),str(A1_LOWER[classes]),'online')
        indicator_lower = (1+sign_lower)/2
        online[classes]={'a1':a,'indicator_lower':float(indicator_lower),
                         'lower_bound':A1_LOWER[classes],
                         'lower_bound_certified':((1+point_upper)/2)**(classes-1) <= Fraction('0.5001'),
                         'product_margin_certified':indicator_lower**(classes-1) > Fraction('0.5001')}
    return {'tau_bs':TAU_BS, 'delta_bs':float(delta)+1e-15,
            'indicator_bounded':all_lower>=-1 and all_upper<=1,
            'online_indicator_bounded':on_all_lower>=-1 and on_all_upper<=1,
            'negative_band_certified':(1+negative_upper)/2 < Fraction('0.4999'),
            'tau_on':.005,
            'delta_on':float(max(abs(1-(1+online_low)/2),abs(1-(1+online_high)/2)))+1e-15,
            'online_ct_ct_depth':3*len(ONLINE_STAGES),
            'online':online, 'ct_ct_depth':3*len(STAGES),
            'scope':'exact-rational polynomial range in real arithmetic; excludes FP64 and CKKS errors'}

def conservative_quantile_v4(scores, alpha, eps_count=EPS_COUNT, rounds=12, count_errors=None, *, bounds=None):
    """Return conservative upper bracket without exact order statistic access.

    If a bisection midpoint would fall below q_exact - tau*(1+|mid|),
    its certified count plus bounded error is strictly below k_safe, so it
    cannot replace the upper bracket. Since g(t)=t+tau*(1+|t|) is increasing
    for tau<1, every accepted upper bracket obeys g(hi)>=q_exact.
    This argument assumes score and count error bounds and real arithmetic.
    """
    x=np.asarray(scores,dtype=np.float64).reshape(-1)
    if not len(x) or not np.isfinite(x).all() or np.any(np.abs(x)>1):
        raise ValueError('calibration scores outside [-1,1]')
    if not 0<alpha<1 or not np.isfinite(eps_count) or eps_count < 0 or rounds<1:
        raise ValueError('invalid alpha, count error bound or rounds')
    errors=np.zeros(rounds) if count_errors is None else np.asarray(count_errors,dtype=float)
    if errors.shape != (rounds,) or not np.isfinite(errors).all() or np.any(np.abs(errors)>eps_count):
        raise ValueError('count errors exceed the declared bound')
    cert=certificate() if bounds is None else bounds
    if not cert['indicator_bounded'] or cert['delta_bs']>1e-4:
        raise ValueError('binary-search sign certificate did not meet assumptions')
    rank=math.ceil((len(x)+1)*(1-alpha))
    target=rank+len(x)*cert['delta_bs']+eps_count
    if target>len(x):
        return {'q_hi':None,'include_all':True,'reason':'conservative rank exceeds sample size', 'rotations':0}
    lo,hi=-1.,1.; rotations=0
    for error in errors:
        mid=(lo+hi)/2
        indicator=(1+sign_v4((mid-x)/(1+abs(mid))))/2
        count,r=rotate_add_sum(indicator); rotations+=r
        count += error
        if count>=target: hi=mid
        else: lo=mid
    return {'q_hi':hi, 'include_all':False, 'rank':rank, 'k_safe':target,
            'rotations':rotations,'rounds':rounds}

def online_threshold(q_hi, classes, eps_s=.001, *, bounds=None):
    """Use a combined score-error budget for calibration and online differences.

    The certified online margin applies to absolute error of the final product.
    It does not independently budget that same error for each factor.
    """
    if classes not in A1 or not -1<=q_hi<=1 or not np.isfinite(eps_s) or eps_s<0:
        raise ValueError('invalid threshold inputs')
    cert=certificate() if bounds is None else bounds
    if not cert['online_indicator_bounded'] or not cert['negative_band_certified'] or not cert['online'][classes]['product_margin_certified']:
        raise ValueError('online sign certificate did not meet assumptions')
    a=A1[classes]
    q_cal=min(1.,q_hi+(1+abs(q_hi))*TAU_BS+eps_s)
    q_online=(q_cal+a)/(1-a) if q_cal>=-a else (q_cal+a)/(1+a)
    if q_online>=1:
        return {'q_cal':q_cal,'q_online':None,'include_all':True,
                'reason':'upper boundary; public full-set fallback'}
    return {'q_cal':q_cal,'q_online':q_online,'include_all':False}

def pairwise_indicator_v4(logits, scale, q_online):
    diff=pairwise_differences(logits,scale)
    argument=(q_online-diff)/(1+abs(q_online))
    if np.any(np.abs(argument)>1):
        raise ValueError('online sign arguments outside certified domain')
    return np.prod((1+sign_online_v4(argument))/2,axis=2)
