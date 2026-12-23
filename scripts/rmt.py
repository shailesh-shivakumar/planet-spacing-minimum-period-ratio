"""RMT helpers (from W3 first look): effective Dyson index beta from the gap-ratio distribution (Atas et al. 2013 surmise),
and simple nulls (iid log-uniform, hard-core Tonks gas in log P / Hill units)."""
import numpy as np, pandas as pd
from scipy import optimize, integrate, stats
from common import *

def atas_pdf(r, b):
    """Atas 2013 surmise for r in [0,1] (folded): P(r)=2/Z_b (r+r^2)^b/(1+r+r^2)^(1+3b/2)."""
    f = lambda x: (x + x * x) ** b / (1 + x + x * x) ** (1 + 1.5 * b)
    Z = integrate.quad(f, 0, 1)[0]
    return f(r) / Z

def fit_beta(r):
    nll = lambda b: -np.sum(np.log(atas_pdf(r, b)))
    res = optimize.minimize_scalar(nll, bounds=(0, 15), method="bounded")
    b = res.x
    # curvature error
    h = 0.05; c = (nll(b + h) - 2 * nll(b) + nll(b - h)) / h**2
    return b, 1 / np.sqrt(c) if c > 0 else np.nan

def r_of_gaps(d):
    return np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:])

