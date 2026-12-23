"""Thinned hierarchical gap (THG) model.

Intrinsic system: log-period gaps d_j = exp(m_s + sigma*eps_j), eps iid N(0,1) (per-system scale m_s).
Observation: each intrinsic planet seen independently with prob q, so between two seen planets there are
k ~ Geometric missing planets, P(k) = q (1-q)^k. Observed log gap L = log(sum of 1+k intrinsic gaps).
Scale-free likelihood: integrate m_s over a flat prior, so only gap *ratios* carry information
(this removes any selection that acts on overall system compactness).

  P(L_1..L_{n-1} | sigma, q) = int dm prod_i h(L_i - m),  h(x) = sum_k q(1-q)^k f_{1+k}(x)
f_n = density of log(sum of n iid lognormal(0, sigma)), tabulated by Monte Carlo.
"""
import numpy as np
if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz  # numpy<2 shim (triceratops pinned numpy 1.26)
from scipy import optimize, stats

KMAX = 4
XG = np.linspace(-4, 6, 1001)        # grid for x = L - m (log gap relative to system scale)
DX = XG[1] - XG[0]
_rng = np.random.default_rng(12345)
_EPS = _rng.standard_normal((400000, KMAX + 1))


def fn_table(sigma):
    """Rows k=0..KMAX: density of log(sum_{j<=k} exp(sigma*eps_j)) on XG."""
    tab = np.zeros((KMAX + 1, XG.size))
    e = np.exp(sigma * _EPS)
    cs = np.cumsum(e, axis=1)
    for k in range(KMAX + 1):
        v = np.log(cs[:, k])
        if k == 0:
            tab[k] = stats.norm.pdf(XG, 0, sigma)
        else:
            h, edges = np.histogram(v, bins=np.append(XG - DX / 2, XG[-1] + DX / 2), density=True)
            # light smoothing
            ker = np.exp(-0.5 * (np.arange(-15, 16) * DX / (0.15 * sigma + 0.02)) ** 2); ker /= ker.sum()
            tab[k] = np.convolve(h, ker, mode="same")
    return np.maximum(tab, 1e-300)


def h_table(sigma, q, tab=None):
    tab = fn_table(sigma) if tab is None else tab
    w = q * (1 - q) ** np.arange(KMAX + 1)
    w /= w.sum()  # truncate geometric at KMAX
    return w, tab, (w[:, None] * tab).sum(0)


MG = np.linspace(-4, 4, 321)  # grid over system scale m (log of typical log-gap); flat prior


def sys_loglike(L, h):
    """log int dm prod_i h(L_i - m) for one system's observed log gaps L (len>=2)."""
    x = L[None, :] - MG[:, None]
    v = np.interp(x, XG, h, left=1e-300, right=1e-300)
    lp = np.log(v).sum(1)
    mx = lp.max()
    return mx + np.log(np.exp(lp - mx).sum() * (MG[1] - MG[0]))


def total_loglike(systems, sigma, q):
    _, _, h = h_table(sigma, q)
    return sum(sys_loglike(L, h) for L in systems)


def gap_posteriors(L, sigma, q, tab=None):
    """For one system: posterior P(k_i = k | data) for each observed gap i (k=0..KMAX)."""
    w, tab, h = h_table(sigma, q, tab)
    x = L[None, :] - MG[:, None]                                  # (M, n)
    hv = np.interp(x, XG, h, left=1e-300, right=1e-300)          # (M, n)
    comp = np.stack([w[k] * np.interp(x, XG, tab[k], left=1e-300, right=1e-300) for k in range(KMAX + 1)], -1)
    logall = np.log(hv).sum(1)                                    # (M,)
    post = np.zeros((len(L), KMAX + 1))
    for i in range(len(L)):
        others = logall - np.log(hv[:, i])
        lw = others[:, None] + np.log(comp[:, i, :])              # (M, K+1)
        mx = lw.max(); p = np.exp(lw - mx).sum(0); post[i] = p / p.sum()
    # posterior over m (for prediction)
    mw = np.exp(logall - logall.max()); mw /= mw.sum()
    return post, mw


def predict_split(G, sigma, mw, ngrid=400):
    """Given an observed log gap G that contains exactly one missing planet, posterior over the log-period
    offset u of the missing planet from the inner planet (0<u<G). Intrinsic gaps u and G-u, each
    lognormal(m, sigma) on log scale, m ~ mw on MG."""
    u = np.linspace(G * 1e-3, G * (1 - 1e-3), ngrid)
    la = np.log(u); lb = np.log(G - u)
    # density of (log d_a, log d_b) given m, Jacobian 1/(u (G-u)), conditioned on sum = G
    lik = np.zeros_like(u)
    for m, wm in zip(MG, mw):
        if wm < 1e-6: continue
        lik += wm * stats.norm.pdf(la, m, sigma) * stats.norm.pdf(lb, m, sigma) / (u * (G - u))
    lik /= np.trapezoid(lik, u)
    return u, lik


def fit(systems, s_grid=None, q_grid=None):
    s_grid = np.linspace(0.15, 0.9, 16) if s_grid is None else s_grid
    q_grid = np.linspace(0.3, 1.0, 15) if q_grid is None else q_grid
    LL = np.zeros((len(s_grid), len(q_grid)))
    for a, s in enumerate(s_grid):
        tab = fn_table(s)
        for b, q in enumerate(q_grid):
            _, _, h = h_table(s, q, tab)
            LL[a, b] = sum(sys_loglike(L, h) for L in systems)
    return s_grid, q_grid, LL
