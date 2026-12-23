"""Renyi-parking (1D random sequential adsorption, jammed) model of planetary spacing + random thinning.

Planets are placed one by one at random (uniform in the spacing coordinate: ln P, or cumulative Hill units)
and rejected if closer than an exclusion length to an existing planet, until no room is left (jamming).
Exclusion between neighbours i,j = (l_i + l_j)/2, with l lognormal(0, s) per planet (mass spread).
Observed systems are thinned: each planet seen with prob q.
Tables of the density of log(sum of k+1 consecutive jammed gaps) feed the scale-free THG machinery.
"""
import numpy as np
from scipy import stats
import thg

_rng = np.random.default_rng(2024)
_cache = {}


def jammed_gaps(s, nrep=3000, L=60.0):
    """Return list of arrays of consecutive center-to-center gaps (units: median exclusion length = 1)."""
    out = []
    for _ in range(nrep):
        pts, lens = [], []
        stack = [(0.0, L, None, None)]  # interval of allowed *centres* is determined on the fly
        # sequential placement with rejection: simpler exact approach for variable lengths:
        # maintain sorted list; propose uniformly over [0,L]; accept if compatible; stop after many failures
        xs = np.empty(0); ls = np.empty(0)
        fails = 0
        while fails < 400:
            x = _rng.uniform(0, L); l = np.exp(s * _rng.standard_normal()) if s > 0 else 1.0
            k = np.searchsorted(xs, x)
            ok = True
            if k > 0 and x - xs[k - 1] < (l + ls[k - 1]) / 2: ok = False
            if ok and k < xs.size and xs[k] - x < (l + ls[k]) / 2: ok = False
            if ok:
                xs = np.insert(xs, k, x); ls = np.insert(ls, k, l); fails = 0
            else:
                fails += 1
        d = np.diff(xs)
        # drop edge effects: keep interior
        out.append(d[2:-2])
    return out


def park_table(s, kmax=thg.KMAX):
    key = round(s, 3)
    if key in _cache:
        return _cache[key]
    seqs = jammed_gaps(s)
    tab = np.zeros((kmax + 1, thg.XG.size))
    edges = np.append(thg.XG - thg.DX / 2, thg.XG[-1] + thg.DX / 2)
    allg = np.concatenate(seqs); norm = np.median(allg)
    for k in range(kmax + 1):
        v = []
        for d in seqs:
            if d.size > k:
                c = np.convolve(d, np.ones(k + 1), mode="valid")
                v.append(c)
        v = np.log(np.concatenate(v) / norm)
        h, _ = np.histogram(v, bins=edges, density=True)
        ker = np.exp(-0.5 * (np.arange(-10, 11) * thg.DX / 0.02) ** 2); ker /= ker.sum()
        tab[k] = np.maximum(np.convolve(h, ker, mode="same"), 1e-300)
    _cache[key] = tab
    return tab


def total_loglike(systems, s, q):
    tab = park_table(s)
    w = q * (1 - q) ** np.arange(thg.KMAX + 1); w /= w.sum()
    h = (w[:, None] * tab).sum(0)
    return sum(thg.sys_loglike(L, h) for L in systems)
