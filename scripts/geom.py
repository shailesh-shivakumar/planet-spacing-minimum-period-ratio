"""Conditional transit probability of a planet between two transiting neighbours, for a Rayleigh
mutual-inclination dispersion sigma_i (each orbit's tilt from the system's invariable plane), by Monte Carlo.

a/R* from Kepler's third law with stellar mass and radius. Observer sees the invariable plane at inclination
I (isotropic). Orbit normal of each planet = plane normal tilted by angle theta~Rayleigh(sigma) at random node.
Transit if |cos i_p| * a/R* < 1 (grazing allowed). Accept draws where both neighbours transit.
"""
import numpy as np

_rng = np.random.default_rng(99)
G_AU = 4 * np.pi ** 2  # AU^3 / (Msun yr^2)


def a_over_rstar(P_days, mstar, rstar):
    a_au = (mstar * (P_days / 365.25) ** 2) ** (1 / 3)  # a^3 = M P^2 in AU, Msun, yr
    return a_au * 215.032 / rstar


def p_transit_between(P_in, P_out, P_new, mstar=1.0, rstar=1.0, sigma_deg=1.5, n=400000):
    aR = np.array([a_over_rstar(p, mstar, rstar) for p in (P_in, P_new, P_out)])
    # only near-edge-on invariable planes matter: sample cos I uniform in [0, cmax]
    cmax = min(1.0, 3.0 / aR.min() + 5 * np.radians(sigma_deg))
    cosI = _rng.uniform(0, cmax, n); sinI = np.sqrt(1 - cosI ** 2)
    nz_ref = np.stack([np.zeros(n), sinI, cosI], 1)  # plane normal; observer along z
    ok = []
    for k in range(3):
        th = np.radians(sigma_deg) * np.sqrt(-2 * np.log(_rng.random(n)))  # Rayleigh
        ph = _rng.uniform(0, 2 * np.pi, n)
        # build orthonormal basis around nz_ref
        e1 = np.stack([np.ones(n), np.zeros(n), np.zeros(n)], 1)
        e2 = np.cross(nz_ref, e1)
        nvec = (np.cos(th)[:, None] * nz_ref + np.sin(th)[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2))
        ok.append(np.abs(nvec[:, 2]) * aR[k] < 1.0)
    both = ok[0] & ok[2]
    if both.sum() < 50: return np.nan
    return float((ok[1] & both).sum() / both.sum())
