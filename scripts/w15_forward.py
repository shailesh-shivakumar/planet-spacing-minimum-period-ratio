"""W15: forward-model check of the exclusion-null result (completeness correction).

Intrinsic systems: hard-core gas in ln P with exclusion c_true; n_int ~ U{3..9}; packing fraction phi ~ U(0.4, 0.9);
innermost period lognormal (median 4 d, 0.3 dex). Radii: system mean lognormal(median 2 Re, 0.2 dex) x per-planet
0.13 dex. Mutual inclinations Rayleigh(sigma_i) about an isotropic plane. Detection: transit and
SNR = A (R/2)^2 (P/10)^(-1/3) > 7.1, A ~ lognormal(median 25, 0.35 dex) per star; P <= 400 d.
Observed n>=3 systems are then analysed exactly like the data: best-fit exclusion c (chi2 over r, rho, C, sd_u
with the observed bootstrap sds), and the fraction of planets missed between the outermost and innermost
detected planets (true interior thinning).
"""
import sys, numpy as np, pandas as pd
from common import *
from w14_exclusion_null import stats_of, null_systems, tonks_interior
from geom import a_over_rstar

rng = np.random.default_rng(21)
KEYS = ["r", "rho", "C", "sd_u"]
SD = dict(r=0.014, rho=0.061, C=0.018, sd_u=0.007)  # observed bootstrap sds (Lissauer 2024)
OBS = dict(r=0.665, rho=0.356, C=0.102, sd_u=0.150)


def make_population(c_true, sig_i, nsys=6000):
    obs, missed, tot = [], 0, 0
    for _ in range(nsys):
        n = rng.integers(3, 10); phi = rng.uniform(0.4, 0.9)
        span = (n - 1) * np.log(c_true) / phi
        x0 = np.log(4) + 0.3 * np.log(10) * rng.standard_normal()
        z = tonks_interior(x0, x0 + span, n - 2, np.log(c_true))
        x = np.concatenate([[x0], z, [x0 + span]]); P = np.exp(x)
        R = 2 * 10 ** (0.2 * rng.standard_normal()) * 10 ** (0.13 * rng.standard_normal(n))
        A = 25 * 10 ** (0.35 * rng.standard_normal())
        snr = A * (R / 2) ** 2 * (P / 10) ** (-1 / 3)
        # geometry
        cosI = rng.uniform(-1, 1); sinI = np.sqrt(1 - cosI ** 2)
        nz = np.array([0, sinI, cosI]); e1 = np.array([1.0, 0, 0]); e2 = np.cross(nz, e1)
        th = np.radians(sig_i) * np.sqrt(-2 * np.log(rng.random(n))); ph = rng.uniform(0, 2 * np.pi, n)
        nzp = np.cos(th) * nz[2] + np.sin(th) * (np.cos(ph) * e1[2] + np.sin(ph) * e2[2])
        aR = a_over_rstar(P, 1.0, 1.0)
        det = (np.abs(nzp) * aR < 1) & (snr > 7.1) & (P < 400)
        if det.sum() >= 3:
            idx = np.where(det)[0]
            tot += idx[-1] - idx[0] + 1; missed += (idx[-1] - idx[0] + 1) - det.sum()
            obs.append(x[det])
    return obs, missed / max(tot, 1)


def best_c(obs):
    grid = np.arange(1.30, 1.81, 0.02)
    so = stats_of(obs)
    # fit to the *simulated* observed stats (not the real data):
    res2 = []
    for c in grid:
        sn = stats_of(null_systems(obs, c, nrep=20))
        res2.append((sum(((so[k] - sn[k]) / SD[k]) ** 2 for k in KEYS), c))
    return so, min(res2)


if __name__ == "__main__":
    lines = []
    for c_true in [1.4, 1.5, 1.6, 1.7]:
        for sig in [1.0, 2.0]:
            obs, fmiss = make_population(c_true, sig)
            so, (chi, cfit) = best_c(obs)
            lines.append(f"c_true={c_true} sigma_i={sig}: N_obs(n>=3)={len(obs)} interior missed frac={fmiss:.3f} | sim stats " +
                         " ".join(f"{k}={so[k]:.3f}" for k in KEYS) + f" | null fit c={cfit:.2f} chi2={chi:.1f}")
            print(lines[-1], flush=True)
    (RES / "w15_forward.txt").write_text("\n".join(lines))
