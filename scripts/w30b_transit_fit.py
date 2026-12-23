"""W30: transit-model MCMC (batman + emcee) for a TESS candidate on the frozen-pipeline light curve.
Free: t0, P, rp (Rp/R*), b, log rho* (stellar density, g/cc), with and without a Gaussian prior on rho* from
the TIC radius/mass. Circular orbit; quadratic LD fixed. Usage: w30_transit_fit.py TIC P t0 Mstar Rstar"""
import sys, numpy as np, batman, emcee
from lcfetch import get_lc
from lcsearch import prep, bin_lc
import w11_search as W

tic = int(sys.argv[1]); P0, T00, Ms, Rs = map(float, sys.argv[2:6])
W.init()
t, f, e, _ = get_lc("TESS", tic); t, f, e = bin_lc(t, f, e, 20 / 1440)
tt, ff, ee = prep(t, f, e, W.known_for("TESS", tic))
ph = ((tt - T00 + 0.5 * P0) % P0) - 0.5 * P0
m = np.abs(ph) < 0.6
tt, ff = tt[m], ff[m]
sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))
rho_tic = 1.41 * Ms / Rs ** 3  # g/cc
G = 6.674e-8


def aRs(P, rho):  # P days, rho g/cc
    return ((G * rho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)


params = batman.TransitParams(); params.t0 = 0; params.per = P0; params.rp = 0.013; params.a = 40; params.inc = 89.5
params.ecc = 0; params.w = 90; params.limb_dark = "quadratic"; params.u = [0.45, 0.2]
mod = batman.TransitModel(params, tt - T00, supersample_factor=5, exp_time=20 / 1440)


def model(th):
    dt0, P, rp, b, lrho = th
    a = aRs(P, 10 ** lrho)
    if b >= 1 + rp or a <= 1.5: return None
    params.t0 = dt0; params.per = P; params.rp = rp; params.a = a; params.inc = np.degrees(np.arccos(b / a))
    return mod.light_curve(params)


def lnp(th, use_prior):
    dt0, P, rp, b, lrho = th
    if not (abs(dt0) < 0.1 and abs(P - P0) < 0.01 and 0.002 < rp < 0.05 and 0 <= b < 1.05 and -2 < lrho < 2): return -np.inf
    mu = model(th)
    if mu is None: return -np.inf
    lp = -0.5 * np.sum(((ff - mu) / sig) ** 2)
    if use_prior: lp += -0.5 * ((10 ** lrho - rho_tic) / (0.25 * rho_tic)) ** 2
    return lp


for use_prior in [False, True]:
    nw = 32; p0 = np.array([0, P0, 0.013, 0.5, np.log10(rho_tic)]) + 1e-4 * np.random.default_rng(0).standard_normal((nw, 5))
    p0[:, 3] = np.random.default_rng(1).uniform(0.1, 0.9, nw)
    s = emcee.EnsembleSampler(nw, 5, lnp, args=(use_prior,)); s.run_mcmc(p0, 4000, progress=False)
    ch = s.get_chain(discard=2000, flat=True); lpmax = s.get_log_prob(discard=2000, flat=True).max()
    q = lambda i: np.percentile(ch[:, i], [16, 50, 84])
    rp = q(2); b = q(3); lr = q(4); qt = q(0); qP = q(1)
    print(f"  t0 = {T00 + qt[1]:.5f} +{qt[2]-qt[1]:.5f} -{qt[1]-qt[0]:.5f} BTJD;  P = {qP[1]:.6f} +{qP[2]-qP[1]:.6f} -{qP[1]-qP[0]:.6f} d; depth ~ {(rp[1]**2)*1e6:.0f} ppm")
    dur = []
    for th in ch[::50]:
        a = aRs(th[1], 10 ** th[4]); inc = np.arccos(th[3] / a)
        x = np.sqrt(max((1 + th[2]) ** 2 - th[3] ** 2, 0)) / (a * np.sin(inc))
        dur.append(th[1] / np.pi * np.arcsin(min(x, 1)) * 24)
    print(f"prior={use_prior}: rp {rp[1]:.4f} (+{rp[2]-rp[1]:.4f}/-{rp[1]-rp[0]:.4f}) -> Rp {rp[1]*Rs*109.1:.2f} Re; "
          f"b {b[1]:.2f} [{b[0]:.2f},{b[2]:.2f}]; rho {10**lr[1]:.2f} [{10**lr[0]:.2f},{10**lr[2]:.2f}] g/cc (TIC {rho_tic:.2f}); "
          f"T14 {np.median(dur):.2f} h; max lnL {lpmax:.1f}; chi2 improvement vs flat {2*(lpmax - (-0.5*np.sum(((ff-1)/sig)**2))):.1f}", flush=True)
