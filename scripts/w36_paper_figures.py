"""W36: publication figures for the journal paper -> paper/fig*.pdf"""
import json, glob, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from w14_exclusion_null import null_systems
from lcfetch import get_lc
from lcsearch import prep, bin_lc
import w11_search as W

OUT = ROOT / "paper"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.dpi": 150,
                     "font.family": "serif"})

# ---------- Fig 1: LOO scores
r = pd.read_csv(RES / "w5_loo5.csv")
names = ["TB", "LND", "BETA", "THG", "SOFT", "EXCL"]
labels = names
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for smp, off, mk in [("Lissauer2024", -0.12, "o"), ("confirmed transiting", 0.12, "s")]:
    s = r[r["sample"] == smp]; m, e = [], []
    for n in names:
        dl = s["lpd_" + n] - s.lpd_U; g = dl.groupby(s.sys).sum()
        m.append(dl.mean()); e.append(np.std([g.sample(frac=1, replace=True, random_state=i).sum() / len(s) for i in range(500)]))
    ax.errorbar(np.arange(len(names)) + off, m, e, fmt=mk, ms=4, capsize=2,
                label="Kepler PCs (Lissauer+2024)" if smp == "Lissauer2024" else "Confirmed transiting")
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(len(names))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("LPD gain over log-uniform (nats)"); ax.legend(loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig1_loo.pdf"); plt.close(fig)

# ---------- Fig 2: exclusion null
df = lissauer_systems(); obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]
def u_and_r(systems):
    u, rr = [], []
    for x in systems:
        d = np.diff(x); rr += list(np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:]))
        for j in range(1, len(x) - 1): u.append((x[j] - x[j - 1]) / (x[j + 1] - x[j - 1]))
    return np.array(u), np.array(rr)
uo, ro = u_and_r(obs)
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
for c, lab, st in [(1.0001, "no exclusion", ":"), (1.46, "exclusion $c=1.46$", "-")]:
    un, rn = u_and_r(null_systems(obs, c, nrep=100))
    ax[0].hist(un, bins=20, range=(0, 1), density=True, histtype="step", ls=st, lw=1.4, label=lab)
    ax[1].hist(rn, bins=20, range=(0, 1), density=True, histtype="step", ls=st, lw=1.4, label=lab)
ax[0].hist(uo, bins=20, range=(0, 1), density=True, alpha=0.35, color="k", label="Kepler")
ax[1].hist(ro, bins=20, range=(0, 1), density=True, alpha=0.35, color="k", label="Kepler")
ax[0].set_xlabel("position of middle planet, $u$"); ax[1].set_xlabel("consecutive gap ratio, $r$")
ax[0].set_ylabel("density"); ax[0].set_ylim(0, 5.2); ax[1].set_ylim(0, 3.1)
ax[0].legend(frameon=False, loc="upper left", fontsize=6.5); ax[1].legend(frameon=False, loc="upper left", fontsize=6.5)
txt = (RES / "w14b_exclusion_null.txt").read_text().splitlines()
cs, vals = [], {k: [] for k in ["r", "rho", "C", "sd_u"]}
for l in txt:
    mm = re.match(r"lnP c=([\d.]+): r=([\d.]+) rho=([-\d.]+) C=([\d.]+) sd_u=([\d.]+)", l)
    if mm:
        cs.append(float(mm.group(1)))
        for k, gg in zip(vals, mm.groups()[1:]): vals[k].append(float(gg))
ob = {k: float(re.search(k + r"=([-\d.]+)\+-", txt[0]).group(1)) for k in vals}
os_ = {k: float(re.search(k + r"=[-\d.]+\+-([\d.]+)", txt[0]).group(1)) for k in vals}
lab = {"r": "$\\langle r\\rangle$", "rho": "adjacent-ratio $\\rho_s$", "C": "gap complexity $C$", "sd_u": "$\\sigma_u$"}
for k, mk in zip(vals, "osd^"):
    ax[2].plot(cs, (np.array(vals[k]) - ob[k]) / os_[k], mk + "-", ms=3, lw=1, label=lab[k])
ax[2].axhspan(-1, 1, color="grey", alpha=0.2); ax[2].axhline(0, color="k", lw=0.5)
ax[2].set_xlabel("minimum period ratio $c$"); ax[2].set_ylabel("(null $-$ observed)/$\\sigma$"); ax[2].legend(frameon=False, fontsize=6, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig2_exclusion.pdf"); plt.close(fig)

# ---------- Fig 3: exclusion edge vs size
pr = adjacent_pairs(df); pr = pr[(pr.R1 < 6) & (pr.R2 < 6)].copy(); pr["Rp"] = np.sqrt(pr.R1 * pr.R2)
pr["bin"] = pd.qcut(pr.Rp, 5)
g = pr.groupby("bin", observed=True).agg(R=("Rp", "median"), PR10=("pr", lambda v: np.percentile(v, 10)), dH10=("dH", lambda v: np.percentile(v, 10)))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3))
ax[0].scatter(pr.Rp, pr.pr, s=2, color="grey", alpha=0.4); ax[0].plot(g.R, g.PR10, "ko-", label="10th percentile")
ax[0].set_xscale("log"); ax[0].set_ylim(1, 4); ax[0].set_xlabel("pair radius $\\sqrt{R_1R_2}$ ($R_\\oplus$)"); ax[0].set_ylabel("$P_{\\rm out}/P_{\\rm in}$"); ax[0].legend(frameon=False)
ax[1].scatter(pr.Rp, pr.dH, s=2, color="grey", alpha=0.4); ax[1].plot(g.R, g.dH10, "ko-")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(3, 200); ax[1].set_xlabel("pair radius ($R_\\oplus$)"); ax[1].set_ylabel("$\\Delta_H$")
fig.tight_layout(); fig.savefig(OUT / "fig3_edge.pdf"); plt.close(fig)

# ---------- Fig 4: search z statistics and injections
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
for k, mission in enumerate(["TESS", "Kepler"]):
    z, zn = [], []
    for f in glob.glob(str(RES / "nulls" / f"{mission}_*.json")):
        j = json.load(open(f)); s = json.load(open(RES / "search" / f"{j['target_id']}.json"))
        v = np.array([s["inv"]["sde"]] + [n["sde"] for n in j["nulls"]], float); v = v[np.isfinite(v)]
        if v.size < 3: continue
        sd = max(v.std(ddof=1), 0.3); z.append((s["main"]["sde"] - v.mean()) / sd)
        for i in range(v.size):
            o = np.delete(v, i); zn.append((v[i] - o.mean()) / max(o.std(ddof=1), 0.3))
    z, zn = np.sort(z)[::-1], np.sort(zn)[::-1]
    grid = np.linspace(-2, 14, 300)
    ax[k].step(grid, [np.sum(z > t) for t in grid], where="post", color="k", label="gap windows")
    ax[k].plot(grid, [len(z) * np.mean(zn > t) for t in grid], "C1--", label="inverted-light-curve nulls")
    zs = {"TESS": 5.52, "Kepler": 9.46}[mission]
    ax[k].axvline(zs, color="C3", lw=0.8, label="$z^*$ ($\\leq$1 false alarm)")
    ax[k].set_yscale("log"); ax[k].set_ylim(0.3, 600); ax[k].set_xlabel("per-star significance $z$"); ax[k].set_ylabel("number with $z$ > value")
    ax[k].set_title(f"{mission} ({len(z)} gaps)", fontsize=9); ax[k].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT / "fig4_search.pdf"); plt.close(fig)

# ---------- Fig 5: candidate phase folds
W.init()
cands = [(270341214, 19.145495, 1331.9025, 0.264, "TOI-173: $P=19.1455$ d"), (167342439, 28.98797, 1336.0410, 0.104, "TOI-707: $P=28.9880$ d")]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
for a, (tic, P, t0, dur, ttl) in zip(ax, cands):
    t, f, e, _ = get_lc("TESS", tic); t, f, e = bin_lc(t, f, e, 20 / 1440)
    tt, ff, ee = prep(t, f, e, W.known_for("TESS", tic))
    ph = (((tt - t0 + 0.5 * P) % P) - 0.5 * P) * 24
    m = np.abs(ph) < 5 * dur * 24
    a.plot(ph[m], (ff[m] - 1) * 1e6, ",", color="grey", alpha=0.25)
    b = np.linspace(-5 * dur * 24, 5 * dur * 24, 41); idx = np.digitize(ph[m], b)
    y = np.array([np.mean(ff[m][idx == i]) if (idx == i).sum() > 5 else np.nan for i in range(1, len(b))])
    ye = np.array([np.std(ff[m][idx == i]) / np.sqrt((idx == i).sum()) if (idx == i).sum() > 5 else np.nan for i in range(1, len(b))])
    a.errorbar(0.5 * (b[1:] + b[:-1]), (y - 1) * 1e6, ye * 1e6, fmt="ko", ms=3, capsize=0)
    a.set_ylim(-700, 500); a.set_xlabel("hours from mid-transit"); a.set_ylabel("relative flux (ppm)"); a.set_title(ttl, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig5_candidates.pdf"); plt.close(fig)
print("figures done")
