"""W9: audit of published missing-planet predictions against planets found since (proper scoring + hit rates).

Truth catalogues (20 Dec 2026): Kepler systems -> Lissauer et al. 2024 PCs (data/lissauer2024.csv);
TESS systems -> ExoFOP TOIs not FP/FA (data/exofop_toi.csv); RV/other systems -> pscomppars with disc_year >
publication year. A planet is "new" if its period is not within 2% of any input planet (or its 2x / 0.5x alias).

Interior scoring (new planet lies between the innermost and outermost input planet):
  lpd under (a) the source's interior predictions as a Gaussian mixture in ln P (sigma = half the quoted ln range,
  min 0.02) with a 5% uniform floor, (b) log-uniform U, (c) packing law EXCL (log-uniform with logistic exclusion
  at period ratio 1.4 to each input neighbour; nested-CV choice from W5 v5).
Hit rates: an interior prediction "hits" if a new planet falls inside [P_lo, P_hi] (or +-5% if no range).
Null: the same windows moved to random positions in the allowed (EXCL) part of the same gap (500 draws).
"""
import numpy as np, pandas as pd, re
from common import *

PD = DATA / "predictions"
rng = np.random.default_rng(11)


def logistic(d, c, w):
    return 1 / (1 + np.exp(-(d - c) / w))


def excl_density(x, grid, xx=1.4, w=0.03):
    k = np.searchsorted(x, grid); lin = grid - x[k - 1]; lout = x[k] - grid
    d = logistic(lin, np.log(xx), w) * logistic(lout, np.log(xx), w) + 1e-9
    return d / np.trapezoid(d, grid)


def is_new(P, inputs, tol=0.02):
    for q in inputs:
        for f in (1.0, 2.0, 0.5):
            if abs(P / (q * f) - 1) < tol: return False
    return True


L24 = pd.read_csv(DATA / "lissauer2024.csv"); L24 = L24[(L24.Status.str[0] == "P") & (L24.Period > 0)]
TOI = pd.read_csv(DATA / "exofop_toi.csv")
bad = ["FP", "FA", "EB", "NEB", "BEB", "IS", "V", "O"]
TOI = TOI[~TOI["TFOPWG Disposition"].isin(bad) & ~TOI["TESS Disposition"].isin(bad)]
PS = pd.read_csv(DATA / "pscomppars.csv")
CUM = pd.read_csv(DATA / "cumulative.csv")
koi2kic = {int(float(re.sub(r"[^0-9.]", "", k))): kic for k, kic in zip(CUM.kepoi_name.str[1:], CUM.kepid)} if False else None


KIC2HOST = {int(k): str(n).rsplit(" ", 1)[0] for k, n in zip(L24.KIC, L24.Kepler) if isinstance(n, str) and n.strip()}


def truth_for(system, kid, pub_year, mission):
    if mission == "Kepler" and kid is not None and np.isfinite(kid):
        a = L24[L24.KIC == int(kid)].Period.values
        host = KIC2HOST.get(int(kid))
        b = PS[(PS.hostname == host) & (PS.disc_year > pub_year)].pl_orbper.dropna().values if host else np.array([])
        return np.concatenate([a, b])
    if mission == "TESS" and kid is not None and np.isfinite(kid):
        t = TOI[TOI["TIC ID"] == int(kid)]["Period (days)"].dropna().values
        return t[t > 0]
    p = PS[(PS.hostname == system) & (PS.disc_year > pub_year)].pl_orbper.dropna().values
    return p


def audit(name, pred, inp, mission_of, kid_of, pub_year, sys_col="system"):
    rows, hits = [], []
    for s, ps in pred.groupby(sys_col):
        ins = inp[inp.system == s].P.dropna().values
        ins = np.sort(ins[ins > 0])
        if len(ins) < 2: continue
        mission = mission_of(s, ps); kid = kid_of(s, ps)
        truth = truth_for(s, kid, pub_year, mission)
        if mission == "RV":
            new = np.sort(truth)
        else:
            new = np.sort([P for P in truth if is_new(P, ins)])
        x = np.log(ins)
        inter = ps[(ps.P_pred > ins[0]) & (ps.P_pred < ins[-1])]
        # hit rates for interior predictions
        for r in inter.itertuples():
            lo, hi = (r.P_lo, r.P_hi) if np.isfinite(r.P_lo) and np.isfinite(r.P_hi) and r.P_hi > r.P_lo else (r.P_pred * 0.95, r.P_pred * 1.05)
            hit = any((new > lo) & (new < hi))
            # null: shift window in log space to random allowed positions within the same gap
            k = np.searchsorted(x, np.log(r.P_pred)); a, b = x[k - 1] + np.log(1.4), x[k] - np.log(1.4)
            wl, wh = np.log(lo) - np.log(r.P_pred), np.log(hi) - np.log(r.P_pred)
            if b > a:
                c = rng.uniform(a, b, 500)
                nh = np.mean([any((np.log(new) > ci + wl) & (np.log(new) < ci + wh)) for ci in c]) if len(new) else 0.0
            else:
                nh = np.nan
            hits.append(dict(source=name, system=s, P_pred=r.P_pred, lo=lo, hi=hi, hit=hit, null_hit=nh,
                             n_new_in_gap=int(np.sum((new > np.exp(x[k - 1])) & (new < np.exp(x[k]))))))
        # proper scoring for interior new planets
        for P in new:
            if not (ins[0] < P < ins[-1]): continue
            grid = np.linspace(x[0] + 1e-4, x[-1] - 1e-4, 3000)
            u = np.ones_like(grid) / (x[-1] - x[0])
            if len(inter):
                mix = np.zeros_like(grid)
                for r in inter.itertuples():
                    sig = 0.02
                    if np.isfinite(r.P_lo) and np.isfinite(r.P_hi) and r.P_hi > r.P_lo:
                        sig = max(0.5 * np.log(r.P_hi / r.P_lo), 0.02)
                    mix += np.exp(-0.5 * ((grid - np.log(r.P_pred)) / sig) ** 2) / sig
                mix /= np.trapezoid(mix, grid)
                src = 0.95 * mix + 0.05 * u
            else:
                src = u.copy()
            ex = excl_density(x, grid)
            xt = np.log(P)
            rows.append(dict(source=name, system=s, P_new=P, n_inputs=len(ins), n_interior_preds=len(inter),
                             lpd_src=np.log(np.interp(xt, grid, src)), lpd_U=np.log(np.interp(xt, grid, u)),
                             lpd_EXCL=np.log(np.interp(xt, grid, ex))))
    return pd.DataFrame(rows), pd.DataFrame(hits)


def summarize(sc, ht, name):
    s = sc[sc.source == name]; h = ht[ht.source == name]
    msg = f"{name}: interior predictions {len(h)}, hits {int(h.hit.sum())} ({h.hit.mean():.3f}) vs null {h.null_hit.mean():.3f}"
    if len(s):
        msg += (f"; new interior planets {len(s)}: lpd src-U {np.mean(s.lpd_src - s.lpd_U):+.2f}, "
                f"EXCL-U {np.mean(s.lpd_EXCL - s.lpd_U):+.2f}, src-EXCL {np.mean(s.lpd_src - s.lpd_EXCL):+.2f}")
    print(msg); return msg


if __name__ == "__main__":
    allsc, allht, lines = [], [], []

    def kep_or_rv(s, ps):
        return "Kepler" if (str(s).startswith("KOI") or str(s).startswith("Kepler") or str(s).startswith("K0")) and np.isfinite(ps.kic_or_tic.iloc[0]) else "RV"
    kid = lambda s, ps: ps.kic_or_tic.iloc[0]

    # Bovaird & Lineweaver 2013 (Kepler systems + RV systems)
    p = pd.read_csv(PD / "bovaird2013.csv")
    i1 = pd.read_csv(PD / "bovaird2013_inputs_reconstructed.csv"); i1 = i1[i1.likely_input == True]
    i2 = pd.read_csv(PD / "bovaird2013_inputs_reconstructed_rv.csv")
    if "likely_input" in i2: i2 = i2[i2.likely_input == True]
    inp = pd.concat([i1[["system", "P"]], i2[["system", "P"]]])
    kicmap = dict(zip(i1.system, i1.kic))
    p["kic_or_tic"] = [kicmap.get(s, k) for s, k in zip(p.system, p.kic_or_tic)]
    sc, ht = audit("BL13", p, inp, kep_or_rv, kid, 2013); allsc.append(sc); allht.append(ht)

    p = pd.read_csv(PD / "bovaird2015.csv")
    inp = pd.read_csv(PD / "bovaird2015_inputs_reconstructed.csv"); inp = inp[inp.likely_input == True]
    sc, ht = audit("BLJ15", p, inp, lambda s, ps: "Kepler", kid, 2014); allsc.append(sc); allht.append(ht)

    p = pd.read_csv(PD / "mousavisadr2021.csv")
    inp = pd.read_csv(PD / "mousavisadr2021_inputs_reconstructed.csv"); inp = inp[inp.likely_input == True]
    ms = lambda s, ps: "Kepler" if str(s).startswith("Kepler") and np.isfinite(ps.kic_or_tic.iloc[0]) else "RV"
    sc, ht = audit("MS21", p, inp, ms, kid, 2020); allsc.append(sc); allht.append(ht)

    p = pd.read_csv(PD / "aschwanden2017.csv")
    inp = pd.read_csv(PD / "aschwanden2017_inputs.csv")
    if "P" not in inp and "P_model" in inp: inp["P"] = inp.P_model
    sc, ht = audit("AS17", p, inp, lambda s, ps: "RV", kid, 2017); allsc.append(sc); allht.append(ht)

    p = pd.read_csv(PD / "dietrichapai2020.csv")
    inp = pd.read_csv(PD / "dietrichapai2020_inputs.csv")
    for model, sub in p.groupby("model"):
        nm = "DYN20-" + ("PRM" if "PRM" in model else "PCM")
        sc, ht = audit(nm, sub, inp, lambda s, ps: "TESS", kid, 2020); allsc.append(sc); allht.append(ht)

    sc = pd.concat(allsc); ht = pd.concat(allht)
    sc.to_csv(RES / "w9_audit_scores.csv", index=False); ht.to_csv(RES / "w9_audit_hits.csv", index=False)
    for nm in ht.source.unique():
        lines.append(summarize(sc, ht, nm))
    (RES / "w9_audit_summary.txt").write_text("\n".join(lines))
