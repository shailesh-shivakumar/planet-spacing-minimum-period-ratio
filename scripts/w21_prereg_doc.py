"""W21: pre-registration document draft for TESS gaps with future sectors (results/w16_prereg_tess.csv).
P_exist from the W15b forward-model table (sigma_i = 1.5 deg; n_obs 2 vs >=3); detection in future data:
R = R_pea * 10^(0.13 z); P_new = P(SNR_now < 7.1 and SNR_future >= 7.1)."""
import numpy as np, pandas as pd
from scipy.stats import norm
from common import *

d = pd.read_csv(RES / "w16_prereg_tess.csv")
# W15b, sigma_i = 1.5 deg (from results/w15b_gap_prior.txt); bins of PR
edges = [2.2, 2.5, 3.0, 4.0, 6.0, 1e9]
p2 = [0.280, 0.484, 0.600, 0.839, 0.932]
p3 = None
txt = (RES / "w15b_gap_prior.txt").read_text().split("sigma_i=1.5 nobs >=3:")[1].split("sigma_i=2.0")[0]
vals = [float(l.split()[3]) for l in txt.strip().splitlines()[2:] if l.strip().startswith("(")]
p3 = vals[-5:]
pr = d.P_out / d.P_in
k = np.clip(np.searchsorted(edges, pr, side="right") - 1, 0, 4)
d["P_exist"] = np.where(d.n >= 3, np.array(p3)[k], np.array(p2)[k])
s = 0.26
z1 = np.log10(7.1 / d.SNR_pea_now) / s
z2 = np.log10(7.1 / d.SNR_pea_future) / s
d["P_det_new"] = np.clip(norm.cdf(z1) - norm.cdf(z2), 0, 1)
d["P_det_new"] = np.where(d.n_future > 0, d.P_det_new, 0.0)
d["E_new"] = d.P_exist * d.ptr_1p5 * d.P_det_new
d = d.sort_values("E_new", ascending=False)
d.to_csv(RES / "w21_prereg_tess_scored.csv", index=False)
fut = d[d.n_future > 0]
lines = ["# Pre-registered missing-planet predictions for TESS multis (DRAFT v0, 20 Dec 2026)", "",
         "Status: draft, not yet posted. Frozen law and pipeline: notes/W12_prereg_plan.md.",
         "Law: a missing planet between neighbours P_in < P_out is log-uniform in [1.46 P_in, P_out/1.46]",
         "(soft-exclusion fit c=1.50, w=0.04 in ln P is equivalent to within the window edges).",
         "P_exist: hard-core forward model (results/w15b_gap_prior.txt). p_tr: conditional transit probability",
         "(sigma_i = 1.5 deg). P_det_new: probability a peas-like planet (0.13 dex radius scatter) is below SNR 7.1 now",
         "and above 7.1 after the future sectors. E_new = P_exist * p_tr * P_det_new.", "",
         f"Gaps listed: {len(fut)} with future sectors (S>=108). Expected number of new detections: {fut.E_new.sum():.2f}.", "",
         "| TIC | TOIs | P window (d) | R_pea (Re) | SNR_pea now | n future sectors | P_exist | p_tr | P_det_new | E_new |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for r in fut.itertuples():
    lines.append(f"| {r.TIC} | {r.TOI_in}/{r.TOI_out} | {r.P_lo:.2f}-{r.P_hi:.2f} | {r.R_pea:.2f} | {r.SNR_pea_now:.1f} | {r.n_future} | "
                 f"{r.P_exist:.2f} | {r.ptr_1p5:.2f} | {r.P_det_new:.2f} | {r.E_new:.3f} |")
(ROOT / "notes" / "PREREG_TESS_draft_v0.md").write_text("\n".join(lines))
print(len(fut), "gaps; expected new detections %.2f" % fut.E_new.sum())
print(fut[["TIC", "TOI_in", "P_lo", "P_hi", "SNR_pea_now", "n_future", "P_exist", "ptr_1p5", "P_det_new", "E_new"]].head(15).round(3).to_string())
