"""Bovaird & Lineweaver 2013 (arXiv:1304.3341, all four arXiv versions) and
Huang & Bakos 2014 (arXiv:1405.2259) prediction tables.

Outputs:
  bovaird2013.csv              union of predictions across arXiv v1-v4 (one row per unique prediction)
  bovaird2013_inputs.csv       NOT listed in paper; see bovaird2013_inputs_reconstructed.csv (build_reconstruct.py)
  huangbakos2014.csv           the BL13-v1 predictions HB14 searched (97 in 56 systems) with outcome
  huangbakos2014_inputs.csv    KOIs listed in HB14 Table 1 ("O" rows) for the 6 systems with detections
  huangbakos2014_detections.csv  new candidates ("N" rows) of HB14 Table 1
"""
import os
import re

import pandas as pd

from w7_common import RAW, STD_COLS, INPUT_COLS, parse_pm, strip_tex, system_to_id, tex_rows, write

VERSIONS = {  # version -> (tex path, arXiv submission date)
    "v1": ("src_1304.3341v1/TBv24.tex", "2013-04-11"),
    "v2": ("src_1304.3341v2/TBv25.tex", "2013-05-27"),
    "v3": ("src_1304.3341v3/TBv27.tex", "2013-06-30"),
    "v4": ("src_1304.3341/TBv30.tex", "2013-08-01"),
}
RV_SYSTEMS = {"Gliese 876", "Gl 876", "ups And", "mu Ara", "Gl 581", "55 Cnc", "HD 40307",
              "HR 8799", "HD 10180"}


def table_block(tex, caption_key):
    i = tex.index(caption_key)
    j = tex.index("\\midrule", i)
    k = tex.index("\\end{tabular}", j)
    return tex[j + len("\\midrule"):k]


def parse_version(ver):
    path, vdate = VERSIONS[ver]
    tex = open(os.path.join(RAW, path)).read()
    out = []
    # Table 2: systems with interpolated and extrapolated predictions
    sysname = None
    meta = {}
    for f in tex_rows(table_block(tex, "Systems With Interpolated and Extrapolated")):
        if len(f) < 12:
            continue
        name = strip_tex(f[0])
        if name:
            sysname = name
            meta = dict(n_inserted=f[1], gamma=f[2], dgamma=f[3], chi2dof_i=f[4], chi2dof_f=f[5])
        lab = strip_tex(f[6]).replace("E c", "E").replace(" ", "")
        lab = re.sub(r"\^?c$", "", lab)
        P, e = parse_pm(f[7])
        out.append(dict(system=sysname, pred_label=lab, P_pred=P, P_err=e, a_AU=strip_tex(f[8]),
                        Rmax_Rearth=strip_tex(f[9]), Mmax_Mearth=strip_tex(f[10]),
                        Teff_K=strip_tex(f[11]), table="2", **meta))
    # Table 3: systems with only extrapolated predictions
    for f in tex_rows(table_block(tex, "Systems With Only Extrapolated")):
        if len(f) < 7:
            continue
        P, e = parse_pm(f[2])
        out.append(dict(system=strip_tex(f[0]), pred_label="1E", P_pred=P, P_err=e,
                        a_AU=strip_tex(f[3]), Rmax_Rearth=strip_tex(f[4]), Mmax_Mearth=strip_tex(f[5]),
                        Teff_K=strip_tex(f[6]), table="3", chi2dof_i=f[1], n_inserted="0"))
    df = pd.DataFrame(out)
    df["version"] = ver
    df["version_date"] = vdate
    return df


def main():
    allv = pd.concat([parse_version(v) for v in VERSIONS], ignore_index=True)
    for v in VERSIONS:
        d = allv[allv.version == v]
        print(f"BL13 {v}: {len(d)} predictions in {d.system.nunique()} systems "
              f"({(~d.pred_label.str.endswith('E')).sum()} interpolated, {d.pred_label.str.endswith('E').sum()} extrapolated)")
    allv["key"] = allv.system + "|" + allv.P_pred.astype(str) + "|" + allv.P_err.astype(str)
    rows = []
    for key, g in allv.groupby("key", sort=False):
        g = g.sort_values("version")
        last = g.iloc[-1]
        r = last.to_dict()
        r["versions"] = ";".join(g.version)
        r["first_version"] = g.version.iloc[0]
        r["first_version_date"] = g.version_date.iloc[0]
        r["in_published_v4"] = "v4" in set(g.version)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["source"] = "Bovaird & Lineweaver 2013 (arXiv:1304.3341)"
    df["pub_date"] = "2013-04-11"
    ids = df.system.map(system_to_id)
    df["kic_or_tic"] = [i[0] for i in ids]
    df["P_lo"] = df.P_pred - df.P_err
    df["P_hi"] = df.P_pred + df.P_err
    df["kind"] = ["extrapolated_outer" if l.endswith("E") else "interpolated" for l in df.pred_label]
    df["detection_method_of_system"] = ["RV/imaging" if s in RV_SYSTEMS else "Kepler transit" for s in df.system]
    df["notes"] = ("P_lo/P_hi = P_pred -/+ quoted 1-sigma; kind from the paper's 'E' flag "
                   "(E = beyond outermost detected planet); un-flagged insertions lie between detected planets by construction; "
                   "pred_label = paper's 'Inserted Planet #' (with E)")
    df = df.drop(columns=["key", "version", "version_date"])
    df = df.sort_values(["first_version", "system", "P_pred"]).reset_index(drop=True)
    write(df, "bovaird2013.csv", STD_COLS)

    # ------------------------------------------------------------ Huang & Bakos 2014
    # HB14 Sec. 2 quotes "141 additional exoplanets in 68 systems" -> the v3/v4 list (v3 == v4).
    # Exception: for KOI-2722 HB14 Table 1 uses the v1 prediction (16.8 d), because v3/v4 already
    # contain KOI-2722.05 (the planet HB14 detected); we use HB14's Table-1 rows for that system.
    v1 = allv[allv.version == "v4"].copy()
    excluded = {"KOI-701": "same system as Kepler-62 (HB14 Sec. 2)",
                "KOI-1151": "period of .01 doubled -> no insertion needed (HB14 Sec. 2)",
                "KOI-1198": "4th candidate KOI-1198.04 not recovered (HB14 Sec. 2)",
                "KOI-245": "4th candidate KOI-245.04 not recovered (HB14 Sec. 2)"}
    kep = v1[~v1.system.isin(RV_SYSTEMS)]
    searched = kep[~kep.system.isin(excluded)].copy()
    v1only = allv[(allv.version == "v1") & (allv.system == "KOI-2722")]
    searched = pd.concat([searched[searched.system != "KOI-2722"], v1only], ignore_index=True)
    print(f"HB14: BL13 v4 Kepler systems {kep.system.nunique()}, predictions {len(kep)}; "
          f"after HB14 exclusions {searched.system.nunique()} systems, {len(searched)} predictions")

    # HB14 Table 1 (planet.tex)
    ptex = open(os.path.join(RAW, "src_1405.2259/planet.tex")).read()
    hb = []
    kic = None
    for f in tex_rows(ptex):
        if len(f) < 10:
            continue
        if f[0].strip():
            kic = int(f[0])
        koi = strip_tex(re.sub(r"\\tablenotemark\{[a-z]\}", "", f[3]))
        hb.append(dict(kic=kic, chi2nu=f[1].strip(), origin=f[2].strip(), koi=koi, period_raw=strip_tex(f[4]),
                       epoch=strip_tex(f[5]), rp_rs=strip_tex(f[6]), rp_re=strip_tex(f[7]), snr=f[8].strip(),
                       dsp=strip_tex(re.sub(r"\\tablenotemark\{[a-z]\}", "", f[9]))))
    hb = pd.DataFrame(hb)
    hb["koi_sys"] = "KOI-" + hb.koi.str.extract(r"K0*(\d+)\.")[0]
    hb["P"] = hb.period_raw.str.extract(r"^([\d.]+)")[0].astype(float)

    inp = hb[hb.origin == "O"].copy()
    write(pd.DataFrame(dict(source="Huang & Bakos 2014 (arXiv:1405.2259)", system=inp.koi_sys,
                            planet_label=inp.koi, P=inp.P,
                            input_provenance="HB14 Table 1 'O' rows (Kepler KOI list used by HB14; Q1-Q15)",
                            kic=inp.kic, rp_re=inp.rp_re, snr=inp.snr, dsp=inp.dsp)),
          "huangbakos2014_inputs.csv", INPUT_COLS)
    det = hb[hb.origin == "N"].copy()
    write(pd.DataFrame(dict(source="Huang & Bakos 2014 (arXiv:1405.2259)", system=det.koi_sys, kic=det.kic,
                            label=det.koi, P=det.P, period_raw=det.period_raw, epoch_bjd_minus_2454000=det.epoch,
                            rp_rs=det.rp_rs, rp_re=det.rp_re, snr=det.snr, dsp=det.dsp)),
          "huangbakos2014_detections.csv")

    # predictions HB14 lists in Table 1 (I/E rows) and which detection they matched.
    # Matches as stated in HB14 text/BL15 Table 1 (5 matches; KOI-733 detection was not predicted)
    matched = {("KOI-719", 14.0): ("K00719.a", 15.7687), ("KOI-1336", 26.0): ("K01336.a", 27.5066),
               ("KOI-1952", 13.0): ("K01952.a", 13.27242), ("KOI-2722", 16.8): ("K02722.a", 16.5339),
               ("KOI-2859", 5.2): ("K02859.a", 5.43105)}
    hb_pred = hb[hb.origin.isin(["I", "E"])].copy()
    hb_pred_P = {(r.koi_sys, round(parse_pm(r.period_raw)[0], 3)): r for r in hb_pred.itertuples()}

    rows = []
    for r in searched.itertuples():
        key = (r.system, round(r.P_pred, 3))
        m = matched.get(key)
        t1 = hb_pred_P.get(key)
        rows.append(dict(
            source="Huang & Bakos 2014 (arXiv:1405.2259)", pub_date="2014-05-09", system=r.system,
            pred_label=r.pred_label, P_pred=r.P_pred, P_lo=r.P_pred - r.P_err, P_hi=r.P_pred + r.P_err,
            kind="extrapolated_outer" if r.pred_label.endswith("E") else "interpolated",
            found=bool(m), found_label=m[0] if m else None, found_P=m[1] if m else None,
            listed_in_hb14_table1=t1 is not None, hb14_label=t1.koi if t1 is not None else None,
            hb14_period_as_printed=t1.period_raw if t1 is not None else None,
            prediction_source=("BL13 arXiv v1 (2013-04-11) Table 3" if r.system == "KOI-2722" else "BL13 arXiv v3/v4 (2013-06-30/08-01) Tables 2-3"),
            notes=("found=True: HB14 report a new candidate within ~1 sigma of this prediction; "
                   "found=False: not reported as detected (HB14: null results in the majority of systems; "
                   "per-prediction non-detections are not tabulated)")))
    out = pd.DataFrame(rows)
    ids = out.system.map(system_to_id)
    out["kic_or_tic"] = [i[0] for i in ids]
    print(f"HB14 searched predictions: {len(out)}; found: {out.found.sum()}; listed in Table 1: {out.listed_in_hb14_table1.sum()}")
    # Table-1 prediction rows that did not match a v1 prediction (diagnostic)
    for k, r in hb_pred_P.items():
        if k not in {(a, round(b, 3)) for a, b in zip(searched.system, searched.P_pred)}:
            print("  HB14 Table-1 prediction not matched to BL13 v1:", k, r.period_raw)
    write(out, "huangbakos2014.csv", STD_COLS)
    ex = pd.DataFrame([dict(system=k, reason=v) for k, v in excluded.items()])
    ex.to_csv(os.path.join(os.path.dirname(__file__), "huangbakos2014_excluded_systems.csv"), index=False)


if __name__ == "__main__":
    main()
