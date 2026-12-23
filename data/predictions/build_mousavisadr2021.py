"""Mousavi-Sadr, Gozaliasl & Jassur 2021 (PASA; arXiv:2102.08066 v1).

Tables 3 (systems with only extrapolated predictions) and 4 (interpolated + extrapolated) of the
arXiv LaTeX source. Every prediction row ends with the same six cells:
  Period & F2 & ON & R_Max & M_Max & P_tr
so rows are parsed from the right; this also handles rows that were typeset with the other
table's column layout (e.g. Kepler-127, Kepler-1542 inside Table 3).
ON = orbital number in the TB sequence (0 = innermost detected planet); 'E' = extrapolated,
'H' = in the HZ, 'C' = period already flagged as a KOI candidate in the NASA Exoplanet Archive.
Also writes mousavisadr2021_bl15_hits.csv (their Table 5: planets detected since BL15).
"""
import os
import re

import pandas as pd

from w7_common import RAW, STD_COLS, parse_asym, strip_tex, system_to_id, tex_rows, write


def main():
    tex = open(os.path.join(RAW, "src_2102.08066/main.tex")).read()
    lines = tex.splitlines()

    def blocks(start_line, end_line):
        seg = "\n".join(lines[start_line - 1:end_line])
        return re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", seg, re.S)

    t3 = blocks(429, 597)      # Table 3 and its continuations
    t4 = blocks(598, 1030)     # Table 4 and its continuations
    rows = []
    for tab, blks in (("3", t3), ("4", t4)):
        sysn = disc = f1 = None
        meta = {}
        for b in blks:
            for f in tex_rows(b):
                if "Host name" in f[0] or len(f) < 7:
                    continue
                name = strip_tex(f[0])
                if name:
                    sysn, disc, f1 = name, strip_tex(f[1]), strip_tex(f[2])
                    if len(f) == 12:
                        meta = dict(chi2dof_i=strip_tex(f[3]), m_slope=strip_tex(f[4]), b_intercept=strip_tex(f[5]))
                    elif len(f) == 15:
                        meta = dict(chi2dof_i=strip_tex(f[3]), chi2dof_f=strip_tex(f[4]), gamma=strip_tex(f[5]),
                                    dgamma=strip_tex(f[6]), m_slope=strip_tex(f[7]), b_intercept=strip_tex(f[8]))
                    else:
                        meta = {}
                if name:
                    hdr_cells = len(f)
                if sysn == "Solar System":
                    continue
                per, f2, on, rmax, mmax, ptr = f[-6:]
                P, plus, minus, _, _ = parse_asym(strip_tex(per) if "substack" not in per else per)
                if P is None:
                    print("unparsed period:", tab, sysn, f)
                    continue
                on = strip_tex(on)
                rows.append(dict(table=tab, system=sysn, discovery_method=disc, F1_in_BL13_BL15=f1,
                                 P_pred=P, P_plus=plus, P_minus=minus, F2_consistent_with_BL=strip_tex(f2),
                                 ON=on, Rmax_Rearth=strip_tex(rmax), Mmax_Mearth=strip_tex(mmax),
                                 Ptr_percent=strip_tex(ptr), ncells=len(f), system_header_cells=hdr_cells, **meta))
    d = pd.DataFrame(rows)
    d["ON_num"] = d.ON.str.extract(r"^(\d+)")[0].astype(int)
    d["ON_flags"] = d.ON.str.replace(r"^\d+\s*", "", regex=True).str.replace(" ", "")
    # Table 3 rows carry no 'E' flag (all its predictions are extrapolations); rows typeset in the
    # Table-4 layout inside Table 3 (15-cell system header, e.g. Kepler-1542) keep their own flags.
    d["is_E"] = d.ON_flags.str.contains("E") | ((d.table == "3") & (d.system_header_cells == 12))
    print(f"rows: {len(d)}, systems: {d.system.nunique()}, E: {d.is_E.sum()}, non-E: {(~d.is_E).sum()}; "
          f"by table: {d.groupby('table').size().to_dict()}; systems with interpolation: {d[~d.is_E].system.nunique()}")
    print("cells per row:", d.ncells.value_counts().to_dict())
    # number of detected planets implied by ON numbering (only for interpolated systems)
    g = d.groupby("system")
    implied = (g.ON_num.max() + 1 - g.size())
    d["n_detected_implied_by_ON"] = d.system.map(implied)
    out = pd.DataFrame(dict(
        source="Mousavi-Sadr, Gozaliasl & Jassur 2021 (arXiv:2102.08066)", pub_date="2021-02-16",
        system=d.system, pred_label="ON" + d.ON.str.replace(" ", ""), P_pred=d.P_pred,
        P_lo=d.P_pred - d.P_minus, P_hi=d.P_pred + d.P_plus,
        kind=["extrapolated_outer" if e else ("extrapolated_inner" if n == 0 else "interpolated")
              for e, n in zip(d.is_E, d.ON_num)]))
    out = pd.concat([out, d.drop(columns=["system", "P_pred"])], axis=1)
    ids = out.system.map(system_to_id)
    out["kic_or_tic"] = [i[0] for i in ids]
    out["notes"] = ("P_lo/P_hi = P -/+ quoted asymmetric errors; kind from ON flag 'E' (beyond outermost detected); "
                    "other predictions are interior insertions (ON>0) by construction; "
                    "n_detected_implied_by_ON = max(ON)+1 - n_predicted (valid when the outermost detected planet "
                    "precedes the E prediction)")
    print("kind:", out.kind.value_counts().to_dict(), "; KIC/TIC found:", out.kic_or_tic.notna().sum())
    write(out, "mousavisadr2021.csv", STD_COLS)

    # HZ table (Table 2) cross-check: are all HZ predictions present in Tables 3-4?
    seg = "\n".join(lines[305:366])
    hz = []
    sysn = None
    for f in tex_rows(re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", seg, re.S)[0]):
        if f[0].strip().startswith("Panel"):
            continue
        if strip_tex(f[1]):
            sysn = strip_tex(f[1])
        hz.append((sysn, parse_asym(f[3])[0]))
    have = set(zip(out.system, out.P_pred))
    missing = [h for h in hz if h not in have]
    print(f"HZ table rows: {len(hz)}; not found in Tables 3-4: {missing}")

    # Table 5: planets detected since BL15
    seg = tex[tex.index("Systems with detected planets since predictions"):]
    seg = seg[:seg.index("\\end{tabular}")]
    t5 = []
    for f in tex_rows(seg):
        if "Host name" in f[0] or len(f) < 6:
            continue
        bl = strip_tex(f[2])
        blv, ble = (parse_asym(f[2])[0], parse_asym(f[2])[1]) if bl != "N/A" else (None, None)
        ov = parse_asym(f[3]) if strip_tex(f[3]) != "N/A" else (None,) * 5
        t5.append(dict(source="Mousavi-Sadr et al. 2021 Table 5", system=strip_tex(f[0]),
                       detected_P=float(strip_tex(f[1])), BL15_pred_P=blv, BL15_pred_err=ble,
                       MS21_pred_P=ov[0], MS21_pred_plus=ov[1], MS21_pred_minus=ov[2],
                       BL15_err_percent=strip_tex(f[4]), MS21_err_percent=strip_tex(f[5])))
    write(pd.DataFrame(t5), "mousavisadr2021_bl15_hits.csv")


if __name__ == "__main__":
    main()
