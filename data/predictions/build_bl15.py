"""Bovaird, Lineweaver & Jacobsen 2015 (MNRAS 448, 3608; arXiv:1412.6230).

Source: VizieR J/MNRAS/448/3608 (tables C1, C2), fetched from the CfA mirror
(vizier.cfa.harvard.edu) because vizier.cds.unistra.fr returned HTTP 404 on 20 Dec 2026.
Cross-checked against the LaTeX longtable in the arXiv v3 source (PredictionsV18.tex).
"""
import io
import os
import re

import pandas as pd

from w7_common import HERE, RAW, STD_COLS, parse_pm, strip_tex, system_to_id, tex_rows, write


def read_vizier_tsv(path):
    txt = open(path).read()
    tables = {}
    for block in re.split(r"\n#Table\t", txt)[1:]:
        name = block.split(":", 1)[0].strip()
        lines = [l for l in block.splitlines()[1:] if l.strip() and not l.startswith("#")]
        # header, units, dashes, data
        hdr = lines[0].split("\t")
        data = [l.split("\t") for l in lines[3:]]
        df = pd.DataFrame(data, columns=hdr)
        df = df.apply(lambda c: c.str.strip())
        tables[name] = df
    return tables


def main():
    t = read_vizier_tsv(os.path.join(RAW, "viz_bovaird2015.tsv"))
    c2 = t["J_MNRAS_448_3608_tablec2"].copy()
    c1 = t["J_MNRAS_448_3608_tablec1"].copy()
    for df in (c1, c2):
        for c in ["Per", "e_Per", "a", "Rmax", "Teff", "Ptrans", "Np"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    print(f"VizieR C2 rows {len(c2)}, systems {c2.Name.nunique()}; C1 rows {len(c1)}, systems {c1.Name.nunique()}")
    c1key = set(zip(c1.Name, c1.Np, c1.Per))
    out = pd.DataFrame(dict(
        source="Bovaird, Lineweaver & Jacobsen 2015 (arXiv:1412.6230)", pub_date="2014-12-19",
        system=c2.Name, pred_label=c2.Np.astype(int).astype(str) + c2.n_Np.fillna(""),
        P_pred=c2.Per, P_err=c2.e_Per, P_lo=c2.Per - c2.e_Per, P_hi=c2.Per + c2.e_Per,
        kind=["extrapolated_outer" if x == "E" else "interpolated" for x in c2.n_Np.fillna("")],
        a_AU=c2.a, Rmax_Rearth=c2.Rmax, Teff_K=c2.Teff, Ptrans=c2.Ptrans,
        n_inserted=c2.Nins, gamma=c2.Gamma, dgamma=c2.DGamma, chi2dof_i=c2["chi2/dofi"], chi2dof_f=c2["chi2/doff"],
        in_tableC1_high_Ptrans=[(a, b, c) in c1key for a, b, c in zip(c2.Name, c2.Np, c2.Per)],
        notes=("VizieR J/MNRAS/448/3608/tablec2; P_lo/P_hi = Per -/+ e_Per (rms); kind from n_Np='E' "
               "(E = beyond outermost detected planet); un-flagged = inserted between detected planets")))
    ids = out.system.map(system_to_id)
    out["kic_or_tic"] = [i[0] for i in ids]
    print("kind counts:", out.kind.value_counts().to_dict(), "; in C1:", out.in_tableC1_high_Ptrans.sum(),
          "; missing KIC:", out.kic_or_tic.isna().sum())

    # cross-check with LaTeX longtable (all 228)
    tex = open(os.path.join(RAW, "src_1412.6230/PredictionsV18.tex")).read()
    i = tex.index("All 228 Planet Predictions")
    blk = tex[tex.index("\\endlastfoot", i):tex.index("\\end{longtable}", i)]
    sysn, rows = None, []
    for f in tex_rows(blk):
        if len(f) < 12:
            continue
        if strip_tex(f[0]):
            sysn = strip_tex(f[0])
        P, e = parse_pm(f[7])
        rows.append((sysn, P, e))
    lt = pd.DataFrame(rows, columns=["system", "P", "e"])
    m = out.merge(lt, left_on=["system", "P_pred", "P_err"], right_on=["system", "P", "e"], how="outer", indicator=True)
    print("LaTeX rows:", len(lt), "; VizieR vs LaTeX match:", m._merge.value_counts().to_dict())
    if (m._merge != "both").any():
        print(m[m._merge != "both"][["system", "P_pred", "P_err", "P", "e", "_merge"]])
    write(out, "bovaird2015.csv", STD_COLS)


if __name__ == "__main__":
    main()
