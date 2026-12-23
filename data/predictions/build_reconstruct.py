"""Reconstructed INPUT planet lists for sources whose papers do not tabulate them.

These are NOT published tables. For each predicted system we list the catalogue planets that could
have been known at the paper date, with enough provenance to decide, and we test the reconstruction
against constraints stated by the paper itself.

Kepler (KOI) systems: union of the NASA Exoplanet Archive KOI activity tables
  q1_q6_koi, q1_q8_koi, q1_q12_koi, q1_q16_koi, q1_q17_dr24_koi (raw/koi_hist/, fetched 20 Dec 2026 via TAP)
  plus data/cumulative.csv. Each KOI gets first_table = earliest activity table containing it and
  first_table_pdisp = koi_pdisposition in that table. A KOI is a likely input if its first_table is in the
  set assumed public at the paper date and it was not a pipeline FALSE POSITIVE there.
Non-KOI systems: data/pscomppars.csv planets with disc_year <= paper year (or < for early-year papers).

Validation per system: n_inputs vs what the paper implies, E-predictions beyond the outermost input,
interpolations inside [min, max] of the inputs; and, for Mousavi-Sadr 2021, the ON numbering.
"""
import os
import re

import numpy as np
import pandas as pd

from w7_common import DATA, HERE, INPUT_COLS, RAW, _cum, write

TABLES = ["q1_q6_koi", "q1_q8_koi", "q1_q12_koi", "q1_q16_koi", "q1_q17_dr24_koi"]


def koi_history():
    frames = []
    for k, t in enumerate(TABLES):
        d = pd.read_csv(os.path.join(RAW, "koi_hist", t + ".csv"), low_memory=False,
                        usecols=["kepid", "kepoi_name", "koi_period", "koi_pdisposition", "koi_prad"])
        d["table"] = t
        d["order"] = k
        frames.append(d)
    c = _cum[["kepid", "kepoi_name", "koi_period", "koi_pdisposition", "koi_prad"]].copy()
    c["table"] = "cumulative_2026"
    c["order"] = len(TABLES)
    allk = pd.concat(frames + [c], ignore_index=True)
    allk = allk.sort_values("order")
    first = allk.groupby("kepoi_name").first().reset_index()
    first = first.rename(columns={"table": "first_table", "koi_pdisposition": "first_table_pdisp",
                                  "koi_period": "P_first_table", "koi_prad": "Rp_first_table"})
    cur = _cum.set_index("kepoi_name")[["koi_disposition", "kepler_name", "koi_period"]]
    first = first.join(cur, on="kepoi_name")
    # was it ever a pipeline FP before the paper? keep the per-table dispositions for inspection
    piv = allk.pivot_table(index="kepoi_name", columns="table", values="koi_pdisposition", aggfunc="first")
    piv.columns = [f"pdisp_{c}" for c in piv.columns]
    return first.join(piv, on="kepoi_name")


KH = None


def kepler_inputs(kic, public_tables):
    k = KH[KH.kepid == kic].copy()
    k["likely_input"] = k.first_table.isin(public_tables) & (k.first_table_pdisp != "FALSE POSITIVE")
    return k.sort_values("P_first_table")


def check(pred, inputs_P, require_n=None):
    flags = []
    if not len(inputs_P):
        return "no inputs found"
    lo, hi = min(inputs_P), max(inputs_P)
    for P, kind in pred:
        if kind == "extrapolated_outer" and not P > hi:
            flags.append(f"E-pred {P} <= max input {hi:.3g}")
        if kind == "interpolated" and not (lo < P < hi):
            flags.append(f"interp {P} outside [{lo:.3g},{hi:.3g}]")
    if require_n is not None and len(inputs_P) != require_n:
        flags.append(f"n_inputs {len(inputs_P)} != implied {require_n}")
    return "; ".join(flags) if flags else "ok"


def build_kepler_source(pred_csv, src_name, out_name, public_tables, min_n=None, label=""):
    pr = pd.read_csv(os.path.join(HERE, pred_csv))
    pr = pr[pr.kic_or_tic.notna()]
    rows, summ = [], []
    for (sysn, kic), g in pr.groupby(["system", "kic_or_tic"]):
        k = kepler_inputs(int(kic), public_tables)
        li = k[k.likely_input]
        P = li.P_first_table.tolist()
        req = None
        if "n_detected_implied_by_ON" in g.columns:
            req = int(g.n_detected_implied_by_ON.iloc[0])
        st = check(list(zip(g.P_pred, g.kind)), P, req)
        if min_n and len(P) < min_n:
            st = (st + "; " if st != "ok" else "") + f"n_inputs {len(P)} < {min_n}"
        summ.append(dict(system=sysn, kic=int(kic), n_likely_inputs=len(P), check=st))
        for r in k.itertuples():
            rows.append(dict(source=src_name, system=sysn, planet_label=r.kepoi_name, P=r.P_first_table,
                             kic=int(kic), likely_input=r.likely_input, first_table=r.first_table,
                             first_table_pdisp=r.first_table_pdisp, disposition_cumulative_2026=r.koi_disposition,
                             kepler_name=r.kepler_name, P_cumulative_2026=r.koi_period,
                             system_check=st,
                             input_provenance=("RECONSTRUCTED (not in paper): NASA Exoplanet Archive KOI activity tables; "
                                               f"likely_input = first_table in {public_tables} and not pipeline FP there {label}")))
    s = pd.DataFrame(summ)
    n_ok = (s.check == "ok").sum()
    print(f"{out_name}: systems {len(s)}, consistent with paper constraints {n_ok}; examples of failures:")
    print(s[s.check != "ok"].head(8).to_string(index=False))
    write(pd.DataFrame(rows), out_name, INPUT_COLS)
    return s


def build_ps_source(pred_csv, src_name, out_name, max_year, label=""):
    ps = pd.read_csv(os.path.join(DATA, "pscomppars.csv"), low_memory=False)
    pr = pd.read_csv(os.path.join(HERE, pred_csv))
    pr = pr[pr.kic_or_tic.isna()]
    rows, summ = [], []
    alias = {"Gliese 876": "GJ 876", "Gl 876": "GJ 876", "Gl 581": "GJ 581", "ups And": "ups And", "mu Ara": "HD 160691"}
    for sysn, g in pr.groupby("system"):
        h = alias.get(sysn, sysn)
        c = ps[ps.hostname == h].sort_values("pl_orbper")
        c = c.assign(likely_input=c.disc_year <= max_year)
        P = c[c.likely_input].pl_orbper.tolist()
        req = int(g.n_detected_implied_by_ON.iloc[0]) if "n_detected_implied_by_ON" in g.columns else None
        st = check(list(zip(g.P_pred, g.kind)), P, req) if len(c) else "host not in pscomppars"
        summ.append(dict(system=sysn, n_likely_inputs=len(P), check=st))
        for r in c.itertuples():
            rows.append(dict(source=src_name, system=sysn, planet_label=r.pl_name, P=r.pl_orbper, disc_year=r.disc_year,
                             discoverymethod=r.discoverymethod, likely_input=r.likely_input, system_check=st,
                             input_provenance=("RECONSTRUCTED (not in paper): data/pscomppars.csv (20 Dec 2026), "
                                               f"likely_input = disc_year <= {max_year}; periods are current values {label}")))
    s = pd.DataFrame(summ)
    print(f"{out_name}: systems {len(s)}, consistent {(s.check == 'ok').sum()}; failures:")
    print(s[s.check != "ok"].head(8).to_string(index=False))
    write(pd.DataFrame(rows), out_name, INPUT_COLS)
    return s


def main():
    global KH
    KH = koi_history()
    # Bovaird & Lineweaver 2013: test two assumptions about which KOI deliveries were public in Apr-Aug 2013
    res = {}
    for tabs in (["q1_q6_koi", "q1_q8_koi"], ["q1_q6_koi", "q1_q8_koi", "q1_q12_koi"]):
        s = build_kepler_source("bovaird2013.csv", "Bovaird & Lineweaver 2013 (arXiv:1304.3341)",
                                "bovaird2013_inputs_reconstructed.csv", tabs, min_n=4)
        res[tuple(tabs)] = (s.check == "ok").sum()
    best = max(res, key=res.get)
    print("BL13 best table set:", best, res)
    build_kepler_source("bovaird2013.csv", "Bovaird & Lineweaver 2013 (arXiv:1304.3341)",
                        "bovaird2013_inputs_reconstructed.csv", list(best), min_n=4,
                        label=f"(table set chosen as most consistent: {res})")
    build_ps_source("bovaird2013.csv", "Bovaird & Lineweaver 2013 (arXiv:1304.3341)",
                    "bovaird2013_inputs_reconstructed_rv.csv", 2012)

    res = {}
    for tabs in (["q1_q6_koi", "q1_q8_koi", "q1_q12_koi"], ["q1_q6_koi", "q1_q8_koi", "q1_q12_koi", "q1_q16_koi"]):
        s = build_kepler_source("bovaird2015.csv", "Bovaird, Lineweaver & Jacobsen 2015 (arXiv:1412.6230)",
                                "bovaird2015_inputs_reconstructed.csv", tabs, min_n=3)
        res[tuple(tabs)] = (s.check == "ok").sum()
    best = max(res, key=res.get)
    print("BL15 best table set:", best, res)
    build_kepler_source("bovaird2015.csv", "Bovaird, Lineweaver & Jacobsen 2015 (arXiv:1412.6230)",
                        "bovaird2015_inputs_reconstructed.csv", list(best), min_n=3,
                        label=f"(table set chosen as most consistent: {res})")

    # Mousavi-Sadr et al. 2021: confirmed planets (pscomppars) discovered <= 2020, all systems
    ps = pd.read_csv(os.path.join(DATA, "pscomppars.csv"), low_memory=False)
    pr = pd.read_csv(os.path.join(HERE, "mousavisadr2021.csv"))
    rows, summ = [], []
    for sysn, g in pr.groupby("system"):
        c = ps[ps.hostname == sysn].sort_values("pl_orbper")
        c = c.assign(likely_input=c.disc_year <= 2020)
        P = c[c.likely_input].pl_orbper.tolist()
        req = int(g.n_detected_implied_by_ON.iloc[0])
        st = check(list(zip(g.P_pred, g.kind)), P, req) if len(c) else "host not in pscomppars"
        summ.append(dict(system=sysn, n_likely=len(P), implied=req, check=st))
        for r in c.itertuples():
            rows.append(dict(source="Mousavi-Sadr, Gozaliasl & Jassur 2021 (arXiv:2102.08066)", system=sysn,
                             planet_label=r.pl_name, P=r.pl_orbper, disc_year=r.disc_year,
                             discoverymethod=r.discoverymethod, likely_input=r.likely_input,
                             n_detected_implied_by_ON=req, system_check=st,
                             input_provenance=("RECONSTRUCTED (not in paper): data/pscomppars.csv (20 Dec 2026), "
                                               "likely_input = disc_year <= 2020; periods are current values")))
    s = pd.DataFrame(summ)
    print(f"MS21: systems {len(s)}, consistent {(s.check == 'ok').sum()}, count matches ON {(s.n_likely == s.implied).sum()}")
    print(s[s.check != "ok"].head(10).to_string(index=False))
    write(pd.DataFrame(rows), "mousavisadr2021_inputs_reconstructed.csv", INPUT_COLS)
    s.to_csv(os.path.join(HERE, "raw", "ms21_reconstruct_check.csv"), index=False)


if __name__ == "__main__":
    main()
