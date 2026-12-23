"""DYNAMITE predictions: Dietrich & Apai 2020 (arXiv:2007.06745) and
Turtelboom, Dietrich, Dressing & Harada 2025 (arXiv:2409.03852).

Outputs
  dietrichapai2020.csv          Tables 2 (PRM) and 3 (PCM) of D20: peak period with 1-sigma MC errors, 52 systems x 2 models
  dietrichapai2020_inputs.csv   transiting planets used as DYNAMITE input, from the authors' public code
                                (github.com/JamieDietrich/dynamite, src/dynamite_targets.py at commit 87c2804, 2020-07-11)
  turtelboom2025_v1v3_2020sample.csv  Table summary_DYNv1 + summary_DYNv3: v1 and v3 PRM/PCM peaks (+/- errors) for the 52 systems
  turtelboom2025_newplanets.csv       'New TOIs since 2020' columns of the same tables (the audit targets)
  turtelboom2025_v3_2024sample.csv    Tables dynv3predsPRM / dynv3predsPCM: v3 predictions for the 183-system 2024 sample
"""
import os
import re

import numpy as np
import pandas as pd

from w7_common import INPUT_COLS, RAW, STD_COLS, TOI_TABLE, classify, parse_asym, strip_tex, tex_rows, toi_to_tic, write

D20_DATE = "2020-07-14"


def d20_inputs():
    src = open(os.path.join(RAW, "dynamite_repo/targets_2020-07-11_87c2804.py")).read()
    src = src.replace("from mrexo import predict_from_measurement as pfm", "")
    ns = {}

    def pfm(*a, **k):  # mass->radius call only used in 'test' variants; not needed for periods
        return (np.nan, (np.nan, np.nan), None)

    ns["pfm"] = pfm
    exec(src, ns)
    tg = ns["dynamite_targets"]().targets
    rows = []
    for name, val in tg.items():
        if not name.startswith("TOI") or "test" in name:
            continue
        star = val[0]
        for k, p in enumerate(val[1:], start=1):
            P = p[-1] if not isinstance(p[-1], str) else p[-2]
            rad = p[1] if not isinstance(p[1], tuple) else p[1][0]
            rows.append(dict(system=name, planet_label=f"input{k}", P=float(P),
                             R_input=rad if np.isscalar(rad) else None, Rstar=star[0], Mstar=star[2]))
    return pd.DataFrame(rows)


def main():
    tex = open(os.path.join(RAW, "src_2007.06745/main.tex")).read()

    def table(label):
        i = tex.index(label)
        b = tex[tex.index("\\hline", tex.index("System &", i)):tex.index("\\end{tabular}", i)]
        out = []
        for f in tex_rows(b):
            if len(f) < 6:
                continue
            sysn = strip_tex(f[0])
            P, plus, minus, _, _ = parse_asym(f[1])
            R, rp, rm, _, _ = parse_asym(f[2])
            out.append(dict(system=sysn, P_pred=P, P_plus=plus, P_minus=minus, R_pred=R, R_plus=rp, R_minus=rm,
                            Rstar=strip_tex(f[3]), depth_ppm=strip_tex(f[4]), transit_prob=strip_tex(f[5])))
        return pd.DataFrame(out)

    prm = table("label{tab:vals_epos}")
    pcm = table("label{tab:vals_hfr}")
    prm["model"] = "PRM (period ratio, EPOS-based)"
    pcm["model"] = "PCM (clustered periods, SysSim-based)"
    print("D20 PRM rows", len(prm), "PCM rows", len(pcm))
    d20 = pd.concat([prm, pcm], ignore_index=True)

    inp = d20_inputs()
    d20sys = set(d20.system)
    inp = inp[inp.system.isin(d20sys)].copy()
    print("D20 systems with code inputs:", inp.system.nunique(), "of", len(d20sys),
          "; missing:", sorted(d20sys - set(inp.system)))
    # cross-check inputs against ExoFOP TOIs alerted before arXiv v1
    T = TOI_TABLE.copy()
    T["alert"] = pd.to_datetime(T["Date TOI Alerted (UTC)"], errors="coerce")
    # fallback: one-to-one match of each input planet to an ExoFOP TOI of the same host: minimise |log P ratio|,
    # allowing factor-2 period aliases (later period revisions, e.g. TOI-1468.01 7.77 d -> 15.53 d)
    chk = {}
    for s_, g in inp.groupby("system"):
        toi = int(s_.split()[1])
        cand = T[(np.floor(T.TOI.astype(float)).astype(int) == toi) & (T["Period (days)"] > 0)]
        pairs = []
        for i, r in g.iterrows():
            for j, c in cand.iterrows():
                for fac, pen in ((1, 0.0), (2, 0.02), (0.5, 0.02), (3, 0.04), (1 / 3, 0.04)):
                    pairs.append((abs(np.log10(r.P * fac / c["Period (days)"])) + pen, i, j, fac))
        used_i, used_j = set(), set()
        for cost, i, j, fac in sorted(pairs):
            if i in used_i or j in used_j or cost > 0.08:
                continue
            used_i.add(i); used_j.add(j)
            c = T.loc[j]
            chk[i] = (c.TOI, c["Period (days)"], str(c.alert.date()) if pd.notna(c.alert) else None,
                      c["TFOPWG Disposition"], fac)
    # Prefer the planet labels ('01', '02', ...) written in the authors' Oct-2020 v1 targets file
    # (src/v1/dynamite_targets.py, v1.4 dated 2020-10-28) when its period equals the July-2020 period.
    lab = {}
    for line in open(os.path.join(RAW, "dynamite_repo/v1_dynamite_targets.py")):
        m = re.match(r"\s*'(TOI \d+)':", line)
        if not m:
            continue
        for P_, L_ in re.findall(r",\s*([\d.]+)\s*,\s*'(\d\d)'\]", line):
            lab.setdefault(m.group(1), []).append((float(P_), L_))
    for i, r in inp.iterrows():
        for P_, L_ in lab.get(r.system, []):
            if abs(P_ / r.P - 1) < 0.01:
                toi = float(f"{r.system.split()[1]}.{L_}")
                c = T[T.TOI.astype(float) == toi]
                if len(c):
                    c = c.iloc[0]
                    chk[i] = (toi, c["Period (days)"], str(c.alert.date()) if pd.notna(c.alert) else None,
                              c["TFOPWG Disposition"], "label from Oct-2020 code")
    chk = [chk.get(i, (None,) * 5) for i in inp.index]
    inp["match_method_or_period_factor"] = [c[4] for c in chk]
    inp["matched_TOI"] = [c[0] for c in chk]
    inp["matched_TOI_P_now"] = [c[1] for c in chk]
    inp["matched_TOI_alert_date"] = [c[2] for c in chk]
    inp["matched_TOI_TFOPWG_now"] = [c[3] for c in chk]
    # where the authors' label points to a TOI whose current period disagrees (>1%), name any other TOI of the
    # host whose current period agrees within 1% (e.g. TOI-282: 22.895 d was labelled .02; ExoFOP now has .04 at 22.891 d)
    alt = []
    for r in inp.itertuples():
        a = None
        pnow = r.matched_TOI_P_now
        if pnow is None or pd.isna(pnow) or pnow <= 0 or abs(r.P / pnow - 1) > 0.01:
            toi = int(r.system.split()[1])
            cand = T[(np.floor(T.TOI.astype(float)).astype(int) == toi) & (T["Period (days)"] > 0)]
            ok = cand[(cand["Period (days)"] / r.P - 1).abs() < 0.01]
            if len(ok):
                a = float(ok.TOI.iloc[0])
        alt.append(a)
    inp["alt_TOI_with_same_period_now"] = alt
    inp["source"] = "Dietrich & Apai 2020 (arXiv:2007.06745)"
    inp["input_provenance"] = ("DYNAMITE public code, src/dynamite_targets.py at commit 87c2804 (2020-07-11, 3 days "
                               "before arXiv v1); TOI match by nearest period in data/exofop_toi.csv")
    write(inp, "dietrichapai2020_inputs.csv", INPUT_COLS)
    # TOIs alerted before D20 in these systems that were NOT used as input (e.g. giants were excluded)
    used = set(inp.matched_TOI.dropna())
    extra = []
    for s in sorted(d20sys):
        toi = int(s.split()[1])
        cand = T[(np.floor(T.TOI.astype(float)).astype(int) == toi) & (T.alert < D20_DATE)]
        for c in cand.itertuples():
            if c.TOI not in used:
                extra.append((s, c.TOI, c._34 if hasattr(c, "_34") else None))
    print("TOIs alerted before 2020-07-14 in D20 systems but absent from the code inputs:", [(a, b) for a, b, _ in extra])

    ip = inp.groupby("system").P.apply(list).to_dict()
    out = pd.DataFrame(dict(
        source="Dietrich & Apai 2020 (arXiv:2007.06745)", pub_date=D20_DATE, system=d20.system,
        kic_or_tic=[toi_to_tic(s.split()[1]) for s in d20.system],
        pred_label=["PRM peak" if m.startswith("PRM") else "PCM peak" for m in d20.model],
        P_pred=d20.P_pred, P_lo=d20.P_pred - d20.P_minus, P_hi=d20.P_pred + d20.P_plus,
        kind=[classify(p, ip.get(s, [])) for p, s in zip(d20.P_pred, d20.system)]))
    out = pd.concat([out, d20.drop(columns=["system", "P_pred"])], axis=1)
    out["notes"] = ("peak of the DYNAMITE v1 period posterior; P_lo/P_hi = peak -/+ 1-sigma from the MC iterations "
                    "(Table notes); kind computed against dietrichapai2020_inputs.csv")
    write(out, "dietrichapai2020.csv", STD_COLS)

    # ---------------------------------------------------------------- Turtelboom et al. 2025
    T25 = os.path.join(RAW, "src_2409.03852")

    def summary(fname, version):
        b = open(os.path.join(T25, fname)).read()
        b = b[b.index("\\startdata") + 10:b.index("\\enddata")]
        rows, cur = [], None
        for f in tex_rows(b):
            if len(f) < 19:
                continue
            if f[0].strip():
                cur = dict(TIC=int(f[0]), TOI=f[1].strip(), name=strip_tex(f[2]),
                           PCM=[f[3], f[4], f[5]], PCM_R=[f[6], f[7], f[8]], PRM=[f[9], f[10], f[11]],
                           PRM_R=[f[12], f[13], f[14]])
            rows.append(dict(cur, new_TOI=f[15].strip(), new_P=f[16].strip(), new_R=f[17].strip(), new_Rerr=f[18].strip()))
        return rows

    preds, news = [], []
    for fname, ver in (("summary_DYNv1.tex", "v1"), ("summary_DYNv3.tex", "v3")):
        rows = summary(fname, ver)
        seen = set()
        for r in rows:
            if r["TIC"] not in seen:
                seen.add(r["TIC"])
                for model in ("PCM", "PRM"):
                    if not r[model][0]:
                        print(f"  T25 {ver}: no {model} prediction printed for TOI-{r['TOI']} (empty row)")
                        continue
                    P, plus, minus = (float(x) for x in r[model])
                    R, rp, rm = (float(x) if x else np.nan for x in r[model + "_R"])
                    preds.append(dict(system=f"TOI-{r['TOI']}" if r["TOI"] else f"TIC {r['TIC']}", name=r["name"],
                                      kic_or_tic=r["TIC"], dynamite_version=ver, model=model, P_pred=P,
                                      P_plus=plus, P_minus=minus, R_pred=R, R_plus=rp, R_minus=rm))
            if r["new_TOI"] and ver == "v1":
                news.append(dict(TIC=r["TIC"], host_TOI=r["TOI"], name=r["name"], new_TOI=r["new_TOI"],
                                 new_P=float(r["new_P"]), new_R=float(r["new_R"]), new_Rerr=float(r["new_Rerr"])))
    pr = pd.DataFrame(preds)
    # fill TOI for continuation rows (TOI blank only on continuation lines, already carried in cur)
    pr["source"] = "Turtelboom, Dietrich, Dressing & Harada 2025 (arXiv:2409.03852)"
    pr["pub_date"] = "2024-09-05"
    pr["pred_label"] = pr.dynamite_version + " " + pr.model + " peak"
    pr["P_lo"] = pr.P_pred - pr.P_minus
    pr["P_hi"] = pr.P_pred + pr.P_plus
    ip_t = {f"TOI-{k.split()[1]}": v for k, v in ip.items()}
    pr["kind"] = [classify(p, ip_t.get(s, [])) for p, s in zip(pr.P_pred, pr.system)]
    pr["notes"] = ("Tables summary_DYNv1/summary_DYNv3 (52-system 2020 sample); P_lo/P_hi = peak -/+ quoted 1-sigma; "
                   "v1 rows reproduce D20; v3 = DYNAMITE v3 rerun on the 2020 inputs; kind vs dietrichapai2020_inputs.csv. "
                   "Some '0.0' errors are as printed (peak at posterior edge)")
    print("T25 2020-sample predictions:", pr.groupby(["dynamite_version", "model"]).size().to_dict(),
          "systems", pr.system.nunique())
    write(pr, "turtelboom2025_v1v3_2020sample.csv", STD_COLS)

    nw = pd.DataFrame(news)
    T["alert"] = pd.to_datetime(T["Date TOI Alerted (UTC)"], errors="coerce")
    al = T.set_index(T.TOI.astype(float))
    nw["new_TOI_alert_date_exofop"] = [str(al.loc[float(t), "alert"].date()) if float(t) in al.index else None for t in nw.new_TOI]
    nw["in_D20_code_inputs"] = [float(t) in set(inp.matched_TOI.dropna().astype(float)) |
                                set(inp.alt_TOI_with_same_period_now.dropna().astype(float)) for t in nw.new_TOI]
    inP = inp.assign(sys_toi=inp.system.str.split().str[1].astype(int)).groupby("sys_toi").P.apply(list).to_dict()
    nw["period_within_1pct_of_a_D20_input"] = [
        any(abs(p / q - 1) < 0.01 for q in inP.get(int(h), [])) if p > 0 else False for p, h in zip(nw.new_P, nw.host_TOI)]
    nw["source"] = "Turtelboom et al. 2025 (arXiv:2409.03852) Table summary_DYNv1 'New TOIs Since 2020'"
    print("T25 new TOIs:", len(nw), "in", nw.TIC.nunique(), "systems; already in D20 inputs:", nw.in_D20_code_inputs.sum(),
          "; alerted before 2020-07-14:", (pd.to_datetime(nw.new_TOI_alert_date_exofop) < D20_DATE).sum(),
          "; same period as a D20 input:", nw.period_within_1pct_of_a_D20_input.sum())
    write(nw, "turtelboom2025_newplanets.csv")

    # 2024 sample (183 systems), v3 PRM and PCM
    rows = []
    for fname, model in (("dynv3predsPRM.tex", "PRM"), ("dynv3predsPCM.tex", "PCM")):
        b = open(os.path.join(T25, fname)).read()
        b = b[b.index("\\startdata") + 10:b.index("\\enddata")]
        for f in tex_rows(b):
            if len(f) < 9:
                continue
            P, plus, minus, _, _ = parse_asym(f[1])
            R, rp, rm, _, _ = parse_asym(f[2])
            rows.append(dict(system=strip_tex(f[0]), model=model, P_pred=P, P_plus=plus, P_minus=minus,
                             R_pred=R, R_plus=rp, R_minus=rm, mass=strip_tex(f[3]), incl=strip_tex(f[4]),
                             ecc=strip_tex(f[5]), depth_ppm=strip_tex(f[6]), transit_prob=strip_tex(f[7]),
                             K_ms=strip_tex(f[8])))
    v3 = pd.DataFrame(rows)
    bad = v3.P_pred.isna().sum()
    from w7_common import system_to_id
    ids = v3.system.map(system_to_id)
    v3["kic_or_tic"] = pd.Series([i[0] if i[1] == "TIC" else None for i in ids], dtype="object")
    # named hosts (HD, LTT, ...) -> TIC via ExoFOP 'Planet Name' column
    pn = T.dropna(subset=["Planet Name"]).copy()
    pn["host"] = pn["Planet Name"].astype(str).str.replace(r"\s+[a-z]$", "", regex=True).str.strip()
    host2tic = pn.groupby("host")["TIC ID"].first().to_dict()
    miss = v3.kic_or_tic.isna()
    v3.loc[miss, "kic_or_tic"] = v3.loc[miss, "system"].map(lambda s: host2tic.get(s))
    v3["source"] = "Turtelboom, Dietrich, Dressing & Harada 2025 (arXiv:2409.03852)"
    v3["pub_date"] = "2024-09-05"
    v3["pred_label"] = "v3 " + v3.model + " peak"
    v3["P_lo"] = v3.P_pred - v3.P_minus
    v3["P_hi"] = v3.P_pred + v3.P_plus
    v3["kind"] = None
    v3["notes"] = ("Tables dynv3predsPRM/PCM (2024 sample, 183 systems); errors printed as ^{a}_{b} without signs, "
                   "taken as +a/-b; inputs (2024 TOI lists) not tabulated in the paper -> kind not computed")
    print("T25 2024-sample rows:", v3.groupby("model").size().to_dict(), "unparsed P:", bad,
          "; TIC found:", v3.kic_or_tic.notna().sum())
    write(v3, "turtelboom2025_v3_2024sample.csv", STD_COLS)


if __name__ == "__main__":
    main()
