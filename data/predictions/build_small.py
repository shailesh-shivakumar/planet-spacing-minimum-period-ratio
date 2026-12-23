"""Small sources, parsed from the arXiv LaTeX or transcribed from the text (values quoted in each row):
  fangmargot2012     Fang & Margot 2012 (arXiv:1112.0337) Table 1: 8 two-planet KOI systems with beta/beta_crit>1.5,
                     predicted to host extra planet(s) in the gap (stable region only in Figs. 1-2)
  kipping2018        Kipping 2018 RNAAS (arXiv:1807.10835): TRAPPIST-1 i
  dietrichapai2021_taucet   Dietrich & Apai 2021 (arXiv:2010.14675) Table 2 (tau Ceti PxP-1..4)
  dietrich2022_hd219134     Dietrich, Apai & Malhotra 2022 (arXiv:2112.05337) Table 3 (HD 219134, hypotheses H[a]-H[d])
  basant2022_epseri         Basant, Dietrich & Apai 2022 (arXiv:2205.06250) Sec. 4.1 text (eps Eri, H[a]-H[d])
"""
import os
import re

import pandas as pd

from w7_common import INPUT_COLS, RAW, STD_COLS, classify, parse_asym, strip_tex, system_to_id, tex_rows, write


def fang_margot():
    tex = open(os.path.join(RAW, "src_1112.0337/packing.tex")).read()
    i = tex.index("label{betas}")
    b = tex[tex.index("\\hline", tex.index("KOI\t&", i)):tex.index("\\enddata", i)]
    rows, inputs = [], []
    for f in tex_rows(b):
        if len(f) < 12 or not re.match(r"^\d", f[0].strip()):
            continue
        koi = re.sub(r"\D", "", f[0])
        sysn = f"KOI {koi}" + (" (Kepler-10)" if koi == "72" else "")
        P1, P2 = float(f[5]), float(f[9])
        kic = system_to_id(f"KOI-{koi}")[0]
        rows.append(dict(source="Fang & Margot 2012 (arXiv:1112.0337)", pub_date="2011-12-01", system=sysn,
                         kic_or_tic=kic, pred_label="gap planet(s)", P_pred=None, P_lo=P1, P_hi=P2,
                         kind="interpolated", Mstar=float(f[1]), a1_AU=float(f[4]), a2_AU=float(f[8]),
                         beta_over_betacrit=float(f[10]), Delta=float(f[11]),
                         notes=("no point prediction: paper shows extra low-mass planet(s) can be stable in the gap; "
                                "P_lo/P_hi = periods of the bounding planets (Table 1); the stable sub-region is only "
                                "shown graphically (Figs. 1-2, a-e maps)")))
        for lab, P, R, M, a in (("inner (1)", P1, f[3], f[2], f[4]), ("outer (2)", P2, f[7], f[6], f[8])):
            inputs.append(dict(source="Fang & Margot 2012 (arXiv:1112.0337)", system=sysn, planet_label=lab, P=P,
                               R_Rearth=float(R), M_Mearth=float(M), a_AU=float(a),
                               input_provenance="Table 1 (parameters from Borucki et al. 2011)"))
    write(pd.DataFrame(rows), "fangmargot2012.csv", STD_COLS)
    write(pd.DataFrame(inputs), "fangmargot2012_inputs.csv", INPUT_COLS)


def kipping():
    base = dict(source="Kipping 2018 RNAAS (arXiv:1807.10835)", pub_date="2018-07-27", system="TRAPPIST-1",
                kic_or_tic=None, kind="extrapolated_outer")
    rows = [dict(base, pred_label="i (TB law)", P_pred=27.53, P_lo=27.53 - 0.83, P_hi=27.53 + 0.83,
                 notes="generalised Titius-Bode extrapolation of b-h: 27.53 +/- 0.83 d"),
            dict(base, pred_label="i option ii (p,q)=(1,2)", P_pred=25.345, P_lo=None, P_hi=None,
                 notes="Laplace-resonance option compatible with TB; 4:3 with h"),
            dict(base, pred_label="i option iii (p,q)=(2,3), preferred", P_pred=28.699, P_lo=None, P_hi=None,
                 notes="Laplace-resonance option compatible with TB; 3:2 with h; called the more generously spaced choice")]
    other = [(1, 3, 22.693), (1, 1, 39.037), (3, 2, 84.810)]
    for p, q, P in other:
        rows.append(dict(base, pred_label=f"i option (p,q)=({p},{q}) [rejected]", P_pred=P, P_lo=None, P_hi=None,
                         notes="Laplace-resonance option listed but judged incompatible with the TB prediction"))
    write(pd.DataFrame(rows), "kipping2018.csv", STD_COLS)
    # inputs: paper names planets b-h; only h's period is quoted (18.767 d, Luger et al. 2017)
    ps = pd.read_csv(os.path.join(RAW, "..", "..", "pscomppars.csv"), low_memory=False)
    t1 = ps[ps.hostname == "TRAPPIST-1"].sort_values("pl_orbper")
    inp = pd.DataFrame(dict(source="Kipping 2018 RNAAS (arXiv:1807.10835)", system="TRAPPIST-1",
                            planet_label=t1.pl_name.str[-1], P=t1.pl_orbper,
                            input_provenance=("paper uses TRAPPIST-1 b-h but tabulates only P_h=18.767 d; P values here "
                                              "are from data/pscomppars.csv (NASA Exoplanet Archive, fetched 20 Dec 2026), "
                                              "not from the paper")))
    write(inp, "kipping2018_inputs.csv", INPUT_COLS)


def tau_ceti():
    tex = open(os.path.join(RAW, "src_2010.14675/main.tex")).read()
    i = tex.index("label{tab:planets}")
    b = tex[i:tex.index("\\end{tabular}", i)]
    rows, inputs, cur = [], [], None
    for f in tex_rows(b):
        name = strip_tex(f[0]).replace("\\tauc{}", "tau Ceti")
        if "Name" in name:
            continue
        per = strip_tex(f[1])
        ref = strip_tex(f[-1])
        if name.startswith("PxP"):
            cur = name
        if cur and (name.startswith("PxP") or not name) and per:
            v, plus, minus, lo, hi = parse_asym(per)
            model = "PRM (Period Ratio)" if "Period Ratio" in ref else "PCM (Clustered Periods)"
            rows.append(dict(source="Dietrich & Apai 2021 (arXiv:2010.14675)", pub_date="2020-10-27",
                             system="tau Ceti", kic_or_tic=None, pred_label=f"{cur} {model.split()[0]}",
                             P_pred=v, P_lo=lo, P_hi=hi, model=model,
                             note_in_paper=strip_tex(f[4]) if len(f) > 4 else None))
        elif name.startswith("tau Ceti"):
            cur = None
            v, plus, minus, lo, hi = parse_asym(per)
            inputs.append(dict(source="Dietrich & Apai 2021 (arXiv:2010.14675)", system="tau Ceti",
                               planet_label=name.replace("tau Ceti ", ""), P=v, status_in_paper=strip_tex(f[4]),
                               reference=ref))
    inp = pd.DataFrame(inputs)
    # DYNAMITE input = the four Feng et al. 2017 planets g, h, e, f (b, c, d of Tuomi+2013 were NOT inputs; Sec. 4.1)
    inp["used_as_dynamite_input"] = inp.status_in_paper.eq("Planet")
    inp["input_provenance"] = "Table 2; used_as_dynamite_input per text ('b, c, d ... were not part of the DYNAMITE input')"
    pr = pd.DataFrame(rows)
    used = inp[inp.used_as_dynamite_input].P.tolist()
    pr["kind"] = [classify(p, used) for p in pr.P_pred]
    pr["notes"] = "P_pred = relative-likelihood maximum; P_lo/P_hi = 16-84% interval as printed in Table 2"
    write(pr, "dietrichapai2021_taucet.csv", STD_COLS)
    write(inp, "dietrichapai2021_taucet_inputs.csv", INPUT_COLS)


def hd219134():
    tex = open(os.path.join(RAW, "src_2112.05337/main.tex")).read()
    i = tex.index("Planet and Planet Candidate Periods, Radii, and Masses")
    b = tex[i:tex.index("Inclination and Eccentricity", i)]
    b = re.sub(r"\\end\{tabular\}.*?\\begin\{tabular\}\{[^}]*\}", "", b, flags=re.S)
    hyp_members = {"H[a]": "b,c,f,d,g", "H[b]": "b,c,f,d", "H[c]": "b,c,d,g", "H[d]": "b,c,d"}
    rows, inputs = [], []
    cur, lastP = None, None
    for f in tex_rows(b):
        name = strip_tex(f[0]).replace("\\hd{}", "HD 219134")
        if name.startswith("Name"):
            continue
        if name.startswith("HD 219134"):
            v, plus, minus, _, _ = parse_asym(f[1])
            inputs.append(dict(source="Dietrich, Apai & Malhotra 2022 (arXiv:2112.05337)", system="HD 219134",
                               planet_label=name.split()[-1], P=v, status_in_paper=strip_tex(f[4]),
                               input_provenance="Table 3; hypotheses H[a]-H[d] (Sec. 3.2) define which are inputs"))
            cur = None
            continue
        m = re.match(r"(H\[[a-d]\]) PxP--(\d)", name)
        if m:
            cur = f"{m.group(1)} PxP-{m.group(2)}"
        if cur is None:
            continue
        per = strip_tex(f[1])
        if per:
            v, _, _, lo, hi = parse_asym(per.replace(" ", ""))
            lastP = (v, lo, hi)
        v, lo, hi = lastP
        rows.append(dict(source="Dietrich, Apai & Malhotra 2022 (arXiv:2112.05337)", pub_date="2021-12-10",
                         system="HD 219134", kic_or_tic=283722336, pred_label=cur, P_pred=v, P_lo=lo, P_hi=hi,
                         model_config=strip_tex(f[-1]), hypothesis=cur[:4],
                         input_planets_for_hypothesis=hyp_members[cur[:4]]))
    pr = pd.DataFrame(rows)
    inp = pd.DataFrame(inputs)
    Pmap = dict(zip(inp.planet_label, inp.P))
    pr["kind"] = [classify(p, [Pmap[x] for x in h.split(",")]) for p, h in zip(pr.P_pred, pr.input_planets_for_hypothesis)]
    pr["notes"] = ("one row per model configuration (period model x M-R relation x stability criterion); "
                   "P_lo/P_hi = 16-84% interval as printed; TIC = TOI-1469 host")
    write(pr, "dietrich2022_hd219134.csv", STD_COLS)
    write(inp, "dietrich2022_hd219134_inputs.csv", INPUT_COLS)


def eps_eri():
    base = dict(source="Basant, Dietrich & Apai 2022 (arXiv:2205.06250)", pub_date="2022-05-12", system="eps Eridani",
                kic_or_tic=None)
    # Values quoted in Sec. 4.1 (main.tex lines ~507-525)
    rows = [
        dict(base, pred_label="H[a] PxP-1", P_pred=10.9, P_lo=7.7, P_hi=12.0, hypothesis="H[a]", inputs="b,d,e",
             notes="'10.9 [7.7, 12]' d, interior to b"),
        dict(base, pred_label="H[a] PxP-2", P_pred=40.7, P_lo=34.2, P_hi=52.4, hypothesis="H[a]", inputs="b,d,e",
             notes="'40.7 [34.2, 52.4]' d, between b and d"),
        dict(base, pred_label="H[a] PxP-3", P_pred=271.0, P_lo=269.0, P_hi=520.0, hypothesis="H[a]", inputs="b,d,e",
             notes="'271 [269, 520]' d, exterior to e"),
        dict(base, pred_label="H[b] PxP-1", P_pred=10.9, P_lo=None, P_hi=None, hypothesis="H[b]", inputs="b,c,d,e",
             notes="recovered H[a]-PxP-1; interval not restated"),
        dict(base, pred_label="H[b] PxP-2", P_pred=271.0, P_lo=None, P_hi=None, hypothesis="H[b]", inputs="b,c,d,e",
             notes="recovered H[a]-PxP-3; interval not restated"),
        dict(base, pred_label="H[c] PxP-1", P_pred=10.9, P_lo=None, P_hi=None, hypothesis="H[c]", inputs="b,c,d,e,f",
             notes="recovered H[b]-PxP-1"),
        dict(base, pred_label="H[c] PxP-2", P_pred=611.0, P_lo=549.0, P_hi=733.0, hypothesis="H[c]", inputs="b,c,d,e,f",
             notes="'611 [549, 733]' d, exterior to f, HZ outer edge"),
        dict(base, pred_label="H[d] PxP-1", P_pred=611.0, P_lo=549.0, P_hi=733.0, hypothesis="H[d]", inputs="g,b,c,d,e,f",
             notes="recovered H[c]-PxP-2 at 611 d (interval taken from H[c]); headline prediction, R 1.1-2.0 Re"),
    ]
    tex = open(os.path.join(RAW, "src_2205.06250/main.tex")).read()
    i = tex.index("Planet and Planet Candidate Parameters")
    b = tex[i:tex.index("\\end{tabular}", i)]
    inputs = []
    for f in tex_rows(b):
        lab = strip_tex(f[0])
        if len(lab) != 1:
            continue
        v, plus, minus, _, _ = parse_asym(f[1])
        inputs.append(dict(source="Basant, Dietrich & Apai 2022 (arXiv:2205.06250)", system="eps Eridani",
                           planet_label=lab, P=v, status_in_paper=strip_tex(f[5]),
                           input_provenance="Table 2 (Feng et al. 2017 values); hypotheses H[a]-H[d] define inputs"))
    inp = pd.DataFrame(inputs)
    Pmap = dict(zip(inp.planet_label, inp.P))
    pr = pd.DataFrame(rows)
    pr["kind"] = [classify(p, [Pmap[x] for x in h.split(",")]) for p, h in zip(pr.P_pred, pr.inputs)]
    write(pr, "basant2022_epseri.csv", STD_COLS)
    write(inp, "basant2022_epseri_inputs.csv", INPUT_COLS)


if __name__ == "__main__":
    fang_margot()
    kipping()
    tau_ceti()
    hd219134()
    eps_eri()
