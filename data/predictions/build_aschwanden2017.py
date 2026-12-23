"""Aschwanden & Scholkmann 2017 (Galaxies 5, 56; arXiv:1705.07138).

The prediction catalogue exists only as Fig. 3 (three IDL-made EPS pages f3a/f3b/f3c in the
arXiv source). The EPS files contain the numbers as PostScript text with colour state:
black (0 0 0 setrgbcolor) = observed planet, orange-red (1.000 0.251 0.000) = predicted planet.
Values are the paper's "distance" D = P^(2/3) with P in days (their Eq. 1), so P = D^1.5 days.
Column header in the figure reads "Planet distances [AU]" but the numbers are D in these units
(e.g. GJ 876 d: P = 1.938 d -> D = 1.554, printed 1.56).
"""
import os
import re

import pandas as pd

from w7_common import INPUT_COLS, RAW, STD_COLS, classify, system_to_id, write

RED = (1.0, 0.251, 0.0)


def parse_eps(path):
    txt = open(path, errors="replace").read()
    color = (0.0, 0.0, 0.0)
    items = []
    # tokens: colour changes, translate positions, and shown strings, in document order
    tok = re.compile(r"([\d.]+) ([\d.]+) ([\d.]+) setrgbcolor|(\d+) (\d+) translate|\(((?:[^()\\]|\\.)*)\) show")
    x = y = None
    for m in tok.finditer(txt):
        if m.group(1) is not None:
            color = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        elif m.group(4) is not None:
            x, y = int(m.group(4)), int(m.group(5))
        else:
            items.append(dict(text=m.group(6).strip(), x=x, y=y, color=color))
    return pd.DataFrame(items)


def main():
    rows, inputs = [], []
    nsys = 0
    for fig in ["f3a.eps", "f3b.eps", "f3c.eps"]:
        d = parse_eps(os.path.join(RAW, "src_1705.07138", fig))
        d = d[d.text != ""]
        for y, g in d.groupby("y", sort=False):
            g = g.sort_values("x")
            first = g.iloc[0]
            if first.text in ("Star", "Planet distances [AU]") or "distances" in first.text:
                continue
            if re.match(r"^[\d.]+$", first.text):
                print("row without name?", fig, y, g.text.tolist())
                continue
            name = first.text
            nums = g.iloc[1:]
            if not len(nums):
                continue
            nsys += 1
            obsP = []
            for k, r in enumerate(nums.itertuples(), start=1):
                D = float(r.text)
                P = D ** 1.5
                rec = dict(system=name, slot=k, D=D, P=P, red=all(abs(a - b) < 1e-3 for a, b in zip(r.color, RED)),
                           color=" ".join(f"{c:.3f}" for c in r.color), fig=fig)
                if rec["red"]:
                    rows.append(rec)
                else:
                    obsP.append(P)
                    inputs.append(rec)
            for rec in rows:
                if rec["system"] == name and rec.get("kind") is None:
                    rec["kind"] = classify(rec["P"], obsP)
    pred = pd.DataFrame(rows)
    inp = pd.DataFrame(inputs)
    print(f"systems parsed: {nsys}; predicted (red) values: {len(pred)} in {pred.system.nunique()} systems; "
          f"observed (black) values: {len(inp)}")
    print("colours seen:", pd.concat([pred.color, inp.color]).value_counts().to_dict())
    ids = pred.system.str.replace("-", " ", regex=False).map(system_to_id)
    out = pd.DataFrame(dict(
        source="Aschwanden & Scholkmann 2017 (arXiv:1705.07138)", pub_date="2017-05-19",
        system=pred.system, kic_or_tic=[i[0] for i in ids],
        pred_label="slot" + pred.slot.astype(str), P_pred=pred.P.round(4), P_lo=None, P_hi=None,
        kind=pred.kind, D_printed=pred.D, figure=pred.fig,
        notes=("from Fig. 3 EPS text (red = predicted); P = D^1.5 d with D as printed (2 decimals); "
               "no per-planet uncertainty given (paper quotes mean distance accuracy only); "
               "pred_label = position in the gap-free sequence as printed")))
    # system_to_id expects 'Kepler-NN' style; retry with original names
    miss = out.kic_or_tic.isna()
    out["kic_or_tic"] = out["kic_or_tic"].astype(object)
    out.loc[miss, "kic_or_tic"] = [system_to_id(s)[0] for s in out.loc[miss, "system"]]
    write(out, "aschwanden2017.csv", STD_COLS)
    inp_out = pd.DataFrame(dict(
        source="Aschwanden & Scholkmann 2017 (arXiv:1705.07138)", system=inp.system,
        planet_label="slot" + inp.slot.astype(str), P=inp.P.round(4), D_printed=inp.D,
        input_provenance=("Fig. 3 EPS text, black values = detected planets (exoplanets.org EOD 2017-05-10) at the positions printed "
                          "by the harmonic model; P = D^1.5. Printed D can differ from the observed planet (e.g. GJ 876 c 9.76 vs 9.67 observed); "
                          "see matched_* columns for the catalogued planet")))
    # match each printed (model) position to a catalogued planet in data/pscomppars.csv or (KOI systems) data/cumulative.csv non-FP KOIs
    ps = pd.read_csv(os.path.join(os.path.dirname(RAW), "..", "pscomppars.csv"), low_memory=False)
    alias = {"upsilon-And": "ups And", "mu-Ara": "mu Ara", "KIC-11442793": "Kepler-90"}
    from w7_common import _cum, KOI2KIC as KOI2KIC_
    koi2host = {}
    for r in _cum.dropna(subset=["kepler_name"]).itertuples():
        koi2host[int(r.koi_int)] = r.kepler_name.rsplit(" ", 1)[0]
    def host(s):
        if s in alias:
            return [alias[s]]
        m = re.match(r"KOI-(\d+)", s)
        c = [s, s.replace("-", " ")]
        if m and int(m.group(1)) in koi2host:
            c.insert(0, koi2host[int(m.group(1))])
        return c
    import numpy as np
    mname, mP, mdex = [], [], []
    cumk = _cum[_cum.koi_disposition != "FALSE POSITIVE"][["kepoi_name", "koi_int", "koi_period", "kepid"]]
    for r in inp_out.itertuples():
        cand = ps[ps.hostname.isin(host(r.system))][["pl_name", "pl_orbper"]]
        m = re.match(r"KOI-(\d+)", r.system)
        kic = 11442793 if r.system == "KIC-11442793" else (KOI2KIC_.get(float(m.group(1))) if m else None)
        if kic is not None:
            ck = cumk[cumk.kepid == kic].rename(columns={"kepoi_name": "pl_name", "koi_period": "pl_orbper"})
            cand = pd.concat([cand, ck[["pl_name", "pl_orbper"]]])
        if not len(cand):
            mname.append(None); mP.append(None); mdex.append(None); continue
        dl = np.abs(np.log10(cand.pl_orbper.values / r.P))
        j = int(np.nanargmin(dl))
        ok = dl[j] < 0.1
        mname.append(cand.pl_name.values[j] if ok else None)
        mP.append(cand.pl_orbper.values[j] if ok else None)
        mdex.append(round(float(dl[j]), 4))
    inp_out["matched_planet"] = mname
    inp_out["matched_P"] = mP
    inp_out["abs_dlog10P_to_match"] = mdex
    print("inputs matched to a catalogued planet (pscomppars or non-FP KOI) within 0.1 dex:", inp_out.matched_planet.notna().sum(), "/", len(inp_out))
    write(inp_out, "aschwanden2017_inputs.csv", INPUT_COLS)


if __name__ == "__main__":
    main()
