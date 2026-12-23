"""Shared helpers for the W7 prediction-table builders (data/predictions/).

All raw inputs live in data/predictions/raw/ (downloaded by fetch_arxiv.sh and by
hand-documented curl calls listed in notes/W7_prediction_tables.md).
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
DATA = os.path.dirname(HERE)

STD_COLS = ["source", "pub_date", "system", "kic_or_tic", "pred_label", "P_pred",
            "P_lo", "P_hi", "kind", "notes"]
INPUT_COLS = ["source", "system", "planet_label", "P", "input_provenance"]

# ---------------------------------------------------------------- ID lookups
_cum = pd.read_csv(os.path.join(DATA, "cumulative.csv"), low_memory=False)
_cum["koi_int"] = _cum["kepoi_name"].str.extract(r"K0*(\d+)\.")[0].astype(float)
KOI2KIC = _cum.dropna(subset=["koi_int"]).groupby("koi_int")["kepid"].first().to_dict()
_kn = _cum.dropna(subset=["kepler_name"]).copy()
_kn["host"] = _kn["kepler_name"].str.replace(r"\s+[a-z]$", "", regex=True)
KEPNAME2KIC = _kn.groupby("host")["kepid"].first().to_dict()

_toi = pd.read_csv(os.path.join(DATA, "exofop_toi.csv"), low_memory=False)
_toi["toi_int"] = np.floor(_toi["TOI"].astype(float)).astype(int)
TOI2TIC = _toi.groupby("toi_int")["TIC ID"].first().to_dict()
TOI_TABLE = _toi


def koi_to_kic(koi):
    try:
        return int(KOI2KIC[float(int(koi))])
    except (KeyError, ValueError, TypeError):
        return None


def toi_to_tic(toi):
    try:
        return int(TOI2TIC[int(float(toi))])
    except (KeyError, ValueError, TypeError):
        return None


def system_to_id(system):
    """Return (id, id_type) for a system name as written in a paper."""
    s = str(system).strip()
    m = re.match(r"^(?:KOI|K)[-\s]?0*(\d+)", s, re.I)
    if m:
        k = koi_to_kic(m.group(1))
        return (k, "KIC") if k else (None, "")
    m = re.match(r"^KIC[-\s]?(\d+)", s, re.I)
    if m:
        return int(m.group(1)), "KIC"
    m = re.match(r"^TOI[-\s]?(\d+)", s, re.I)
    if m:
        t = toi_to_tic(m.group(1))
        return (t, "TIC") if t else (None, "")
    m = re.match(r"^TIC[-\s]?(\d+)", s, re.I)
    if m:
        return int(m.group(1)), "TIC"
    m = re.match(r"^Kepler[-\s](\d+)", s, re.I)
    if m:
        k = KEPNAME2KIC.get(f"Kepler-{m.group(1)}")
        return (int(k), "KIC") if k else (None, "")
    return None, ""


# ---------------------------------------------------------------- LaTeX helpers
def strip_tex(s):
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ").replace("~", " ")
    s = re.sub(r"\\(textbf|bf|mathrm|object|text|emph|textit)\{([^{}]*)\}", r"\2", s)
    s = re.sub(r"\\multicolumn\{\d+\}\{[^{}]*\}\{(.*)\}", r"\1", s)
    s = re.sub(r"\\multirow\{\d+\}\{[^{}]*\}\{(.*)\}", r"\1", s)
    s = s.replace("\\quad", " ").replace("$", "")
    s = re.sub(r"\^\{?\\text\{[a-z]\}\}?", "", s)
    return " ".join(s.split()).strip()


NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def parse_pm(s):
    """'11\\pm2' -> (11, 2). Returns (val, err) or (val, None)."""
    t = s.replace("$", "").replace(" ", "")
    m = re.match(rf"^({NUM})\\pm({NUM})", t)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.match(rf"^({NUM})", t)
    return (float(m.group(1)), None) if m else (None, None)


def parse_asym(s):
    """Parse value with asymmetric errors in the common LaTeX forms.

    Handles 'v^{+a}_{-b}', 'v_{-b}^{+a}', 'v\\substack{+a\\\\-b}', 'v^{a}_{b}' (no signs),
    'v\\pm e', 'v [lo, hi]'. Returns (v, plus, minus, lo, hi) where lo/hi are only
    set for the bracket form.
    """
    t = s.replace("$", "").replace(" ", "").replace("\\:", "").replace("\\,", "")
    m = re.match(rf"^({NUM})\\substack\{{\+?({NUM})\\\\-?({NUM})\}}", t)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3)), None, None
    m = re.match(rf"^({NUM})\^\{{\+?({NUM})\}}_\{{-?({NUM})\}}", t)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3)), None, None
    m = re.match(rf"^({NUM})_\{{-?({NUM})\}}\^\{{\+?({NUM})\}}", t)
    if m:
        return float(m.group(1)), float(m.group(3)), float(m.group(2)), None, None
    m = re.match(rf"^({NUM})\[({NUM}),({NUM})\]", t)
    if m:
        return float(m.group(1)), None, None, float(m.group(2)), float(m.group(3))
    m = re.match(rf"^({NUM})\\pm({NUM})", t)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(2)), None, None
    m = re.match(rf"^({NUM})$", t)
    if m:
        return float(m.group(1)), None, None, None, None
    return None, None, None, None, None


def tex_rows(block):
    """Split a tabular body into rows of stripped-but-raw cells (one row per line)."""
    rows = []
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("%") or "&" not in line:
            continue
        line = re.sub(r"\\\\\s*(\[[^\]]*\])?\s*$", "", line)
        rows.append([c.strip() for c in line.split("&")])
    return rows


def write(df, name, cols=None):
    path = os.path.join(HERE, name)
    if cols is not None:
        for c in cols:
            if c not in df.columns:
                df[c] = None
        extra = [c for c in df.columns if c not in cols]
        df = df[cols + extra]
    if "kic_or_tic" in df.columns:
        df["kic_or_tic"] = df["kic_or_tic"].astype("Int64")
    df.to_csv(path, index=False)
    print(f"wrote {name}: {len(df)} rows")
    return df


def classify(P, inputs_P):
    """interpolated / extrapolated_outer / extrapolated_inner relative to input periods."""
    if P is None or not len(inputs_P) or pd.isna(P):
        return None
    lo, hi = min(inputs_P), max(inputs_P)
    if P > hi:
        return "extrapolated_outer"
    if P < lo:
        return "extrapolated_inner"
    return "interpolated"
