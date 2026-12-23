#!/bin/zsh
# Rebuild every W7 prediction table from the raw downloads in raw/ (see notes/W7_prediction_tables.md).
set -e
cd "$(dirname $0)"
PY=../../.venv/bin/python
$PY build_bl13_hb14.py
$PY build_bl15.py
$PY build_aschwanden2017.py
$PY build_mousavisadr2021.py
$PY build_dynamite.py
$PY build_small.py
$PY build_reconstruct.py
$PY - <<'EOF'
import glob, pandas as pd
rows = []
for f in sorted(glob.glob("*.csv")):
    if f == "INDEX.csv":
        continue
    d = pd.read_csv(f, low_memory=False)
    nsys = d["system"].nunique() if "system" in d.columns else None
    rows.append(dict(file=f, rows=len(d), systems=nsys,
                     P_pred_missing=int(d["P_pred"].isna().sum()) if "P_pred" in d.columns else None,
                     kind_counts=d["kind"].value_counts().to_dict() if "kind" in d.columns else None))
pd.DataFrame(rows).to_csv("INDEX.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
EOF
