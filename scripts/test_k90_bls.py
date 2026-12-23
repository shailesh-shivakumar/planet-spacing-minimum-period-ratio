import time, numpy as np, pandas as pd
from lcfetch import get_lc
from lcsearch import prep, bls_window
d = pd.read_csv("../data/lissauer2024.csv"); d = d[d.KIC == 11442793]
known = [(r.Period, r.T0 + 67.0, r.TDur / 24) for r in d.itertuples() if abs(r.Period - 14.449) > 0.1]
t, f, e, info = get_lc("Kepler", 11442793)
tt, ff, ee = prep(t, f, e, known)
for lo, hi, lab in [(11.0, 19.0, "pred"), (40, 55, "control")]:
    T = time.time(); r = bls_window(tt, ff, ee, lo, hi, 1.12, 1.2)
    print(lab, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "peaks"}, "%.1fs" % (time.time() - T))
r = bls_window(tt, 2 - ff, ee, 11.0, 19.0, 1.12, 1.2); print("inv", round(r["sde"], 2), round(r["P"], 4))
