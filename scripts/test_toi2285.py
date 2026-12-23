import numpy as np, pandas as pd
from lcfetch import get_lc
from lcsearch import prep, bls_window, bin_lc
import w10_targets
eph = w10_targets.known_ephemerides()
for tic, lo, hi in [(329148988, 13.54, 19.48)]:
    t, f, e, _ = get_lc("TESS", tic); t, f, e = bin_lc(t, f, e, 20 / 1440)
    tt, ff, ee = prep(t, f, e, eph[tic])
    r = bls_window(tt, ff, ee, lo, hi, 0.45, 0.46); print(tic, {k: v for k, v in r.items() if k != "peaks"})
