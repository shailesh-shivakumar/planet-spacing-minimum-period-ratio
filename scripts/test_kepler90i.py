"""Pipeline validation: would a targeted search in the predicted window have found Kepler-90 i?"""
import time, numpy as np, pandas as pd
from lcfetch import get_lc
from lcsearch import prep, tls_window

d = pd.read_csv("../data/lissauer2024.csv"); d = d[d.KIC == 11442793]
known_all = [(r.Period, r.T0 + 67.0, r.TDur / 24) for r in d.itertuples()]
known = [k for k in known_all if abs(k[0] - 14.449) > 0.1]
t, f, e, info = get_lc("Kepler", 11442793); print(info)
for window in [0.75, 1.0]:
    tt, ff, ee = prep(t, f, e, known, window=window)
    for lo, hi, lab in [(11.0, 19.0, "predicted window"), (40, 55, "control window")]:
        T = time.time(); r = tls_window(tt, ff, ee, lo, hi, 1.12, 1.2)
        print(f"wotan w={window} {lab} [{lo},{hi}]: P={r['P']:.4f} SDE={r['sde']:.1f} SNR={r['snr']:.1f} depth={r['depth']*1e6:.0f}ppm ntr={r['ntr']} ({time.time()-T:.0f}s)")
    r = tls_window(tt, 2 - ff, ee, 11.0, 19.0, 1.12, 1.2)
    print(f"  inverted, predicted window: P={r['P']:.4f} SDE={r['sde']:.1f} SNR={r['snr']:.1f}")
