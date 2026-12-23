import sys, pandas as pd, time
from common import RES
from lcfetch import get_lc
tg = pd.read_csv(RES / "w10_targets.csv")
for mission in sys.argv[1:]:
    ids = tg[tg.mission == mission].sort_values("SNR_pea").id.unique()
    for i, ident in enumerate(ids):
        T = time.time(); r = get_lc(mission, ident)
        print(mission, i, ident, None if r is None else r[3].get("npts"), "%.0fs" % (time.time() - T), flush=True)
