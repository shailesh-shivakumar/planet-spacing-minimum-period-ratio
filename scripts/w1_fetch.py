"""W1: fetch NASA Exoplanet Archive tables via TAP (sync, CSV)."""
import io, sys, time, requests, pandas as pd, pathlib

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data"

QUERIES = {
    "pscomppars": """select pl_name,hostname,sy_pnum,sy_snum,discoverymethod,disc_year,disc_facility,
        pl_orbper,pl_orbpererr1,pl_orbsmax,pl_rade,pl_radeerr1,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_orbincl,
        pl_tranmid,pl_trandur,pl_ratror,pl_imppar,tran_flag,ttv_flag,rv_flag,
        st_mass,st_rad,st_teff,st_met,st_logg,sy_kepmag,sy_tmag,ra,dec,sy_dist
        from pscomppars""",
    "koi_dr25": """select kepid,kepoi_name,kepler_name,koi_disposition,koi_pdisposition,koi_score,koi_count,
        koi_period,koi_period_err1,koi_time0bk,koi_duration,koi_depth,koi_prad,koi_impact,koi_model_snr,
        koi_srad,koi_smass,koi_steff,koi_slogg,koi_kepmag
        from q1_q17_dr25_koi""",
    "cumulative": """select kepid,kepoi_name,kepler_name,koi_disposition,koi_pdisposition,koi_score,koi_count,
        koi_period,koi_period_err1,koi_time0bk,koi_duration,koi_depth,koi_prad,koi_impact,koi_model_snr,
        koi_srad,koi_smass,koi_steff,koi_slogg,koi_kepmag
        from cumulative""",
    "toi": """select toi,tid,tfopwg_disp,pl_orbper,pl_orbpererr1,pl_tranmid,pl_trandurh,pl_trandep,pl_rade,
        st_tmag,st_teff,st_rad,st_logg,ra,dec,toi_created,rowupdate
        from toi""",
}

def fetch(name, q):
    for attempt in range(5):
        try:
            r = requests.get(TAP, params={"query": " ".join(q.split()), "format": "csv"}, timeout=300)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.to_csv(OUT / f"{name}.csv", index=False)
            print(name, df.shape, flush=True)
            return
        except Exception as e:
            print(name, "attempt", attempt, "failed:", str(e)[:300], flush=True)
            time.sleep(10)

if __name__ == "__main__":
    names = sys.argv[1:] or list(QUERIES)
    for n in names:
        fetch(n, QUERIES[n])
