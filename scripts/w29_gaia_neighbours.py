"""W29: Gaia DR3 neighbours within 2 arcmin of a target; maximum diluted depth each could produce.
Usage: w29_gaia_neighbours.py "hh:mm:ss +dd:mm:ss" observed_depth_ppm"""
import sys, io, requests, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

c = SkyCoord(sys.argv[1], unit=(u.hourangle, u.deg)); dep = float(sys.argv[2]) * 1e-6
q = (f"SELECT source_id, ra, dec, phot_g_mean_mag, DISTANCE(POINT({c.ra.deg},{c.dec.deg}), POINT(ra,dec))*3600 AS sep "
     f"FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({c.ra.deg},{c.dec.deg},0.0333)) ORDER BY sep")
r = requests.get("https://gea.esac.esa.int/tap-server/tap/sync",
                 params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=120)
d = pd.read_csv(io.StringIO(r.text))
g0 = d.phot_g_mean_mag.iloc[0]
d["dmag"] = d.phot_g_mean_mag - g0
d["flux_ratio"] = 10 ** (-0.4 * d.dmag)
d["needed_eclipse_depth"] = dep / d.flux_ratio  # depth the neighbour itself must have to mimic the signal
pd.set_option("display.width", 200)
print(d[["source_id", "sep", "phot_g_mean_mag", "dmag", "flux_ratio", "needed_eclipse_depth"]].head(15).round(5).to_string())
