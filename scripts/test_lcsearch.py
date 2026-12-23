import sys, time, numpy as np, pandas as pd
from lcsearch import *
tic=int(sys.argv[1]); pmin=float(sys.argv[2]); pmax=float(sys.argv[3])
x=pd.read_csv(ROOT/"data/exofop_toi.csv"); x=x[x["TIC ID"]==tic]
print(x[["TOI","Period (days)","Planet Radius (R_Earth)","Planet SNR","TFOPWG Disposition","Sectors"]].to_string())
known=[(r["Period (days)"], r["Epoch (BJD)"]-2457000, r["Duration (hours)"]/24) for _,r in x.iterrows()]
T=time.time(); res=get_lc(f"TIC {tic}", "TESS"); print("lc", res[3], "%.0fs"%(time.time()-T))
t,f,e,_=res
if len(t)>150000: t,f,e=bin_lc(t,f,e,10/1440)
tt,ff,ee=prep(t,f,e,known)
ms=x["Stellar Mass (M_Sun)"].fillna(1).values[0]; rs=x["Stellar Radius (R_Sun)"].fillna(1).values[0]
T=time.time(); r=tls_window(tt,ff,ee,pmin,pmax,ms,rs); print("TLS", {k:v for k,v in r.items() if k!='per_tr_snr'}, "%.0fs"%(time.time()-T))
r2=tls_window(tt,2-ff,ee,pmin,pmax,ms,rs); print("INV", {k:v for k,v in r2.items() if k!='per_tr_snr'})
# sanity: recover a known planet
P0,t00,d0=known[0]
kk=[k for k in known if k[0]!=P0]
tt,ff,ee=prep(t,f,e,kk); r3=tls_window(tt,ff,ee,P0*0.95,P0*1.05,ms,rs); print("KNOWN P=%.3f"%P0, {k:v for k,v in r3.items() if k!='per_tr_snr'})
