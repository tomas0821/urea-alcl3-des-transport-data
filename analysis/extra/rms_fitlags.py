# RMS displacement (all atoms, multi-origin) at the start and end of the D fit window (lags T/4, T/2), 600-900 K
import os, sys, numpy as np
os.environ["ANALYSIS_CAMPAIGN"]="v3"; os.environ["REANALYSIS_OUT"]=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out_rms")
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # analysis/
import reanalysis_eta_v2 as R
for comp,s in R.SYSTEMS.items():
    for T in (600,700):
        res=[]
        for l in s["replica_groups"][T]:
            steps,L,types,X=R.read_dump(os.path.join(s["data_dir"],l,"dump.lammpstrj")); L=L[0]
            dX=np.diff(X,axis=0); dX-=L*np.round(dX/L); U=np.concatenate([X[:1],X[:1]+np.cumsum(dX,axis=0)])
            m=np.array([R.MASS_BY_TYPE[t] for t in types]); com=(U*m[None,:,None]).sum(1)/m.sum(); U-=(com-com[0])[:,None,:]
            nlag=(len(steps)-1)//2; t=(steps-steps[0])*R.dt; k1=int(np.argmax(t[:nlag+1]>=0.25*t[-1]-1e-9))   # first lag in the D window, as replica_D_multi
            f=lambda k: np.sqrt(((U[k:]-U[:-k])**2).sum(-1).mean())
            res.append((f(k1),f(nlag), np.sqrt(((U[-1]-U[0])**2).sum(-1).mean())))
        r=np.array(res)
        print(f"{comp} {T} K: RMS at T/4 median {np.median(r[:,0]):.2f} (range {r[:,0].min():.2f}-{r[:,0].max():.2f}); at T/2 median {np.median(r[:,1]):.2f} (range {r[:,1].min():.2f}-{r[:,1].max():.2f}); single-origin end median {np.median(r[:,2]):.2f}",flush=True)
