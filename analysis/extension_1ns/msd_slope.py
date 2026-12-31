"""Side check (2026-12-30): replica-mean multi-origin MSD over the full 1 ns, 1:1.3 at 500 K, with its local
log-log slope (1 = diffusive) and apparent D = slope/6, at lags 10-500 ps (fit over lag/1.5 to lag*1.5). Per species too.
Same unwrapping and COM removal as reanalysis_eta_v2.replica_D_multi. Local, read-only."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)          # ROOT = analysis/
DATA = os.path.normpath(os.path.join(ROOT, "..", "md", "extension_1ns", "1-1.3", "T500"))  # the 1 ns runs
OUTD = os.path.join(HERE, "results_rerun"); os.makedirs(OUTD, exist_ok=True)
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
os.environ["REANALYSIS_OUT"] = os.path.join(OUTD, "ra_out")   # bootstrap cache: copy results/ra_out/ here to reuse it
os.makedirs(os.environ["REANALYSIS_OUT"], exist_ok=True)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import reanalysis_eta_v2 as R


def unwrap(path):
    steps, L, types, X = R.read_dump(path)
    L = L[0]
    dX = np.diff(X, axis=0); dX -= L * np.round(dX / L)
    U = np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])
    m = np.array([R.MASS_BY_TYPE[t] for t in types])
    com = (U * m[None, :, None]).sum(1) / m.sum()
    U -= (com - com[0])[:, None, :]
    return (steps - steps[0]) * R.dt, U, types


NL = 200                                         # lags up to 500 ps (frames every 2.5 ps)
M = {}
for lab in R.SYSTEMS["1:1.3"]["replica_groups"][500]:
    t, U, types = unwrap(os.path.join(DATA, lab.split("/")[1], "dump.lammpstrj"))
    mo = {k: np.zeros(NL + 1) for k in ["all"] + list(R.SPECIES)}
    for k in range(1, NL + 1):
        d2 = ((U[k:] - U[:-k]) ** 2).sum(-1)
        mo["all"][k] = d2.mean()
        for sp, ty in R.SPECIES.items():
            mo[sp][k] = d2[:, types == ty].mean()
    for k, v in mo.items():
        M.setdefault(k, []).append(v)
lag = t[:NL + 1]
res = {}
for key, arr in M.items():
    m = np.mean(arr, 0); row = []
    for Lp in (10, 30, 60, 125, 250, 500):
        i = int(round(Lp / 2.5)); j0, j1 = max(1, int(i / 1.5)), min(NL, int(i * 1.5))
        a = np.polyfit(np.log(lag[j0:j1 + 1]), np.log(m[j0:j1 + 1]), 1)[0]
        dapp = np.polyfit(lag[j0:j1 + 1], m[j0:j1 + 1], 1)[0] / 6
        row.append(dict(lag=Lp, msd=float(m[i]), loglog=float(a), D_app=float(dapp)))
    res[key] = row
    print(f"{key:>4}: " + "  ".join(f"{q['lag']}ps {q['msd']:5.1f} A2 a={q['loglog']:.2f} D={q['D_app']:.4f}" for q in row))
json.dump(res, open(os.path.join(OUTD, "msd_slope.json"), "w"), indent=1)
