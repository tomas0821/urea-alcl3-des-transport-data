#!/usr/bin/env python3
"""Merge the production pieces p1..pN of one stage-4b replica into the single-run layout the analysis reads
(run_discovery.py tree mode, gate_check.py, stationarity_check.py): log.lammps, msd.dat, shear_pressures.dat,
devi.out, dump.lammpstrj and shear_corr.dat in the replica folder; then run.json status -> complete.

Each series is joined by timestep: rows (or dump frames) of piece k at or before the last step of piece k-1 are
dropped (the join step is written by both pieces). shear_corr.dat:
  one piece   -> a copy of p1/shear_corr.dat (LAMMPS ave/correlate over the whole production). The SACF is also
                 recomputed from p1/stress10.dat and compared; the max relative difference is stored as a check
                 that the offline route reproduces ave/correlate (1e-6 on the 2026-12-11 LJ test).
  N > 1 pieces -> computed from the joined stress10.dat (every 10 steps, the samples ave/correlate uses):
                 C(k) = sum_n x[n] x[n-k] / (N - k), k < Nrepeat, written in the ave/correlate file format with
                 one block. This keeps every time origin, including those that straddle a join.
Checks (status 'merge_flagged' instead of 'complete' if one fails): every piece finished; the joined steps are
strictly increasing with no gap; the MSD does not restart at a join (first MSD of piece k >= 0.8 x last of
piece k-1); for one piece, offline vs ave/correlate SACF agree to 1e-4.
Usage: merge_pieces.py RUN_DIR [--allow-missing] (the flag is for tests only)."""
import argparse, json, os, shutil, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("--allow-missing", action="store_true")
a = ap.parse_args()
W = a.run_dir
meta = json.load(open(os.path.join(W, "run.json")))
N = int(meta["pieces"]); nrep = int(round(meta["corr_window_ps"] / (10 * 0.025e-3)))
pieces = [os.path.join(W, f"p{k}") for k in range(1, N + 1)]
flags, info = [], {}

def need(path):
    if os.path.exists(path):
        return True
    if a.allow_missing:
        return False
    sys.exit(f"ABORT: missing {path}")

for p in pieces:
    need(os.path.join(p, "restart_final.bin"))

def join_table(name, out_name=None):
    """Join a whitespace table whose first column is the timestep; '#' header lines come from piece 1."""
    paths = [os.path.join(p, name) for p in pieces]
    if not all(need(x) for x in paths):
        return None
    head, rows, last = [], [], -1
    for i, path in enumerate(paths):
        for line in open(path):
            if line.startswith("#") or not line.strip():
                if i == 0 and line.startswith("#"):
                    head.append(line)
                continue
            step = int(float(line.split()[0]))
            if step > last:
                rows.append(line); last = step
    if out_name:
        with open(os.path.join(W, out_name), "w") as f:
            f.writelines(head + rows)
    return rows

# --- simple tables ---
msd_rows = join_table("msd.dat", "msd.dat")
join_table("shear_pressures.dat", "shear_pressures.dat")
join_table("devi.out", "devi.out")
s10 = join_table("stress10.dat")            # kept in the pieces only (large); used for the SACF below

# --- MSD join check ---
if msd_rows is not None and N > 1:
    for k in range(1, N):
        prev = [l for l in open(os.path.join(pieces[k - 1], "msd.dat")) if l.strip() and not l.startswith("#")]
        nxt = [l for l in open(os.path.join(pieces[k], "msd.dat")) if l.strip() and not l.startswith("#")]
        last_prev, first_next = float(prev[-1].split()[1]), float(nxt[0].split()[1])
        r = first_next / last_prev if last_prev > 0 else float("nan")
        info[f"msd_join_ratio_p{k}_p{k+1}"] = round(r, 4)
        if not r >= 0.8:
            flags.append(f"MSD restarts at the p{k}/p{k+1} join (ratio {r:.3f})")

# --- log.lammps: piece logs back to back, thermo rows at or before the previous piece's last step dropped ---
logs = [os.path.join(p, "log.lammps") for p in pieces]
if all(need(x) for x in logs):
    out, last = [], -1
    for i, path in enumerate(logs):
        on, mx = False, last
        out.append(f"# ==== merge_pieces.py: piece {i + 1} of {N} ({path}) ====\n")
        for line in open(path, errors="replace"):
            t = line.split()
            if t[:2] == ["Step", "c_T"]:
                on = True
            elif on and t and t[0] == "Loop":
                on = False
            elif on and len(t) == 6:
                try:
                    st = int(t[0])
                    if st <= last:
                        continue
                    mx = max(mx, st)
                except ValueError:
                    pass
            out.append(line)
        last = mx
    open(os.path.join(W, "log.lammps"), "w").writelines(out)

# --- dump.lammpstrj: frames joined by timestep ---
dumps = [os.path.join(p, "dump.lammpstrj") for p in pieces]
if all(need(x) for x in dumps):
    last = -1
    with open(os.path.join(W, "dump.lammpstrj"), "w") as fo:
        for path in dumps:
            with open(path) as f:
                frame = []
                for line in f:
                    if line.startswith("ITEM: TIMESTEP") and frame:
                        st = int(frame[1])
                        if st > last:
                            fo.writelines(frame); last = st
                        frame = []
                    frame.append(line)
                if frame:
                    st = int(frame[1])
                    if st > last:
                        fo.writelines(frame); last = st

# --- SACF ---
def offline_sacf(x, nrep):
    n = len(x); nfft = 1 << int(np.ceil(np.log2(2 * n)))
    cnt = n - np.arange(nrep)
    cols = []
    for c in range(x.shape[1]):
        f = np.fft.rfft(x[:, c], nfft)
        cols.append(np.fft.irfft(f * np.conj(f), nfft)[:nrep] / cnt)
    return np.array(cols).T, cnt

def last_block(path):
    blocks, cur = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) == 2:
            if cur:
                blocks.append(np.array(cur, float))
            cur = []
        else:
            cur.append(p)
    blocks.append(np.array(cur, float))
    return blocks[-1]

if s10 is not None:
    arr = np.array([l.split() for l in s10], float)
    steps = arr[:, 0].astype(np.int64)
    d = np.diff(steps)
    if not (d == 10).all():
        flags.append(f"stress10 steps not evenly spaced by 10 (min {d.min()}, max {d.max()})")
    C, cnt = offline_sacf(arr[:, 1:], nrep)
    if N == 1:
        src = os.path.join(pieces[0], "shear_corr.dat")
        shutil.copyfile(src, os.path.join(W, "shear_corr.dat"))
        B = last_block(src)
        if B.shape[0] != nrep or not np.array_equal(B[:, 2].astype(np.int64), cnt):
            flags.append("offline SACF counts differ from ave/correlate")
            rel = float("nan")
        else:
            rel = float(np.max(np.abs(C - B[:, 3:]) / np.abs(B[:, 3:]).max(axis=0)))
        info["sacf_source"] = "ave/correlate (single piece)"
        info["sacf_offline_vs_avecorrelate_maxrel"] = rel
        if not rel < 1e-4:
            flags.append(f"offline SACF differs from ave/correlate (max rel {rel:.2e})")
    else:
        with open(os.path.join(W, "shear_corr.dat"), "w") as f:
            f.write("# Time-correlated data for fix CORR (merge_pieces.py: offline over %d joined pieces)\n" % N)
            f.write("# Timestep Number-of-time-windows\n")
            f.write("# Index TimeDelta Ncount v_pxy*v_pxy v_pxz*v_pxz v_pyz*v_pyz\n")
            f.write(f"{steps[-1]} {nrep}\n")
            for k in range(nrep):
                f.write("%d %d %d %.6g %.6g %.6g\n" % (k + 1, 10 * k, cnt[k], C[k, 0], C[k, 1], C[k, 2]))
        info["sacf_source"] = f"offline from stress10.dat over {N} joined pieces"
    info["prod_steps_joined"] = int(steps[-1] - steps[0])

meta.update(info)
meta["merge_flags"] = flags
meta["status"] = "merge_flagged" if flags else "complete"
tmp = os.path.join(W, "run.json.tmp")
json.dump(meta, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(W, "run.json"))
print(meta["status"], "|", "; ".join(flags) if flags else "all checks passed", "|", json.dumps(info))
