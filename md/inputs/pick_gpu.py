#!/usr/bin/env python3
"""Choose MIG slice or full A100 for the next stage-4b job (2026-12-11). Prints "mig" or "a100".
Rule (the admin asked for gpu-mig; the user: an A100 is fair to use when it is idle):
  1. a free 1g.10gb slice on cngpu002 (after subtracting jobs already pending for slices) -> mig
  2. else a full A100 that is idle, on a node with >= 4 free CPUs, and nobody else (no other user) has a job
     pending in partition gpu -> a100. A job held by BeginTime that cannot start within --hours hours (the time
     limit of the job being placed: 7 for an equilibration, 11.5 for a piece) is not counted: whatever we start
     now ends before it becomes eligible (2026-12-16).
  3. else mig (wait in the gpu-mig queue).
--taken-mig/--taken-a100: picks already made in this submission run (so ten picks do not all take one free GPU).
Read-only: calls squeue and scontrol only."""
import argparse, datetime, getpass, re, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--taken-mig", type=int, default=0); ap.add_argument("--taken-a100", type=int, default=0)
ap.add_argument("--mig-only", action="store_true"); ap.add_argument("--hours", type=float, default=11.5); ap.add_argument("-v", action="store_true")
a = ap.parse_args()
me = getpass.getuser()
NODES = {"cngpu001": {"a100": 4, "mig": 0}, "cngpu002": {"a100": 3, "mig": 7}}

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True).stdout

def gres_count(b):
    """'gres/gpu:a100:1' or 'gpu:a100_1g.10gb:1' -> ('a100'|'mig'|None, n)."""
    m = re.search(r"gpu:(a100_1g\.10gb|a100)(?::(\d+))?", b)
    if not m:
        return None, 0
    return ("mig" if "1g" in m.group(1) else "a100"), int(m.group(2) or 1)

used = {n: {"a100": 0, "mig": 0} for n in NODES}
for line in sh("squeue -h -t R,CG -w " + ",".join(NODES) + " -o '%N|%b'").splitlines():
    node, b = line.split("|", 1)
    kind, k = gres_count(b)
    if kind and node in used:
        used[node][kind] += k
pend = {"a100": 0, "mig": 0}; others_pending_gpu = 0
now = datetime.datetime.now()
for line in sh("squeue -h -t PD -p gpu,gpu-mig -o '%u|%P|%r|%S|%b'").splitlines():
    u, part, reason, start, b = line.split("|", 4)
    if reason == "BeginTime":
        try:
            if datetime.datetime.fromisoformat(start) - now > datetime.timedelta(hours=a.hours):
                continue
        except ValueError:
            pass
    kind, k = gres_count(b)
    if kind:
        pend[kind] += k
    if u != me and "gpu" in part.split(",") and part != "gpu-mig":
        others_pending_gpu += 1
cpu_free, ok_state = {}, {}
for n in NODES:
    info = sh(f"scontrol show node -o {n}")
    cfg = int(re.search(r"CfgTRES=cpu=(\d+)", info).group(1))
    m = re.search(r"AllocTRES=cpu=(\d+)", info); alloc = int(m.group(1)) if m else 0
    cpu_free[n] = cfg - alloc
    st = re.search(r"State=(\S+)", info).group(1)
    ok_state[n] = not any(x in st for x in ("DRAIN", "DOWN", "FAIL", "MAINT", "RESERVED", "NOT_RESPONDING"))
free_mig = max(0, NODES["cngpu002"]["mig"] - used["cngpu002"]["mig"] - pend["mig"] - a.taken_mig) if ok_state["cngpu002"] else 0
free_a100 = sum(max(0, NODES[n]["a100"] - used[n]["a100"]) for n in NODES if ok_state[n] and cpu_free[n] >= 4)
free_a100 = max(0, free_a100 - pend["a100"] - a.taken_a100)
choice = "mig" if (free_mig > 0 or a.mig_only or free_a100 == 0 or others_pending_gpu > 0) else "a100"
if a.v:
    print(f"# used {used} pending {pend} others_pending_gpu {others_pending_gpu} cpu_free {cpu_free} "
          f"free_mig {free_mig} free_a100 {free_a100}")
print(choice)
