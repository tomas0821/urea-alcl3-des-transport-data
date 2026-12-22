"""
run_discovery.py  (2026-12-10)

Finds the production runs of one analysis campaign on disk, so that reanalysis_eta_v2.py needs no
hand-edited replica lists. Campaigns, exclusions and per-campaign settings live in runs_config.json.

Two layouts:
  flat  (n12 campaign)  <data_dir>/shear_corr_gpu_T<label>.dat, log_prod_gpu_T<label>.lammps,
                        msd_gpu_T<label>.dat. <label> = <T>[_<series>][_r<N>]; T is parsed from it.
  tree  (v3 campaign)   <root>/<comp>/T<T>/r<NN>/ with run.json, log.lammps, shear_corr.dat, msd.dat.
                        A run is used only when run.json has "status": "complete"; T, comp and the
                        production length come from run.json. The label is "T<T>/r<NN>" (the path
                        below <root>/<comp>), which is also what an exclusion names.

Within a (composition, T) group the runs are ordered by (series, replica number); a bare label
counts as replica 1. A group may hold one series only: two series at one temperature (e.g. a
25 ps-window and a 62.5 ps-window set) must be resolved by an exclusion in runs_config.json.

Usage: python3 run_discovery.py [campaign]   prints the inventory (no analysis).
The campaign is chosen by the ANALYSIS_CAMPAIGN environment variable, else runs_config.json's
default_campaign.
"""
import os
import re
import sys
import glob
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("ANALYSIS_CONFIG", os.path.join(ROOT, "runs_config.json"))   # override for tests
_SACF_FLAT = re.compile(r"^shear_corr_gpu_T(.+)\.dat$")
_LABEL = re.compile(r"^(\d+)(?:_(.+))?$")


def load_config(path=CONFIG_PATH):
    return json.load(open(path))


def campaign_name(cfg=None):
    cfg = cfg or load_config()
    name = os.environ.get("ANALYSIS_CAMPAIGN") or cfg["default_campaign"]
    if name not in cfg["campaigns"]:
        raise SystemExit(f"run_discovery: campaign '{name}' not in {CONFIG_PATH}")
    return name


def campaign(name=None, cfg=None):
    cfg = cfg or load_config()
    return cfg["campaigns"][name or campaign_name(cfg)]


def norm_comp(c):
    """'1-1.3' or '1:1.3' -> '1:1.3'."""
    return str(c).replace("-", ":")


def parse_flat_label(label):
    """'500' -> (500, '', 1); '500_r2' -> (500, '', 2); '300_longwin_r3' -> (300, 'longwin', 3);
    '300_longwin' -> (300, 'longwin', 1)."""
    m = _LABEL.match(label)
    if not m:
        return None
    T, rest = int(m.group(1)), m.group(2) or ""
    m2 = re.match(r"^(?:(.+)_)?r(\d+)$", rest)
    if m2:
        return T, m2.group(1) or "", int(m2.group(2))
    return T, rest, 1


def _discover_flat(data_dir, comp):
    runs, skipped = [], []
    for f in sorted(os.listdir(data_dir)):
        m = _SACF_FLAT.match(f)
        if not m:
            continue
        label = m.group(1)
        p = parse_flat_label(label)
        if p is None:
            skipped.append((label, "label not <T>[_<series>][_r<N>]"))
            continue
        log = os.path.join(data_dir, f"log_prod_gpu_T{label}.lammps")
        msd = os.path.join(data_dir, f"msd_gpu_T{label}.dat")
        missing = [os.path.basename(x) for x in (log, msd) if not os.path.exists(x)]
        if missing:
            skipped.append((label, "missing " + ", ".join(missing)))
            continue
        runs.append(dict(comp=comp, T=p[0], series=p[1], rep=p[2], label=label,
                         sacf=os.path.join(data_dir, f), log=log, msd=msd, t_run=None))
    return runs, skipped


def _discover_tree(comp_dir, comp):
    runs, skipped = [], []
    for rj in sorted(glob.glob(os.path.join(comp_dir, "T*", "r*", "run.json"))):
        d = os.path.dirname(rj)
        label = os.path.relpath(d, comp_dir)
        try:
            info = json.load(open(rj))
        except (ValueError, OSError) as e:
            skipped.append((label, f"unreadable run.json ({e})"))
            continue
        if info.get("status") != "complete":
            skipped.append((label, f"status {info.get('status')!r}"))
            continue
        if norm_comp(info.get("comp", comp)) != comp:
            skipped.append((label, f"run.json comp {info.get('comp')!r} does not match folder {comp}"))
            continue
        files = dict(sacf="shear_corr.dat", log="log.lammps", msd="msd.dat")
        missing = [v for v in files.values() if not os.path.exists(os.path.join(d, v))]
        if missing:
            skipped.append((label, "missing " + ", ".join(missing)))
            continue
        rep = info.get("replica")
        if rep is None:
            rep = int(re.sub(r"\D", "", os.path.basename(d)) or 1)
        runs.append(dict(comp=comp, T=int(info["T"]), series="", rep=int(rep), label=label,
                         sacf=os.path.join(d, files["sacf"]), log=os.path.join(d, files["log"]),
                         msd=os.path.join(d, files["msd"]),
                         t_run=float(info["prod_ps"]) if info.get("prod_ps") is not None else None,
                         natoms=info.get("natoms"), dt_fs=info.get("dt_fs"), model_md5=info.get("model_md5"),
                         corr_window_ps=info.get("corr_window_ps"), start_state=info.get("start_state")))
    return runs, skipped


def discover(name=None, cfg=None, verbose=False):
    """Return (systems, skipped, excluded). systems = {comp: dict(data_dir, L, replica_groups={T: [labels]},
    runs={T: [run dicts]})}, compositions in config order, temperatures ascending."""
    cfg = cfg or load_config()
    name = name or campaign_name(cfg)
    c = cfg["campaigns"][name]
    excl = {}
    for e in c.get("exclude", []):
        for lab in e["labels"]:
            excl[(norm_comp(e["comp"]), lab)] = e["reason"]
    systems, skipped_all, excluded = {}, [], []
    for comp_raw, sc in c["systems"].items():
        comp = norm_comp(comp_raw)
        if c["layout"] == "flat":
            data_dir = os.path.join(ROOT, sc["data_dir"])
            runs, skipped = _discover_flat(data_dir, comp)
        elif c["layout"] == "tree":
            data_dir = os.path.join(ROOT, c["root"], comp.replace(":", "-"))
            runs, skipped = (_discover_tree(data_dir, comp) if os.path.isdir(data_dir) else ([], []))
        else:
            raise SystemExit(f"run_discovery: unknown layout {c['layout']!r}")
        skipped_all += [(comp, lab, why) for lab, why in skipped]
        groups = {}
        for r in runs:
            why = excl.get((comp, r["label"]))
            if why is not None:
                excluded.append((comp, r["label"], why))
                continue
            groups.setdefault(r["T"], []).append(r)
        for T, g in groups.items():
            g.sort(key=lambda r: (r["series"], r["rep"]))
            series = sorted({r["series"] for r in g})
            if len(series) > 1:
                raise SystemExit(f"run_discovery: {comp} {T} K mixes series {series} "
                                 f"({', '.join(r['label'] for r in g)}). Exclude one set in runs_config.json.")
        bad = [f"{r['label']} (natoms {r['natoms']}, dt_fs {r['dt_fs']})" for g in groups.values() for r in g
               if (r.get("natoms") is not None and sc.get("natoms") is not None and int(r["natoms"]) != int(sc["natoms"]))
               or (r.get("dt_fs") is not None and abs(float(r["dt_fs"]) - 0.025) > 1e-9)]
        if bad:   # the analysis assumes the box edge L of runs_config.json and dt = 0.025 fs
            raise SystemExit(f"run_discovery: {comp} runs do not match the analysis settings "
                             f"(natoms {sc.get('natoms')}, dt 0.025 fs): {', '.join(bad)}")
        unused = [k for k in excl if k[0] == comp and k not in {(comp, lab) for _, lab, _ in excluded}]
        if unused and verbose:
            print(f"  note: exclusions that matched no run: {unused}")
        systems[comp] = dict(data_dir=data_dir, L=float(sc["L"]),
                             replica_groups={T: [r["label"] for r in groups[T]] for T in sorted(groups)},
                             runs={T: groups[T] for T in sorted(groups)})
    return systems, skipped_all, excluded


def main():
    if len(sys.argv) > 1:
        os.environ["ANALYSIS_CAMPAIGN"] = sys.argv[1]
    cfg = load_config()
    name = campaign_name(cfg)
    systems, skipped, excluded = discover(name, cfg, verbose=True)
    print(f"campaign {name} ({cfg['campaigns'][name]['layout']} layout)")
    for comp, s in systems.items():
        print(f"  {comp}  {os.path.relpath(s['data_dir'], ROOT)}")
        if not s["replica_groups"]:
            print("    no complete runs")
        for T, labs in s["replica_groups"].items():
            print(f"    {T:5d} K  n={len(labs):2d}  {', '.join(labs)}")
    for comp, lab, why in excluded:
        print(f"  excluded {comp} {lab}: {why}")
    for comp, lab, why in skipped:
        print(f"  skipped  {comp} {lab}: {why}")


if __name__ == "__main__":
    main()
