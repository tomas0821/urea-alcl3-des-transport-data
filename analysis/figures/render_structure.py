"""render_structure.py (2026-12-23): OVITO renders for the structure figure of the v3 manuscript.

Last stored frame of run r01 at 300 K for each composition (md/production/<comp>/T300/r01/dump.lammpstrj).
Al species by the classification of speciation_census.py (Al-Cl 2.8 A, Al-O 2.5 A; Al joined through shared Cl
form one cluster), with charge 3 n_Al - n_Cl (urea neutral): cation > 0, neutral 0, anion < 0.
Writes, in this folder:
  cell_<comp>.png              whole cell, Al polyhedra coloured by charge class, Cl and urea neutral grey
  species_<name>.png           close-ups of single species cut from the 1:1.3 frame, element colours
  structure_species.json       the per-Al classes and the atoms of each close-up (for the caption and checks)
Run: LD_LIBRARY_PATH=~/.venvs/structviz/syslib/root/usr/lib/x86_64-linux-gnu ~/.venvs/structviz/bin/python render_structure.py
Rendering runs locally (Tachyon, CPU)."""
import json
import os
import numpy as np
from ovito.data import DataCollection, ParticleType
from ovito.io import import_file
from ovito.modifiers import (CreateBondsModifier, ExpressionSelectionModifier, CoordinationPolyhedraModifier,
                             ClearSelectionModifier)
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer, BondsVis

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RC_CL, RC_O = 2.8, 2.5
AL, CL, C, H, N, O = 1, 2, 3, 4, 5, 6                         # production type order
CLASS_COL = {1: (0.925, 0.275, 0.278), -1: (0.416, 0.298, 0.886), 0: (0.80, 0.80, 0.80)}   # #ec4647, #6a4ce2, grey
ELEM = {AL: ((0.70, 0.61, 0.86), 0.55), CL: ((0.24, 0.71, 0.29), 0.55), C: ((0.25, 0.25, 0.25), 0.40),
        H: ((0.96, 0.96, 0.96), 0.22), N: ((0.17, 0.33, 0.85), 0.40), O: ((0.85, 0.13, 0.13), 0.40)}
FOV_SPECIES = 6.4                                           # half the visible height (A), same for all close-ups
RENDER = TachyonRenderer(ambient_occlusion=True, antialiasing_samples=12)


def read_last_frame(path):
    with open(path) as f:
        lines = f.readlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("ITEM: TIMESTEP")]
    i = starts[-1]
    step = int(lines[i + 1]); n = int(lines[i + 3])
    lo_hi = [list(map(float, lines[i + 5 + k].split()[:2])) for k in range(3)]
    cols = lines[i + 8].split()[2:]
    a = np.array([lines[i + 9 + k].split() for k in range(n)], dtype=float)
    a = a[np.argsort(a[:, cols.index("id")])]
    lo = np.array([p[0] for p in lo_hi]); L = np.array([p[1] - p[0] for p in lo_hi])
    return step, a[:, cols.index("type")].astype(int), a[:, [cols.index(c) for c in "xyz"]] - lo, L


def mic(d, L):
    return d - L * np.round(d / L)


def dist(a, b, L):
    return np.linalg.norm(mic(a[:, None, :] - b[None, :, :], L), axis=-1)


def classify(types, x, L):
    """Per-Al cluster id, label and charge class, as in speciation_census.classify."""
    al = np.where(types == AL)[0]; cl = np.where(types == CL)[0]; o = np.where(types == O)[0]
    dcl = dist(x[al], x[cl], L) < RC_CL; do = dist(x[al], x[o], L) < RC_O
    parent = list(range(len(al)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for j in range(len(cl)):
        b = np.where(dcl[:, j])[0]
        for k in b[1:]:
            parent[find(k)] = find(b[0])
    groups = {}
    for i in range(len(al)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        m = np.array(g)
        n_cl = int(dcl[m].any(0).sum()); n_o = int(do[m].any(0).sum())
        q = 3 * len(m) - n_cl
        lab = f"Al{len(m)}Cl{n_cl}" + (f"(urea){n_o}" if n_o else "")
        out.append(dict(al=[int(al[i]) for i in m], cl=[int(cl[j]) for j in np.where(dcl[m].any(0))[0]],
                        o=[int(o[j]) for j in np.where(do[m].any(0))[0]], label=lab, charge=int(q)))
    return out


def urea_atoms(o_idx, types, x, L):
    """Atoms of the urea molecule that contains O atom o_idx (C within 1.45 A, N within 1.55 A of C, H within 1.2 A of N)."""
    c = np.where(types == C)[0]; c = c[np.argmin(dist(x[[o_idx]], x[c], L)[0])]
    n = np.where(types == N)[0]; n = n[dist(x[[c]], x[n], L)[0] < 1.55]
    h = np.where(types == H)[0]; h = h[(dist(x[n], x[h], L) < 1.2).any(0)]
    return [int(o_idx), int(c)] + [int(i) for i in n] + [int(i) for i in h]


def render_cell(comp, out_png):
    path = os.path.join(ROOT, "md", "production", comp, "T300", "r01", "dump.lammpstrj")
    step, types, x, L = read_last_frame(path)
    clusters = classify(types, x, L)
    cls = np.full(len(types), 9)
    for c in clusters:
        cls[c["al"]] = int(np.sign(c["charge"]))
    pipe = import_file(path)
    last = pipe.source.num_frames - 1

    def add_props(frame, data):
        assert data.particles.count == len(types)
        data.particles_.create_property("SpeciesClass", data=cls)
        col = np.array([(0.78, 0.78, 0.78) if t == CL else (0.66, 0.62, 0.57) for t in types])
        col[types == AL] = [CLASS_COL[int(c)] for c in cls[types == AL]]
        data.particles_.create_property("Color", data=col)
        rad = np.where(types == CL, 0.42, np.where(types == H, 0.12, np.where(types == AL, 0.3, 0.2)))
        data.particles_.create_property("Radius", data=rad)
    pipe.modifiers.append(add_props)
    pipe.source.data.cell.vis.line_width = 0.12
    pipe.source.data.cell.vis.rendering_color = (0.25, 0.25, 0.25)
    bonds = CreateBondsModifier(mode=CreateBondsModifier.Mode.Pairwise)
    for a, b, r in (("1", "2", RC_CL), ("1", "6", RC_O), ("3", "6", 1.45), ("3", "5", 1.55), ("5", "4", 1.2)):
        bonds.set_pairwise_cutoff(int(a), int(b), r)
    bonds.vis.width = 0.18
    bonds.vis.coloring_mode = BondsVis.ColoringMode.Uniform
    bonds.vis.color = (0.66, 0.62, 0.57)
    pipe.modifiers.append(bonds)
    for q in (1, -1, 0):
        pipe.modifiers.append(ExpressionSelectionModifier(expression=f"ParticleType==1 && SpeciesClass=={q}"))
        poly = CoordinationPolyhedraModifier()
        poly.vis.surface_color = CLASS_COL[q]
        poly.vis.surface_transparency = 0.0 if q else 0.25
        poly.vis.highlight_edges = True
        pipe.modifiers.append(poly)
    pipe.modifiers.append(ClearSelectionModifier())
    pipe.add_to_scene()
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(-1, -0.55, -0.45))
    vp.zoom_all()
    vp.render_image(filename=out_png, size=(1800, 1800), background=(1, 1, 1), frame=last, renderer=RENDER)
    pipe.remove_from_scene()
    return step, types, x, L, clusters


def render_species(name, idx, types, x, L, out_png):
    ref = x[idx[0]]
    pos = ref + mic(x[idx] - ref, L)
    pos -= pos.mean(0)
    # look along the axis of least extent so the species is seen broad-side
    w, v = np.linalg.eigh(np.cov(pos.T))
    view = v[:, 0]
    t = types[idx]
    data = DataCollection()
    data.create_cell(np.diag([40.0, 40.0, 40.0]), pbc=(False, False, False))
    data.cell.vis.enabled = False
    p = data.create_particles(count=len(idx))
    p.create_property("Position", data=pos + 20.0)
    ptype = p.create_property("Particle Type", data=t)
    for k, nm in ((AL, "Al"), (CL, "Cl"), (C, "C"), (H, "H"), (N, "N"), (O, "O")):
        ptype.types.append(ParticleType(id=k, name=nm, color=ELEM[k][0], radius=ELEM[k][1]))
    p.create_property("Color", data=[ELEM[k][0] for k in t])
    p.create_property("Radius", data=[ELEM[k][1] for k in t])
    pipe = Pipeline(source=StaticSource(data=data))
    bonds = CreateBondsModifier(mode=CreateBondsModifier.Mode.Pairwise)
    for a, b, r in ((AL, CL, RC_CL), (AL, O, RC_O), (C, O, 1.45), (C, N, 1.55), (N, H, 1.2)):
        bonds.set_pairwise_cutoff(a, b, r)
    bonds.vis.width = 0.22
    pipe.modifiers.append(bonds)
    pipe.add_to_scene()
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(-view), camera_pos=(20.0, 20.0, 20.0), fov=FOV_SPECIES)
    vp.render_image(filename=out_png, size=(900, 900), background=(1, 1, 1), renderer=RENDER)
    pipe.remove_from_scene()


def main():
    summary = {}
    frames = {}
    for comp in ("1-1.3", "1-1.5"):
        step, types, x, L, clusters = render_cell(comp, os.path.join(HERE, f"cell_{comp}.png"))
        frames[comp] = (types, x, L, clusters)
        n_al = sum(len(c["al"]) for c in clusters)
        frac = {q: sum(len(c["al"]) for c in clusters if np.sign(c["charge"]) == q) / n_al for q in (1, 0, -1)}
        summary[comp] = dict(step=step, n_al=n_al, frac_al_cation=frac[1], frac_al_neutral=frac[0], frac_al_anion=frac[-1],
                             labels={lab: sum(len(c["al"]) for c in clusters if c["label"] == lab)
                                     for lab in sorted({c["label"] for c in clusters})})
        print(comp, "step", step, {k: round(v, 3) for k, v in frac.items()})
    # close-ups from the 1:1.3 frame: the five most common species of Table S5
    types, x, L, clusters = frames["1-1.3"]
    want = {"AlCl3_urea": "Al1Cl3(urea)1", "Al2Cl6_urea": "Al2Cl6(urea)1", "Al2Cl7": "Al2Cl7",
            "AlCl4": "Al1Cl4", "AlCl2_urea2": "Al1Cl2(urea)2"}
    summary["closeups"] = {}
    for name, lab in want.items():
        c = next(c for c in clusters if c["label"] == lab)
        idx = c["al"] + c["cl"]
        for o in c["o"]:
            idx += urea_atoms(o, types, x, L)
        render_species(name, idx, types, x, L, os.path.join(HERE, f"species_{name}.png"))
        summary["closeups"][name] = dict(label=lab, charge=c["charge"], atoms=idx)
        print("rendered", name, lab, "charge", c["charge"], len(idx), "atoms")
    json.dump(summary, open(os.path.join(HERE, "structure_species.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
