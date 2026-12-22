#!/usr/bin/env python3
"""Convert Packmol XYZ output to QE ATOMIC_POSITIONS block (angstrom).

Usage:
    python3 xyz_to_qe_positions.py packed_1-1.3.xyz 13.41
    python3 xyz_to_qe_positions.py packed_1-1.5.xyz 13.85
"""
import sys

xyz_file = sys.argv[1]
box = float(sys.argv[2])

with open(xyz_file) as f:
    n_atoms = int(f.readline())
    f.readline()  # comment
    atoms = [line.split() for line in f if line.strip()]

elem_counts = {}
for a in atoms:
    elem_counts[a[0]] = elem_counts.get(a[0], 0) + 1

print(f"# from {xyz_file}, box = {box} A")
print(f"# atom counts: {dict(sorted(elem_counts.items()))}")
print(f"# nat = {sum(elem_counts.values())}")
print()
print(f"CELL_PARAMETERS angstrom")
print(f"  {box:.4f}  0.0000  0.0000")
print(f"   0.0000 {box:.4f}  0.0000")
print(f"   0.0000  0.0000 {box:.4f}")
print()
print(f"ATOMIC_POSITIONS angstrom")
for a in atoms:
    print(f"  {a[0]:<2s}  {float(a[1]):12.6f}  {float(a[2]):12.6f}  {float(a[3]):12.6f}")
