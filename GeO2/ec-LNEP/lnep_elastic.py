#!/usr/bin/env python3
"""Elastic stiffness of POSCAR using the finite-strain method in ec.py."""
import argparse
import hashlib
import json
import time
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import torch
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS
from ase.units import GPa
from torchnep.ase_calculator import LNEP


def elastic_tensor(atoms, clamped, epsilon, fmax, steps):
    # Same 180 deformation matrices and least-squares fit as calorine 3.0.
    deformations = []
    for i, j in combinations_with_replacement(range(9), r=2):
        for s1, s2 in product([-1, 1], repeat=2):
            strain = np.zeros((3, 3))
            strain.flat[i], strain.flat[j] = s1, s2
            deformations.append(strain * epsilon)
    energies = []
    energy0 = atoms.get_potential_energy()
    for index, strain in enumerate(deformations, 1):
        deformed = atoms.copy()
        deformed.calc = atoms.calc
        deformed.set_cell(atoms.cell.array + atoms.cell.array @ strain.T, scale_atoms=True)
        if not clamped:
            opt = BFGS(deformed, logfile=None)
            if not opt.run(fmax=fmax, steps=steps):
                raise RuntimeError(f'Internal relaxation failed for deformation {index}')
        energy = deformed.get_potential_energy()
        if not np.isfinite(energy):
            raise ValueError(f'Non-finite energy for deformation {index}')
        energies.append(energy - energy0)
        if index % 20 == 0 or index == len(deformations):
            print(f"{'Clamped' if clamped else 'Relaxed'}: {index}/{len(deformations)}", flush=True)
    strains = np.asarray(deformations)
    design = 0.5 * np.einsum('nij,nkl->nijkl', strains, strains).reshape(len(strains), -1)
    c = np.linalg.lstsq(design, energies, rcond=None)[0].reshape(3, 3, 3, 3)
    c /= atoms.get_volume() * GPa
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    return np.array([[c[a + b] for b in pairs] for a in pairs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--structure', default='POSCAR')
    parser.add_argument('--model', default='nep5_best.txt')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--fmax', type=float, default=1e-5)
    parser.add_argument('--epsilon', type=float, default=1e-3)
    parser.add_argument('--steps', type=int, default=500)
    args = parser.parse_args()
    if args.fmax <= 0 or args.epsilon <= 0 or args.steps <= 0:
        parser.error('fmax, epsilon, and steps must be positive')
    t0 = time.time()
    atoms = read(args.structure)
    if not np.all(atoms.pbc):
        raise ValueError('Structure must be periodic in all directions')
    atoms.calc = LNEP(args.model, dtype='float64', device=args.device)
    print(f'Model: {args.model}; device: {args.device}; precision: float64', flush=True)
    print(f'fmax={args.fmax} eV/angstrom; strain={args.epsilon}', flush=True)
    cell_filter = FrechetCellFilter(atoms)
    opt = BFGS(cell_filter, logfile='relaxation.log')
    if not opt.run(fmax=args.fmax, steps=args.steps):
        raise RuntimeError('Cell and atomic relaxation did not converge')
    force_max = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    stress = atoms.get_stress() / GPa
    print(f'Relaxed in {opt.nsteps} steps; maximum force = {force_max:.9g} eV/angstrom', flush=True)
    print(f'Stress (GPa): {stress}', flush=True)
    write('POSCAR_relaxed', atoms, format='vasp', direct=True, vasp5=True)
    relaxed = elastic_tensor(atoms, False, args.epsilon, args.fmax, args.steps)
    clamped = elastic_tensor(atoms, True, args.epsilon, args.fmax, args.steps)
    result = {'structure': args.structure, 'model': args.model,
              'model_sha256': hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
              'device': args.device, 'precision': 'float64', 'fmax_eV_per_angstrom': args.fmax,
              'strain': args.epsilon, 'units': 'GPa', 'voigt_order': ['xx','yy','zz','yz','xz','xy'],
              'relaxed_cell_angstrom': atoms.cell.array.tolist(), 'residual_force_eV_per_angstrom': force_max,
              'residual_stress_GPa': stress.tolist(), 'relaxed_ion_GPa': relaxed.tolist(),
              'clamped_ion_GPa': clamped.tolist()}
    Path('elastic_results.json').write_text(json.dumps(result, indent=2) + '\n')
    with np.printoptions(precision=2, suppress=True):
        print('Relaxed elastic constants (GPa):\n', relaxed)
        print('Clamped elastic constants (GPa):\n', clamped)
        print('Relaxed-ion eigenvalues (GPa):', np.linalg.eigvalsh((relaxed + relaxed.T) / 2))
    print(f'Elapsed: {time.time()-t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
