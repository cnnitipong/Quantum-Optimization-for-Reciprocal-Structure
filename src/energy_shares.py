"""energy_shares.py -- share of the strain energy by action in the sized designs of the engagement sweep.

Live load only. Axial, bending and torsional energy of the beams and total energy of the bearing connectors, from
the element end forces (bending moments vary linearly along an element without span load; shear flexibility is zero).
Usage: python3 energy_shares.py   Output: results/energy_shares.json
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np
from engagement_sweep import model
from engineering_checks import frame, U
from sections import CHS_CATALOG
from model import LINK_SECTION


def energies(m, f):
    P = np.array(m.nodes); E = dict(axial=0., bending=0., torsion=0., connector=0.)
    for k, (e, el) in enumerate(zip(m.elements, f.elements)):
        q = f.element_end_forces_local(k); L = np.linalg.norm(P[e['j']] - P[e['i']]); b = lambda a, c: a * a + c * c - a * c      # end moments a at i, c at j, same sign convention
        a, t = q[6] ** 2 * L / (2 * el['E'] * el['A']), q[9] ** 2 * L / (2 * el['G'] * el['J']); w = L / (6 * el['E']) * (b(q[4], q[10]) / el['Iy'] + b(q[5], q[11]) / el['Iz'])
        if e['kind'] == 'link': E['connector'] += a + t + w
        else: E['axial'] += a; E['torsion'] += t; E['bending'] += w
    C = f.compliance()
    assert abs(2 * sum(E.values()) / C - 1) < 1e-6, (2 * sum(E.values()), C)
    return E


def shares(m, x, load):
    f = frame(m, x, load, False, 'full'); E = energies(m, f); return {k: float(v / sum(E.values())) for k, v in E.items()}, f.compliance()


if __name__ == '__main__':
    out = {}
    for c in ('square', 'hexagonal', 'dome', 'vault', 'bridge'):
        d = json.load(open(os.path.join(U, f'sweep_{c}.json'))); out[c] = {}
        for r in d['rows']:
            s, C = shares(model(c, r['lam'], d['load']), r['x'], d['load']); assert abs(C / r['C'] - 1) < 1e-6; out[c][f"{r['lam']:g}"] = s
        for l in ('0.08', '0.24', '0.36'): print(c, l, {k: round(100 * v, 1) for k, v in out[c][l].items()})
    json.dump(out, open(os.path.join(U, 'energy_shares.json'), 'w'), indent=1)
