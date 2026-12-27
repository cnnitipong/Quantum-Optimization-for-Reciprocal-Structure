"""bridge_mechanism.py -- energy shares of the bridge under full and half-span live load, and the symmetry of its buckling mode.
Usage: python3 bridge_mechanism.py   Output: results/bridge_mechanism.json
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np
from structures import make_case
from engineering_checks import frame, U
from energy_shares import energies
from buckling import critical_factor
m, load = make_case('bridge'); x = json.load(open(os.path.join(U, 'reference_bridge.json')))['x']; P = np.array(m.nodes); mid = .5 * (P[:, 0].min() + P[:, 0].max()); out = {}
mir = np.array([np.argmin(np.linalg.norm(P - [2 * mid - p[0], p[1], p[2]], axis=1)) for p in P]); err = np.linalg.norm(P[mir] * [-1, 1, 1] + [2 * mid, 0, 0] - P, axis=1).max(); out['mirror_error_mm'] = 1e3 * float(err)
for live in ('full', 'half'):
    f = frame(m, x, load, True, live); E = energies(m, f); out[live] = {k: float(v / sum(E.values())) for k, v in E.items()}; mu, mode = critical_factor(f, return_mode=True)
    Z = np.asarray(f.U).reshape(-1, 6)[:len(P), 2]; out[live]['uz_antisymmetric_share'] = float(np.sum(((Z - Z[mir]) / 2) ** 2) / np.sum(Z ** 2))
    V = mode[:len(P), :3, 0]; a = (V - V[mir] * [-1, 1, 1]) / 2                                       # part of the mode that changes sign under the mirror x -> -x
    out[live].update(alpha_cr=float(mu[0]), mode_antisymmetric_share=float(np.sum(a ** 2) / np.sum(V ** 2)), mode_direction_share=(np.sum(V ** 2, 0) / np.sum(V ** 2)).tolist())
print(json.dumps(out)); json.dump(out, open(os.path.join(U, 'bridge_mechanism.json'), 'w'), indent=1)
