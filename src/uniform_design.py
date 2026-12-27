"""uniform_design.py -- simple designs without optimisation, as a baseline for the sizing methods.

For every structure: the uniform design with each section, and the family that starts from the lightest uniform design
heavier than the mass band and lowers one group, or two groups, by one section. The best member of the family inside
the band needs K + K(K-1)/2 analyses or fewer. Writes results/uniform_design.json.
"""
import os, sys, json, itertools
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk
from structures import make_case
U = os.path.join(ROOT, 'results'); out = {}
for c in ('square', 'hexagonal', 'dome', 'vault', 'bridge'):
    model, load = make_case(c); fe = fk.FastFE(model, load); K = fe.ng; T = .6 * fe.mass(np.full(K, 7)); R = json.load(open(os.path.join(U, f'reference_{c}.json')))['C']
    u = [(float(fe.mass(np.full(K, s)) / T), float(fe.evaluate(np.full(K, s))[0])) for s in range(8)]; s0 = next(s for s in range(8) if u[s][0] >= .95); res = dict(target=T, uniform=u, start=s0)
    for n in (0, 1, 2):
        best = None; k = 0
        for g in itertools.combinations(range(K), n):
            x = np.full(K, s0); x[list(g)] -= 1; m = fe.mass(x) / T
            if abs(m - 1) > .05: continue
            v = fe.evaluate(x)[0]; k += 1
            if best is None or v < best[0]: best = (float(v), float(m), [int(q) for q in x])
        res[f'lower{n}'] = best and dict(C=best[0], mass=best[1], x=best[2], tried=k)
    out[c] = res; print(c, 'uniform (mass/target, C):', [(round(a, 3), round(b)) for a, b in u[4:]], '| above reference %:', {n: res[f'lower{n}'] and (round(100 * (res[f'lower{n}']['C'] / R - 1), 1), round(res[f'lower{n}']['mass'], 3), res[f'lower{n}']['tried']) for n in (0, 1, 2)}, 'uniform-start', s0, 'gap uniform %.1f' % (100 * (u[s0][1] / R - 1)))
json.dump(out, open(os.path.join(U, 'uniform_design.json'), 'w'), indent=1)
