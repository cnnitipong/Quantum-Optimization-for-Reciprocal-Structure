"""fixed_point.py -- does the linearised model keep a good design? One exact update from the reference design and from the
best near-uniform design of every structure, with move limits of one and two sections. Writes results/fixed_point.json (design, next design, both C and mass)."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk
from structures import make_case
U = os.path.join(ROOT, 'results'); out = {}
for c in ('square', 'hexagonal', 'dome', 'vault', 'bridge'):
    model, load = make_case(c); fe = fk.FastFE(model, load); T = .6 * fe.mass(np.full(fe.ng, 7)); tq = T - fe.link_mass; ud = json.load(open(os.path.join(U, 'uniform_design.json')))[c]; near = min((ud[k] for k in ('lower1', 'lower2') if ud[k]), key=lambda q: q['C'])['x']
    for n, x in (('reference', json.load(open(os.path.join(U, f'reference_{c}.json')))['x']), ('near-uniform', near)):
        x = np.array(x); C, M, SE = fe.evaluate(x)
        for lim, w in [(l, w) for l in (1, 2) for w in (5., 20., 100., 1000.)]:
            r, a, _ = fk.build(SE, fe.m, x, tq, w, lim); y = fk.exact(r, fe.m, tq, a); C1, M1, _ = fe.evaluate(y); out[f'{c}|{n}|{w:g}|{lim}'] = dict(x=x.tolist(), y=[int(v) for v in y], C=C, C1=C1, mass=M / T, mass1=M1 / T, changed=int((y != x).sum()))
            print(c, n, w, 'limit', lim, 'groups changed', int((y != x).sum()), 'of', fe.ng, 'C %.1f -> %.1f' % (C, C1), 'mass %.3f -> %.3f' % (M / T, M1 / T))
json.dump(out, open(os.path.join(U, 'fixed_point.json'), 'w'), indent=1)
