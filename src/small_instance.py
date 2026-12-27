"""small_instance.py -- all sizing loops on a fan unit small enough to enumerate (three groups, 512 designs).

Mass target 60 percent of the largest-section mass, 5 percent band, 50 evaluations, 30 seeds and
the same weights as the uniform benchmark. Writes results/small.json: for every method and
weight the number of seeds that reach the enumerated constrained optimum and the mean gap.
"""
import os, sys, json, itertools
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub
from structures import fan_unit
from structures import random_init
model = fan_unit(3, R=3.0, lam=0.25, single_group=False, load_per_node=-2200.0); fe = fk.FastFE(model, -2200.0)
T = 0.6 * fe.mass(np.full(3, 7)); tq = T - fe.link_mass; C0 = fe.evaluate(np.full(3, 3))[0]
allx = list(itertools.product(range(8), repeat=3)); CM = np.array([fe.evaluate(x)[:2] for x in allx]); ok = np.abs(CM[:, 1] / T - 1) <= 0.05
opt = CM[ok, 0].min(); out = dict(target=T, n=len(allx), n_band=int(ok.sum()), optimum=float(opt), x=allx[int(np.flatnonzero(ok)[CM[ok, 0].argmin()])], runs={})
for w in ub.WEIGHTS:
    for m in ub.SEARCH + ub.LOOPS:
        g = []
        for s in range(30):
            X = ub.search(m, fe, T, w, C0, s, random_init(s, 3)) if m in ub.SEARCH else ub.loop(m, fe, tq, w, s, random_init(s, 3))
            v = [fe.evaluate(x)[0] for x in X if abs(fe.evaluate(x)[1] / T - 1) <= 0.05]; g.append(min(v) / opt - 1 if v else np.inf)
        g = np.array(g); f = g[np.isfinite(g)]; out['runs'][f'{m}|{w:g}'] = dict(hits=int((g < 1e-6).sum()), in_band=len(f), mean_gap=float(100 * f.mean()) if len(f) else None)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'results', 'small.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'runs'})
for m in ub.SEARCH + ub.LOOPS: print('%-15s' % m, [(out['runs'][f'{m}|{w:g}']['hits'], out['runs'][f'{m}|{w:g}']['in_band'], out['runs'][f'{m}|{w:g}']['mean_gap'] and round(out['runs'][f'{m}|{w:g}']['mean_gap'], 1)) for w in ub.WEIGHTS])
