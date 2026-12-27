"""reference_designs.py -- strong reference design per geometry for the matched-mass problem.

Starts from the ten best distinct in-band designs found by any method of the uniform benchmark
and from the near-uniform designs of uniform_design.py, and applies a pairwise-exchange descent on the real compliance: every change of one group and
every simultaneous change of two groups by up to two catalogue steps that stays within 5 percent
of the mass target is evaluated, and the best is taken until none improves. The result is a local
optimum with respect to all one- and two-group exchanges, not a proven global optimum.
Usage: python3 reference_designs.py <case>
"""
import os, sys, json, time, itertools
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk
from structures import make_case
U = os.path.join(ROOT, 'results')


def descend(fe, x, target, log):
    x = tuple(x); c = fe.evaluate(x)[0]
    while True:
        # rank all candidate moves by the frozen-field estimate, evaluate the promising ones first, all of them at the end
        SE = fe.evaluate(x)[2]; K = fe.ng; cand = []
        for ks in list(itertools.combinations(range(K), 1)) + list(itertools.combinations(range(K), 2)):
            for d in itertools.product((-2, -1, 1, 2), repeat=len(ks)):
                y = list(x)
                for k, s in zip(ks, d): y[k] += s
                if min(y) < 0 or max(y) > 7 or abs(fe.mass(np.array(y)) / target - 1) > 0.05: continue
                cand.append((-sum(SE[k, y[k]] - SE[k, x[k]] for k in ks), tuple(y)))
        cand.sort(); n0, better = fe.n_solved, None
        for q, (_, y) in enumerate(cand):
            v = fe.evaluate(y)[0]
            if v < c * (1 - 1e-9) and (better is None or v < better[0]): better = (v, y)
            if better and q >= 60: break                              # first block with an improvement: take its best
        log.append((c, len(cand)))
        if better is None: return x, c
        c, x = better


def main(case):
    d = json.load(open(os.path.join(U, case + '.json'))); model, load = make_case(case); fe = fk.FastFE(model, load); T = d['target']; pool = {}; path = os.path.join(U, f'reference_{case}.json')
    for r in d['runs'].values():
        for C, M, x in zip(r['C'], r['M'], r['X']):
            if abs(M / T - 1) <= 0.05: pool[x] = C
    best = sorted(pool, key=pool.get)[:10]; near = json.load(open(os.path.join(U, 'uniform_design.json')))[case]
    for k in ('lower0', 'lower1', 'lower2'):
        if near[k]: x = ''.join(map(str, near[k]['x'])); pool.setdefault(x, near[k]['C']); best += [x] if x not in best else []
    old = json.load(open(path)) if os.path.exists(path) else {}; done = dict(zip(old.get('starts', best[:10]), old.get('all', []))); out = []
    for b in best:                                                    # finished searches are kept
        if b not in done: log = []; x, c = descend(fe, [int(v) for v in b], T, log); done[b] = [c, ''.join(map(str, x))]; print(case, b, round(pool[b], 2), '->', done[b], 'steps', len(log), 'solves', fe.n_solved, flush=True)
        out.append(done[b])
    c, x = min(map(tuple, out)); x = [int(v) for v in x]; k = [o[0] for o in out].index(c)
    res = dict(case=case, C=c, x=x, mass=fe.evaluate(x)[1], start_best=pool[best[0]], n_starts=len(best), n_same=int(sum(abs(o[0] / c - 1) < 1e-6 for o in out)), best_start=best[k], from_uniform=k >= 10, starts=best, all=out)
    json.dump(res, open(path, 'w'), indent=1); print('DONE', case, res['C'], res['mass'], res['n_same'], 'best start', best[k], 'near-uniform' if k >= 10 else 'benchmark')


if __name__ == '__main__': main(sys.argv[1])
