"""restart_study.py -- the restart rule of the exact loop added to the coordinate descent and to the block annealer.

Same protocol as uniform_benchmark.py: 30 seeds, 50 analyses, four penalty weights, lowest compliance within 5
percent of the mass target. Also times the exact minimiser on the binary problems of one loop.
Usage: python3 restart_study.py <case>   Output: results/restart_<case>.json
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub
from structures import make_case, random_init


def main(case, seeds=30):
    model, load = make_case(case); fe = fk.FastFE(model, load); T = 0.6 * fe.mass(np.full(fe.ng, 7)); tq = T - fe.link_mass; out = dict(target=T, best={}, distinct={}, runs={}); ub.MEMO.clear()
    for m in ('exact_kick', 'decode_kick', 'block_kick'):
        for w in (5., 20., 100., 1000.):
            best, dis = [], []
            for s in range(seeds):
                X = ub.loop(m, fe, tq, w, s, random_init(s, fe.ng)); c = [fe.evaluate(x)[0] for x in X if abs(fe.evaluate(x)[1] / T - 1) <= .05]; best.append(min(c) if c else None); dis.append(len({tuple(x) for x in X})); e = [fe.evaluate(x) for x in X]
                out['runs'][f'{m}|{w:g}|{s}'] = dict(C=[float('%.8g' % v[0]) for v in e], M=[float('%.8g' % v[1]) for v in e], X=[''.join(map(str, x)) for x in X])
            out['best'][f'{m}|{w:g}'] = best; out['distinct'][f'{m}|{w:g}'] = float(np.median(dis))
    q = [fk.build(fe.evaluate(x)[2], fe.m, x, tq, 20.) for x in ub.loop('exact_kick', fe, tq, 20., 0, random_init(0, fe.ng))]; r, a, _ = q[0]; fk.exact(r, fe.m, tq, a); t = time.perf_counter()
    for _ in range(5):
        for r, a, _w in q: fk.exact(r, fe.m, tq, a)
    out['exact_ms'] = 1e3 * (time.perf_counter() - t) / (5 * len(q)); y = [np.array(ub.random_init(s, fe.ng)) for s in range(40)]; t = time.perf_counter(); [fe.solve(x) for x in y]; out['fe_ms'] = 1e3 * (time.perf_counter() - t) / 40; p = os.path.join(ROOT, 'results'); os.makedirs(p, exist_ok=True)
    ub.save(out, os.path.join(p, f'restart_{case}.json')); print('DONE', case, '%.2f ms' % out['exact_ms'], {k: round(float(np.median([np.inf if b is None else b for b in v]))) for k, v in out['best'].items()})


if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if sys.argv[2:] and sys.argv[2].isdigit() else 30)
