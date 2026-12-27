"""uniform_start.py -- the sizing loops started from the uniform design nearest above the mass target instead of a random design.

Same protocol as uniform_benchmark.py otherwise. The start is the lightest uniform design heavier than 95 percent of the
target, section 6 in all five structures. Exact minimiser and descent are deterministic, so one run each is made.
Usage: python3 uniform_start.py <case> [seeds]   Output: results/start_<case>.json
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub
from structures import make_case


def main(case, seeds=30):
    model, load = make_case(case); fe = fk.FastFE(model, load); T = 0.6 * fe.mass(np.full(fe.ng, 7)); tq = T - fe.link_mass; ub.MEMO.clear()
    s0 = next(s for s in range(8) if fe.mass(np.full(fe.ng, s)) / T >= .95); out = dict(target=T, start=s0, runs={})
    for m in ('exact', 'decode', 'exact_kick', 'block', 'single_reduced', 'decode_multi'):
        for w in (5., 20., 100., 1000.):
            for s in range(1 if m in ('exact', 'decode') else seeds):
                X = ub.loop(m, fe, tq, w, s, [s0] * fe.ng); e = [fe.evaluate(x) for x in X]
                out['runs'][f'{m}|{w:g}|{s}'] = dict(C=[float('%.8g' % v[0]) for v in e], M=[float('%.8g' % v[1]) for v in e], X=[''.join(map(str, x)) for x in X])
    p = os.path.join(ROOT, 'results'); os.makedirs(p, exist_ok=True); ub.save(out, os.path.join(p, f'start_{case}.json')); print('DONE', case, len(out['runs']), 'runs')


if __name__ == '__main__': main(sys.argv[1], *map(int, sys.argv[2:]))
