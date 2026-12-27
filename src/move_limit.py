"""move_limit.py -- the sizing loops with a move limit of one or three sections instead of two.

Same protocol as uniform_benchmark.py: 30 seeds, 50 analyses, four penalty weights. The start is the random design of the
seed, or section 6 in every group ('uniform'). From the uniform start the exact minimiser and the descent are
deterministic and run once per weight.
Usage: python3 move_limit.py <case> <limit> <method> [uniform]   Output: results/move/<case>_<limit>_<start>_<method>.json
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub
from structures import make_case, random_init


def main(case, limit, m, start='random', seeds=30):
    model, load = make_case(case); fe = fk.FastFE(model, load); T = 0.6 * fe.mass(np.full(fe.ng, 7)); tq = T - fe.link_mass; ub.MEMO.clear(); build = fk.build
    fk.build = lambda SE, mm, cur, target, w: build(SE, mm, cur, target, w, limit); out = dict(target=T, limit=limit, start=start, runs={})
    try:
        for w in (5., 20., 100., 1000.):
            for s in range(1 if start == 'uniform' and m in ('exact', 'decode') else seeds):
                X = ub.loop(m, fe, tq, w, s, [6] * fe.ng if start == 'uniform' else random_init(s, fe.ng)); e = [fe.evaluate(x) for x in X]
                out['runs'][f'{m}|{w:g}|{s}'] = dict(C=[float('%.8g' % v[0]) for v in e], M=[float('%.8g' % v[1]) for v in e], X=[''.join(map(str, x)) for x in X])
    finally: fk.build = build
    p = os.path.join(ROOT, 'results', 'move'); os.makedirs(p, exist_ok=True); ub.save(out, os.path.join(p, f'{case}_{limit}_{start}_{m}.json')); print('DONE', case, limit, start, m, len(out['runs']), 'runs')


if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *sys.argv[4:5])
