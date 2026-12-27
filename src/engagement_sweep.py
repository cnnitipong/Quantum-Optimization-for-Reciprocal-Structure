"""engagement_sweep.py -- stiffness against engagement ratio at equal mass, with the members sized at every ratio.

For ratios 0.08 to 0.36, and 0.25 as a check against the reference designs, the structure is sized by the exact minimiser
and the descent, both with restarts and a move limit of one section (weights 20 and 100, 10 seeds, 50 analyses each), for the SAME total mass target, 60 percent of the largest-section mass
at ratio 0.25. Reports the lowest compliance in the 5 percent band and that of a uniform section 4.
Usage: python3 engagement_sweep.py <case>
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub, nexorade
from structures import davinci_bridge2
from structures import make_case, random_init


def model(case, lam, load):
    if case == 'bridge': return davinci_bridge2(n_bays=24, span=20.0, width=6.0, lam=lam)
    return getattr(nexorade, case)(dict(dome=(lam,) * 4, vault=(lam,) * 6).get(case, lam))if case in ('dome', 'vault') else getattr(nexorade, case)(lam=lam)


if __name__ == '__main__':
    build = fk.build; fk.build = lambda SE, m, cur, target, w: build(SE, m, cur, target, w, 1); case = sys.argv[1]; m0, load = make_case(case); f0 = fk.FastFE(m0, load); T = 0.6 * f0.mass(np.full(f0.ng, 7)); out = dict(target=T, load=load, rows=[])
    for lam in (.08, .12, .16, .2, .24, .25, .28, .32, .36):
        fe = fk.FastFE(model(case, float(lam), load), load); ub.MEMO.clear(); best = (np.inf, None); every = []
        for w in (20., 100.):
            for meth in ('exact_kick', 'decode_kick'):
                for s in range(10):
                    v = [(fe.evaluate(x)[0], x) for x in ub.loop(meth, fe, T - fe.link_mass, w, s, random_init(s, fe.ng)) if abs(fe.evaluate(x)[1] / T - 1) <= .05]
                    if v: best = min(best, min(v)); every.append(min(v)[0])
        u = fe.evaluate(np.full(fe.ng, 4)); out['rows'].append(dict(lam=float(lam), C=best[0], x=best[1], mass=fe.evaluate(best[1])[1], C_uniform=u[0], M_uniform=u[1], median=float(np.median(every)))); print(case, out['rows'][-1], flush=True)
    p = os.path.join(ROOT, 'results'); os.makedirs(p, exist_ok=True); json.dump(out, open(os.path.join(p, f'sweep_{case}.json'), 'w'), indent=1)
