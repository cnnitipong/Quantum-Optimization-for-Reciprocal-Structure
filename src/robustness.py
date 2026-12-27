"""robustness.py -- does the comparison of loops survive a change of the problem definition?

Variants of the uniform benchmark: connector stiffness times 0.1 and 10, mass target 45 and 75
percent of the largest-section mass, and bearing eccentricity times 0.5 and 1.5, all with a move limit of one section.
Methods: genetic algorithm (population 8, weight 5); descent and exact minimiser with and without restarts, block and
reduced single-flip annealer (weight 20). 30 seeds, 50 analyses, matched mass.
Usage: python3 robustness.py <case> <variant 0-5>   Output: results/sensitivity_<case>_<variant>.json.
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk, uniform_benchmark as ub
from structures import make_case, random_init
from model import LINK_SECTION
VAR = {'link x0.1': dict(link=.1), 'link x10': dict(link=10.), 'mass 45%': dict(frac=.45), 'mass 75%': dict(frac=.75), 'ecc x0.5': dict(ecc=.5), 'ecc x1.5': dict(ecc=1.5)}
METH = [('ga8', 5.), ('decode', 20.), ('block', 20.), ('single_reduced', 20.), ('exact', 20.), ('exact_kick', 20.), ('decode_kick', 20.)]


def main(case, part):
    path = os.path.join(ROOT, 'results', f'sensitivity_{case}_{part}.json'); out = json.load(open(path)) if os.path.exists(path) else {}
    model, load = make_case(case); build = fk.build
    for name, v in list(VAR.items())[part:part + 1]:
        if name in out: continue
        if 'ecc' in v: model, load = make_case(case, v['ecc'])
        q = v.get('link', 1.); ls = {k: (LINK_SECTION[k] * q if k != 'mass_per_len' else LINK_SECTION[k]) for k in LINK_SECTION}; fe = fk.FastFE(model, load, ls)
        T = v.get('frac', .6) * fe.mass(np.full(fe.ng, 7)); tq = T - fe.link_mass; C0 = fe.evaluate(np.full(fe.ng, 3))[0]; t = time.time(); ub.MEMO.clear()
        fk.build = lambda SE, m, cur, target, w, mv=1: build(SE, m, cur, target, w, mv); out[name] = {}
        for m, w in METH:
            best = []
            for s in range(30):
                x0 = random_init(s, fe.ng); X = ub.search(m, fe, T, w, C0, s, x0) if m in ub.SEARCH else ub.loop(m, fe, tq, w, s, x0)
                c = [fe.evaluate(x)[0] for x in X if abs(fe.evaluate(x)[1] / T - 1) <= .05]; best.append(min(c) if c else None)
            out[name][m] = best
        ub.save(out, path); print(case, name, {m: (round(float(np.quantile([1e9 if b is None else b for b in v], .5, method='inverted_cdf'))), sum(b is not None for b in v)) for m, v in out[name].items()}, '%.0f s' % (time.time() - t), flush=True)
    print('ALL DONE', case)


if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]))
