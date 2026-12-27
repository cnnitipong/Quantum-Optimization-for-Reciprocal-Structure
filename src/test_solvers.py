"""test_solvers.py -- self-test: fast frame solver against the dense one, exact minimiser against enumeration.

Usage: python3 src/test_solvers.py            (about one minute)
"""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fast_kernels as fk, nexorade
from model import build_frame, model_mass
from sections import CHS_CATALOG
from structures import make_case

rng = np.random.default_rng(1)
for case in ('square', 'hexagonal', 'bridge', 'dome', 'vault'):
    model, load = make_case(case); fe = fk.FastFE(model, load); x = rng.integers(0, 8, fe.ng); sec = {k: CHS_CATALOG[int(x[k])] for k in range(fe.ng)}
    f = build_frame(model, sec, load_per_node=load); f.solve(check_cond=False); C, M, SE = fe.evaluate(x); err = max(abs(C / f.compliance() - 1), abs(M / model_mass(model, sec) - 1)); assert err < 1e-8, err
    if case != 'bridge': q = nexorade.check(model); assert q['plan'] < 1e-4 and q['gap'] > .3, q
    target = .6 * fe.mass(np.full(fe.ng, 7)) - fe.link_mass
    for w in (5., 1000.):
        r, a, woh = fk.build(SE, fe.m, x, target, w); e = lambda y, n=fe.ng, t=target: fk.energy(r[:n], fe.m[:n], t, a, np.asarray(y)); best = e(fk.exact(r, fe.m, target, a))
        n = 6; t = target * fe.m[:n].sum() / fe.m.sum(); full = min(e(np.array(y), n, t) for y in itertools.product(*[np.flatnonzero(v < fk.BIG / 2) for v in r[:n]])); assert abs(full - e(fk.exact(r[:n], fe.m[:n], t, a), n, t)) < 1e-10
        for s in range(5):
            for y in (fk.decode(r, fe.m, target, a, x), fk.decode_multi(r, fe.m, target, a, x, s), fk.block_sa(r, fe.m, target, a, woh, s), fk.single_sa(r, fe.m, target, a, woh, s, x)): assert e(y) > best - 1e-9
    print(case, 'OK, largest relative difference of the frame solvers %.1e' % err)
