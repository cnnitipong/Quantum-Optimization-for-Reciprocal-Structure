"""uniform_benchmark.py -- every sizing method at every mass-penalty weight under one protocol.

30 seeds, 50 finite-element evaluations per run, weights 5, 20, 100 and 1000. The mass target
is 60 percent of the mass with every group at the largest section; it refers to the total mass,
so the constant connector mass is taken off the target of the member-mass QUBO. The loops and
the local search share one random start per seed; the genetic algorithms and random search draw
their own populations. 'exact_kick' is the exact minimiser with a random change of two groups whenever
the next design has already been analysed; it separates exploration from solution quality. An evaluation of a design already analysed still counts against the budget.
Usage: python3 uniform_benchmark.py <square|hexagonal|bridge|dome|vault> [first_seed last_seed]   (resumable; one part file per range)
       python3 uniform_benchmark.py merge
"""
import os, sys, json, time, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk
from structures import make_case, random_init
from genetic import genetic_algorithm

WEIGHTS, N_FE, NSEC = (5., 20., 100., 1000.), 50, 8
LOOPS = ('exact', 'decode', 'decode_multi', 'block', 'single', 'single_reduced', 'exact_kick')
SEARCH = ('local_search', 'ga8', 'ga20')


def solve_step(meth, fe, r, a, woh, tq, cur, seed):
    if meth.startswith('exact'): return fk.exact(r, fe.m, tq, a)
    if meth == 'decode': return fk.decode(r, fe.m, tq, a, cur)
    if meth == 'decode_multi': return fk.decode_multi(r, fe.m, tq, a, cur, seed)
    if meth == 'block': return fk.block_sa(r, fe.m, tq, a, woh, seed)
    return fk.single_sa(r, fe.m, tq, a, woh, seed, cur, reduced=meth == 'single_reduced')


MEMO = {}


def loop(meth, fe, tq, w, seed, x0, move=None):
    """One sizing run of N_FE analyses; returns every analysed design. move = largest section change per step (default 2)."""
    x, X, seen, rng = np.array(x0), [], set(), np.random.default_rng(seed + 77); kick = meth.endswith('_kick'); base = meth[:-5] if kick else meth
    for it in range(N_FE):
        if kick:                                                      # a design already analysed is perturbed before the next analysis
            while tuple(int(v) for v in x) in seen:
                x = np.array(x)
                for k in rng.choice(fe.ng, min(2, fe.ng), replace=False): x[k] = int(np.clip(x[k] + rng.choice([-2, -1, 1, 2]), 0, NSEC - 1))
            seen.add(tuple(int(v) for v in x))
        X.append([int(v) for v in x]); key = (meth, w, move, tuple(X[-1]))
        if meth in ('exact', 'decode') and key in MEMO: x = MEMO[key]; continue
        r, a, woh = fk.build(fe.evaluate(x)[2], fe.m, x, tq, w, *(() if move is None else (move,)))
        x = solve_step(base, fe, r, a, woh, tq, x, seed * 10000 + it)
        if meth in ('exact', 'decode'): MEMO[key] = x
    return X


def search(meth, fe, target, w, C0, seed, x0):
    X, fmax = [], N_FE

    def f(x):
        X.append([int(v) for v in x]); C, M, _ = fe.evaluate(x); return C / C0 + w * (M / target - 1) ** 2
    if meth.startswith('ga'):
        genetic_algorithm(f, [NSEC] * fe.ng, n_evals=N_FE, pop_size=int(meth[2:]), seed=seed); return X
    rng = np.random.default_rng(seed + 991); cur = list(x0); fc = f(cur)
    while len(X) < fmax:
        better = False; moves = [(k, d) for k in range(fe.ng) for d in (-1, 1)]; rng.shuffle(moves)
        for k, d in moves:
            if len(X) >= fmax: break
            if not 0 <= cur[k] + d < NSEC: continue
            t = list(cur); t[k] += d; ft = f(t)
            if ft < fc - 1e-12: cur, fc, better = t, ft, True; break
        if not better and len(X) < fmax:
            t = list(cur)
            for k in rng.choice(fe.ng, 2, replace=False): t[k] = int(np.clip(t[k] + rng.choice([-2, -1, 1, 2]), 0, NSEC - 1))
            ft = f(t)
            if ft < fc: cur, fc = t, ft
    return X


def gaps(fe, tq, w, X):
    """Energy above the exact minimum for every sampler on the QUBOs met along one exact trajectory."""
    out, seen = [], set()
    for it, x in enumerate(X):
        if tuple(x) in seen: continue
        seen.add(tuple(x)); r, a, woh = fk.build(fe.evaluate(x)[2], fe.m, x, tq, w); e = lambda y: fk.energy(r, fe.m, tq, a, y)
        e0 = e(fk.exact(r, fe.m, tq, a))
        out.append([e(solve_step(m, fe, r, a, woh, tq, np.array(x), 7919 * it + 1)) - e0 for m in LOOPS[1:6]])
    return out


def save(obj, path):
    """Atomic write; retries while another program (file synchronisation) holds the file."""
    json.dump(obj, open(path + '.tmp', 'w'))
    for q in range(40):
        try: os.replace(path + '.tmp', path); return
        except PermissionError: time.sleep(0.25)
    raise PermissionError(path)


def merge():
    U = os.path.join(ROOT, 'results')
    for c in ('square', 'hexagonal', 'bridge', 'dome', 'vault'):
        P = sorted(glob.glob(os.path.join(U, 'parts', c + '_*.json')), key=lambda q: int(q.rsplit('_', 1)[1][:-5])); D = [json.load(open(q)) for q in P]
        if not D: continue
        o = D[0]
        for d in D[1:]: o['runs'].update(d['runs']); o['gaps'].update(d['gaps'])
        save(o, os.path.join(U, c + '.json')); print(c, len(o['runs']), 'runs of', 30 * 41)


def main(case, first, last):
    model, load = make_case(case); fe = fk.FastFE(model, load); target = 0.6 * fe.mass(np.full(fe.ng, 7)); tq = target - fe.link_mass
    C0 = fe.evaluate(np.full(fe.ng, 3))[0]; out = os.path.join(ROOT, 'results', 'parts'); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'{case}_{first}.json')
    res = json.load(open(path)) if os.path.exists(path) else dict(case=case, target=target, link_mass=fe.link_mass, C0=C0, load=load,
        n_groups=fe.ng, budget=N_FE, runs={}, gaps={})
    t0 = time.time()

    def put(key, X):
        e = [fe.evaluate(x) for x in X]
        res['runs'][key] = dict(C=[float('%.8g' % v[0]) for v in e], M=[float('%.8g' % v[1]) for v in e], X=[''.join(map(str, x)) for x in X])
    for s in range(first, last):
        x0 = random_init(s, fe.ng); rng = np.random.default_rng(s + 5000)
        if f'random|0|{s}' not in res['runs']: put(f'random|0|{s}', [[int(v) for v in rng.integers(0, NSEC, fe.ng)] for _ in range(N_FE)])
        for w in WEIGHTS:
            for m in SEARCH + LOOPS:
                key = f'{m}|{w:g}|{s}'
                if key not in res['runs']:
                    t = time.time(); put(key, search(m, fe, target, w, C0, s, x0) if m in SEARCH else loop(m, fe, tq, w, s, x0))
                    res['runs'][key]['t'] = round(time.time() - t, 3)
            if s < 10 and f'{w:g}|{s}' not in res['gaps']:
                res['gaps'][f'{w:g}|{s}'] = gaps(fe, tq, w, [[int(c) for c in x] for x in res['runs'][f'exact|{w:g}|{s}']['X']])
        save(res, path)
        print(case, 'seed', s, '%.0f s' % (time.time() - t0), 'FE solves', fe.n_solved, flush=True)
    print('ALL DONE', case)


if __name__ == '__main__':
    merge() if sys.argv[1] == 'merge' else main(sys.argv[1], *(map(int, sys.argv[2:4]) if len(sys.argv) > 3 else (0, 30)))
