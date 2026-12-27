"""engineering_checks.py -- checks of the reference design of every geometry that the sizing QUBO does not contain.

checks <case>  self-weight, full and half-span live load: deflection, S355 elastic utilisation, forces in the
               bearing connectors, member (Euler) and frame (eigenvalue) buckling
bridge2        two-load-case sizing of the bridge (30 seeds, exact QUBO minimiser and one-start decode, 25
               iterations = 50 solves), and sweeps of connector stiffness and engagement ratio
Output: results/eng_<case>.json, results/eng_bridge2.json
"""
import os, sys, json, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, fast_kernels as fk
from model import build_frame, model_mass, LINK_SECTION
from structures import make_case, random_init
from sections import CHS_CATALOG, E_STEEL
from fastsolve import fast_solve
from buckling import critical_factor
G, FY = 9.81, 355e6; U = os.path.join(ROOT, 'results')
SPAN = dict(square=10.0, hexagonal=11.0, bridge=20.0, dome=18.5, vault=14.0)
COMB = [('live', False, 'full'), ('sw_live', True, 'full'), ('sw_half', True, 'half')]


def frame(model, x, load, sw, live, link=None):
    gs = {k: CHS_CATALOG[int(x[k])] for k in range(model.n_groups)}; f = build_frame(model, gs, link_section=link, load_per_node=0.0); P = np.array(model.nodes)
    if sw:
        for e in model.elements:
            sp = LINK_SECTION if e['kind'] == 'link' else gs[e['group']]; w = -sp['mass_per_len'] * np.linalg.norm(P[e['j']] - P[e['i']]) * G / 2
            f.add_load(e['i'], fz=w); f.add_load(e['j'], fz=w)
    mid = 0.5 * (P[:, 0].min() + P[:, 0].max())
    for n in model.load_idx:
        if live == 'full' or P[n, 0] < mid: f.add_load(n, fz=load)
    fast_solve(f); return f


def member_lengths(model):
    """Distance between the two outermost end points of every physical member; element -> member length."""
    P = np.array(model.nodes); ids = {}
    for k, e in enumerate(model.elements):
        if e['kind'] == 'beam': ids.setdefault(e['member_id'], []).append(k)
    L = np.zeros(len(model.elements))
    for v in ids.values():
        q = P[[model.elements[k][s] for k in v for s in 'ij']]; L[v] = np.linalg.norm(q[:, None] - q[None], axis=2).max()
    return L


def quantities(model, x, f, case):
    Lm = member_lengths(model); u = b = 0.0; N = []
    for k, e in enumerate(model.elements):
        q = f.element_end_forces_local(k)
        if e['kind'] == 'link': N.append(q[6]); continue
        s = CHS_CATALOG[int(x[e['group']])]; u = max(u, max(abs(q[i]) / s['A'] + np.hypot(q[i + 4], q[i + 5]) * s['D'] / 2 / s['Iy'] for i in (0, 6)) / FY)
        b = max(b, -q[6] * Lm[k] ** 2 / (np.pi ** 2 * E_STEEL * s['Iy']))
    N = np.array(N); lim = SPAN[case] / 250; d = f.max_abs_disp()
    return dict(C=f.compliance(), d_mm=1e3 * d, d_ratio=d / lim, util=u, euler=b, link_tension_share=float((N > 0).mean()), link_t_max_kN=float(N.max() / 1e3), link_c_max_kN=float(-N.min() / 1e3))


def checks(case):
    model, load = make_case(case); r = json.load(open(os.path.join(U, f'reference_{case}.json'))); x = r['x']; m = model_mass(model, {k: CHS_CATALOG[x[k]] for k in range(model.n_groups)})
    out = dict(x=x, mass=m, sw_over_live=m * G / (abs(load) * len(model.load_idx)))
    for key, sw, live in COMB:
        f = frame(model, x, load, sw, live); out[key] = quantities(model, x, f, case)
        if sw: out[key]['alpha_cr'] = float(critical_factor(f)[0]); out[key]['alpha_cr_coarse'] = float(critical_factor(f, nsub=1)[0])
        print(case, key, {k: round(v, 3) for k, v in out[key].items()}, flush=True)
    json.dump(out, open(os.path.join(U, f'eng_{case}.json'), 'w'), indent=1)


def bridge():
    from structures import davinci_bridge
    model, load = make_case('bridge'); half = copy.copy(model); X = np.array(model.nodes)[:, 0]; mid = 0.5 * (X.min() + X.max()); half.load_idx = [n for n in model.load_idx if X[n] < mid]
    a, b = fk.FastFE(model, load), fk.FastFE(half, load); K = a.ng; T = 0.6 * a.mass(np.full(K, 7)); tq = T - a.link_mass; out = dict(target=T, two={}, one={})
    post = lambda x: {k: quantities(model, x, frame(model, x, load, sw, live), 'bridge') for k, sw, live in COMB}
    for meth, w in (('exact', 20.), ('decode', 20.)):
        rows = []
        for s in range(30):
            x = np.array(random_init(s, K)); best = None
            for it in range(25):
                A, B = a.evaluate(x), b.evaluate(x)
                if abs(A[1] / T - 1) <= 0.05 and (best is None or A[0] + B[0] < best[0]): best = (A[0] + B[0], [int(v) for v in x])
                r, q, _ = fk.build(A[2] + B[2], a.m, x, tq, w); x = fk.exact(r, a.m, tq, q) if meth == 'exact' else fk.decode(r, a.m, tq, q, x)
            rows.append(best)
        ok = [r for r in rows if r]; med = sorted(ok)[len(ok) // 2]; bst = min(ok)
        P = [post(r[1]) for r in ok]
        out['two'][meth] = dict(hits=len(ok), sums=[r[0] for r in ok], d_ratio_half=[p['sw_half']['d_ratio'] for p in P], util_half=[p['sw_half']['util'] for p in P], best=bst, median=med[0])
        print(meth, len(ok), 'half d ratio %.2f [%.2f, %.2f]' % (np.median(out['two'][meth]['d_ratio_half']), min(out['two'][meth]['d_ratio_half']), max(out['two'][meth]['d_ratio_half'])), flush=True)
    ref = json.load(open(os.path.join(U, 'reference_bridge.json')))['x']; out['two']['best_design'] = post(out['two']['exact']['best'][1]); out['all_largest'] = post([7] * K)
    ls = lambda q: {k: (v * q if k != 'mass_per_len' else v) for k, v in LINK_SECTION.items()}; two = lambda m, x, lk: [f(frame(m, x, load, True, live, lk)) for live in ('half', 'full') for f in (lambda z: z.max_abs_disp() / 0.08, lambda z: float(critical_factor(z)[0]))]
    out['link'] = {f'{q:g}': [two(model, x, ls(q)) for x in (ref, [7] * K)] for q in (.1, .3, 1, 3, 10, 30, 100)}      # [d_half, a_half, d_full, a_full]
    out['lam'] = {}
    for lam in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        m = davinci_bridge(n_bays=24, span=20.0, width=6.0, lam=lam); m.meta['load_per_node'] = load; out['lam'][f'{lam:g}'] = [two(m, x, None) for x in (ref, [7] * K)] + [m.meta['ecc']]
    print(out['link'], out['lam']); json.dump(out, open(os.path.join(U, 'eng_bridge2.json'), 'w'), indent=1)


if __name__ == '__main__': bridge() if sys.argv[1] == 'bridge2' else checks(sys.argv[1])
