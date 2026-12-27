"""uniform_statistics.py -- statistics of the uniform sizing benchmark (results/<case>.json).

Matched mass: lowest compliance among the evaluated designs whose total mass lies within 5 percent
of the target. A seed that never reaches the band is recorded as a miss and ranked last (compliance
set to infinity) in the tests. The headline of a method uses its own best penalty weight, chosen by
the median over seeds, so every method is tuned the same way; the results at all weights are kept.
Paired methods: exact Wilcoxon signed-rank. Unpaired: Mann-Whitney (exact when there are no ties).
Holm adjustment over the comparisons of one table. Writes results/summary.json.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
U = os.path.join(ROOT, 'results'); CASES = ['square', 'hexagonal', 'bridge', 'dome', 'vault']; W = ['5', '20', '100', '1000']
SEARCH = ['ga20', 'ga8', 'local_search']; LOOPS = ['decode', 'decode_multi', 'single', 'single_reduced', 'block', 'exact', 'exact_kick']


def arm(d, m, w, n, tol=0.05):
    out = []
    for s in range(n):
        r = d['runs'][f'{m}|{w}|{s}']; C, M = np.array(r['C']), np.array(r['M']); ok = np.abs(M / d['target'] - 1) <= tol
        out.append(C[ok].min() if ok.any() else np.inf)
    return np.array(out)


def stats(v):
    f = v[np.isfinite(v)]; q = lambda p: float(np.quantile(v, p, method='inverted_cdf'))
    return dict(median=q(.5), q1=q(.25), q3=q(.75), mean=float(f.mean()) if len(f) else None, sd=float(f.std()) if len(f) else None,
                best=float(v.min()), worst=q(1), hit=int(len(f)), n=len(v))


def delta(a, b): return float(np.mean(np.sign(a[:, None] - b[None, :]))) if len(a) else None


def paired(a, b):
    fin = np.where(np.isfinite(a), a, 1e12) - np.where(np.isfinite(b), b, 1e12); fin = np.where(np.abs(fin) < 1e-6 * np.minimum(a, b), 0, fin)
    return 1.0 if not fin.any() else float(wilcoxon(fin, method='exact' if (fin != 0).all() and len(set(np.abs(fin))) == len(fin) else 'approx').pvalue)


def unpaired(a, b): return float(mannwhitneyu(np.where(np.isfinite(a), a, 1e12), np.where(np.isfinite(b), b, 1e12), alternative='two-sided').pvalue)


def holm(p):
    o = np.argsort(p); r = np.zeros(len(p)); m = 0
    for i, k in enumerate(o): m = max(m, (len(p) - i) * p[k]); r[k] = min(1, m)
    return r


def main():
    S = {}
    for c in CASES:
        path = os.path.join(U, c + '.json')
        if not os.path.exists(path): continue
        d = json.load(open(path)); n = len({k.split('|')[2] for k in d['runs'] if k.startswith('single_reduced|1000')}) if len(sys.argv) < 2 else int(sys.argv[1])
        A = {('random', '0'): arm(d, 'random', '0', n)}; A.update({(m, w): arm(d, m, w, n) for m in SEARCH + LOOPS for w in W})
        o = dict(n=n, target=d['target'], link_mass=d['link_mass'], arms={f'{m}|{w}': stats(v) for (m, w), v in A.items()})
        best = {m: min(W, key=lambda w: (np.quantile(A[m, w], .5, method='inverted_cdf'), np.mean(np.where(np.isfinite(A[m, w]), A[m, w], 1e9)))) for m in SEARCH + LOOPS}; best['random'] = '0'
        o['best_weight'] = best; o['tests'] = {}
        for ref in ('exact', 'exact_kick'):
            R = A[ref, best[ref]]; ms = [m for m in ['random'] + SEARCH + LOOPS if m != ref]
            p = [paired(R, A[m, best[m]]) if m in LOOPS else unpaired(R, A[m, best[m]]) for m in ms]
            o['tests'][ref] = {m: dict(p=a, p_holm=float(b), delta=delta(R, A[m, best[m]]), diff_pct=100 * (stats(R)['median'] / stats(A[m, best[m]])['median'] - 1)) for m, a, b in zip(ms, p, holm(p))}
        o['distinct'] = {f'{m}|{w}': float(np.median([len(set(d['runs'][f'{m}|{w}|{s}']['X'])) for s in range(n)])) for m in SEARCH + LOOPS for w in W}
        o['same_weight'] = {w: {m: dict(p=paired(A['block', w], A[m, w]), diff_pct=100 * (stats(A['block', w])['median'] / stats(A[m, w])['median'] - 1), wins=int((A['block', w] < A[m, w] * (1 - 1e-6)).sum()), ties=int((np.abs(np.where(np.isfinite(A['block', w]), A['block', w], 0) - np.where(np.isfinite(A[m, w]), A[m, w], 0)) <= 1e-6 * np.where(np.isfinite(A[m, w]), A[m, w], 1)).sum())) for m in ('decode', 'decode_multi', 'single', 'single_reduced', 'exact', 'exact_kick')} for w in W}
        L = ['decode', 'decode_multi', 'block', 'single', 'single_reduced']; o['gaps'] = {}
        for w in W:
            g = np.array([r for k, v in d['gaps'].items() if k.startswith(w + '|') for r in v])
            o['gaps'][w] = dict(n=len(g), **{m: dict(exact_pct=float(100 * np.mean(g[:, i] < 1e-9)), mean=float(g[:, i].mean()), median=float(np.median(g[:, i])), max=float(g[:, i].max())) for i, m in enumerate(L)})
        o['best_known'] = float(min(v.min() for v in A.values())); S[c] = o
        print(f"== {c}  n={n}  target {d['target']:.0f}  best known {o['best_known']:.1f}")
        for m in ['random'] + SEARCH + LOOPS:
            t = o['tests']['exact_kick'].get(m); print('  %-15s' % m, '  '.join('w%s %6.0f [%5.0f,%5.0f] %2d/%d u%2.0f' % (w, *(o['arms'][f'{m}|{w}'][k] for k in ('median', 'q1', 'q3', 'hit', 'n')), o['distinct'].get(f'{m}|{w}', 50)) for w in (W if m != 'random' else ['0'])), '' if t is None else ' kick vs it %+.1f%% pH %.1e d %+.2f' % (t['diff_pct'], t['p_holm'], t['delta']))
        print('  gaps', {w: {m: '%.0f%%/%.3g' % (o['gaps'][w][m]['exact_pct'], o['gaps'][w][m]['mean']) for m in L} for w in W})
    json.dump(S, open(os.path.join(U, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__': main()
