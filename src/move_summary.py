"""move_summary.py -- the comparison of the sizing loops at move limits of one, two and three sections.

Re-reads the stored designs of the benchmark, restart, uniform-start and move-limit studies (no new analyses). For every
limit and start each loop is taken at the weight with the lowest median, and all loops are compared with the exact loop,
the best loop and each other by the paired test, Holm-adjusted within a structure. The three mass rules are those of
mass_effect.py. Writes results/move_summary.json.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np
from uniform_statistics import paired, holm, LOOPS
U = os.path.join(ROOT, 'results'); W = ('5', '20', '100', '1000'); ALL = LOOPS + ['decode_kick', 'block_kick']; med = lambda v: float(np.quantile(v, .5, method='inverted_cdf'))
load = lambda *p: json.load(open(os.path.join(U, *p)))


def runs(c, limit, start):
    if limit == 2 and start == 'random': return {**load(c + '.json')['runs'], **load(f'restart_{c}.json')['runs']}
    if limit == 2: return load(f'start_{c}.json')['runs']
    R = {}
    for m in ALL:
        p = os.path.join(U, 'move', f'{c}_{limit}_{start}_{m}.json')
        if os.path.exists(p): R.update(json.load(open(p))['runs'])
    return R


def score(r, T, g, rule):
    C, q = np.array(r['C']), np.array(r['M']) / T; ok = np.abs(q - 1) <= .05 if rule != 'no excess' else (q >= .95) & (q <= 1 + 1e-9)
    return float(np.where(ok, C * (q ** g if rule == 'corrected' else 1), np.inf).min())


def main():
    out = {}; me = load('mass_effect.json')
    for c in ('square', 'hexagonal', 'dome', 'vault', 'bridge'):
        T, g, ref = load(c + '.json')['target'], me[c]['exponent'], load(f'reference_{c}.json')['C']; out[c] = {}
        for limit, start in ((1, 'random'), (2, 'random'), (3, 'random'), (1, 'uniform'), (2, 'uniform')):
            R = runs(c, limit, start); ms = [m for m in ALL if f'{m}|5|0' in R]; o = {}
            for rule in ('band', 'no excess', 'corrected'):
                B = {(m, w): np.array([score(R[f'{m}|{w}|{s}'], T, g, rule) for s in range(30) if f'{m}|{w}|{s}' in R]) for m in ms for w in W}
                bw = {m: min(W, key=lambda w: med(B[m, w])) for m in ms}; M = {m: med(B[m, bw[m]]) for m in ms}; z = dict(median=M, weight=bw, by_weight={m: [med(B[m, w]) for w in W] for m in ms}, best=min(M, key=M.get), distinct={m: float(np.median([len(set(R[f'{m}|{bw[m]}|{s}']['X'])) for s in range(30) if f'{m}|{bw[m]}|{s}' in R])) for m in ms} if rule == 'band' else None)
                if start == 'random':
                    z['tests'] = {}
                    for r0 in ('exact', 'exact_kick', 'decode_kick', z['best']):
                        if r0 in z['tests'] or r0 not in ms: continue
                        k = [m for m in ms if m != r0]; p = holm(np.array([paired(B[r0, bw[r0]], B[m, bw[m]]) for m in k])); z['tests'][r0] = {m: (100 * (M[r0] / M[m] - 1), float(q)) for m, q in zip(k, p)}
                o[rule] = z
            out[c][f'{limit}|{start}'] = o
            z = o['band']; print(f'{c:10s} limit {limit} {start:8s}', {m: (round(v, 1), f'{100 * (v / ref - 1):.1f}%', z['weight'][m]) for m, v in sorted(z['median'].items(), key=lambda t: t[1])})
    json.dump(out, open(os.path.join(U, 'move_summary.json'), 'w'), indent=1)


if __name__ == '__main__': main()
