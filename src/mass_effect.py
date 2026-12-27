"""mass_effect.py -- does the ranking of the methods depend on the mass used inside the 5 percent band?

Re-reads the stored designs of the benchmark (no new analyses) and judges every run by three rules: the band of the
benchmark (0.95 to 1.05 of the target), a band without excess mass (0.95 to 1.00), and the full band with the compliance
corrected to the target mass, C (M/T)^g, where g is the slope of log C against log M between the uniform designs with
sections 5 and 6. Writes results/mass_effect.json.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np
from uniform_statistics import paired, holm, LOOPS, SEARCH
U = os.path.join(ROOT, 'results'); W = ('5', '20', '100', '1000'); med = lambda v: float(np.quantile(v, .5, method='inverted_cdf')); out = {}
UD = json.load(open(os.path.join(U, 'uniform_design.json')))
KICK = ['decode_kick', 'block_kick']; ALL = LOOPS + KICK
for c in ('square', 'hexagonal', 'dome', 'vault', 'bridge'):
    d = json.load(open(os.path.join(U, c + '.json'))); d['runs'].update(json.load(open(os.path.join(U, f'restart_{c}.json')))['runs']); T = d['target']; R = json.load(open(os.path.join(U, f'reference_{c}.json'))); (m5, c5), (m6, c6) = UD[c]['uniform'][5:7]; g = float(-np.log(c6 / c5) / np.log(m6 / m5)); res = dict(exponent=g, reference_mass=R['mass'] / T, rules={})
    for rule in ('band', 'no excess', 'corrected'):
        B, MM = {}, {}
        for m in ALL + SEARCH:
            for w in W:
                b, mm = [], []
                for s in range(30):
                    r = d['runs'][f'{m}|{w}|{s}']; C, q = np.array(r['C']), np.array(r['M']) / T; ok = np.abs(q - 1) <= .05 if rule != 'no excess' else (q >= .95) & (q <= 1 + 1e-9); v = np.where(ok, C * (q ** g if rule == 'corrected' else 1), np.inf); i = int(v.argmin()); b.append(float(v[i])); mm.append(float(q[i]) if np.isfinite(v[i]) else np.nan)
                B[m, w], MM[m, w] = np.array(b), float(np.nanmedian(mm)) if np.isfinite(mm).any() else None
        best = {m: min(W, key=lambda w: med(B[m, w])) for m in ALL + SEARCH}; o = {}
        for r0 in ('exact', 'exact_kick', 'decode_kick'):
            ms = [m for m in (ALL if r0 == 'decode_kick' else LOOPS) if m != r0]; p = holm(np.array([paired(B[r0, best[r0]], B[m, best[m]]) for m in ms])); o[r0] = {m: (100 * (med(B[r0, best[r0]]) / med(B[m, best[m]]) - 1), float(q)) for m, q in zip(ms, p)}
        res['rules'][rule] = dict(median={m: med(B[m, best[m]]) for m in best}, weight=best, mass={m: MM[m, best[m]] for m in best}, tests=o)
    out[c] = res
    print('==', c, 'exponent %.2f' % g, 'reference mass %.3f' % res['reference_mass'])
    for rule, z in res['rules'].items(): print('  %-10s' % rule, {m: (round(v, 1), z['weight'][m], round(z['mass'][m], 3)) for m, v in z['median'].items() if m in ALL}, '\n      decode_kick vs', {m: (round(a, 1), '%.0e' % p) for m, (a, p) in z['tests']['decode_kick'].items()}, '\n      exact vs', {m: (round(a, 1), '%.0e' % p) for m, (a, p) in z['tests']['exact'].items()}, '\n      kick vs', {m: (round(a, 1), '%.0e' % p) for m, (a, p) in z['tests']['exact_kick'].items()})
json.dump(out, open(os.path.join(U, 'mass_effect.json'), 'w'), indent=1)
