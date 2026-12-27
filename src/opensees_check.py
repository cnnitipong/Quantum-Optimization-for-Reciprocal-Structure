"""opensees_check.py -- independent checks of the frame solver and of the buckling factors in OpenSees.

linear     the fan and the five structures with the uniform mid-catalogue section under the nominal load, and the five
           reference designs plus the bridge under half-span load, rebuilt in OpenSees (elastic
           beam-column elements, same axes, supports and loads); relative differences of compliance,
           translations and element end forces
nonlinear  corotational load-deflection path of the reference designs under self-weight and live load
Output: results/opensees.json, results/opensees_nl.json
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, openseespy.opensees as ops
from frame3d import transformation_matrix
from engineering_checks import frame, SPAN, U
from structures import make_case
CASES = ('square', 'hexagonal', 'bridge', 'dome', 'vault')


def build(frm, transf):
    ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6); fx = {}
    for k, p in enumerate(frm.nodes): ops.node(k + 1, *[float(v) for v in p])
    for n, d in frm.fixed: fx.setdefault(n, [0] * 6)[d] = 1
    for n, f in fx.items(): ops.fix(n + 1, *f)
    for t, e in enumerate(frm.elements):
        T, _ = transformation_matrix(frm.nodes[e['i']], frm.nodes[e['j']], e.get('ref_vec')); ops.geomTransf(transf, t + 1, *[float(v) for v in T[2, :3]])
        ops.element('elasticBeamColumn', t + 1, e['i'] + 1, e['j'] + 1, e['A'], e['E'], e['G'], e['J'], e['Iy'], e['Iz'], t + 1)
    ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
    for n, v in frm.loads.items(): ops.load(n + 1, *[float(a) for a in v])
    ops.constraints('Plain'); ops.numberer('RCM'); ops.system('UmfPack')


def disp(frm): return np.array([ops.nodeDisp(k + 1) for k in range(len(frm.nodes))])


def linear(frm):
    build(frm, 'Linear'); ops.algorithm('Linear'); ops.integrator('LoadControl', 1.0); ops.analysis('Static'); assert ops.analyze(1) == 0
    Uo = disp(frm); nn = len(frm.nodes); F = np.asarray(frm.load_vector()).reshape(nn, 6); Uf = np.asarray(frm.U).reshape(nn, 6)
    q = np.array([ops.eleResponse(t + 1, 'localForce') for t in range(len(frm.elements))]); qf = np.array([frm.element_end_forces_local(t) for t in range(len(frm.elements))])
    return dict(dof=6 * nn, C=float((F * Uo).sum()), dC=float(abs((F * Uo).sum() / frm.compliance() - 1)), du=float(np.linalg.norm(Uo[:, :3] - Uf[:, :3]) / np.linalg.norm(Uf[:, :3])), df=float(np.abs(q - qf).max() / np.abs(qf).max()), dmax_mm=float(1e3 * np.linalg.norm(Uo[:, :3], axis=1).max())), Uo, q


def nonlinear(frm, top=3.0, step=0.1):
    """Load factor against peak translation until Newton fails with a step of 1/64 of the nominal one."""
    build(frm, 'Corotational'); ops.test('NormDispIncr', 1e-7, 40, 0); ops.algorithm('Newton'); ops.analysis('Static', '-noWarnings') if False else ops.integrator('LoadControl', step); ops.analysis('Static')
    path, lam, h = [(0.0, 0.0)], 0.0, step
    while lam < top - 1e-9 and h >= step / 64:
        ops.integrator('LoadControl', h)
        if ops.analyze(1) == 0: lam += h; path.append((lam, 1e3 * float(np.linalg.norm(disp(frm)[:, :3], axis=1).max())))
        else: h /= 2
        if path[-1][1] > 3000: break
    return path


def main(mode):
    ref = lambda c: json.load(open(os.path.join(U, f'reference_{c}.json')))['x']; out = {}
    if mode == 'linear':
        from structures import fan_unit
        M = {'fan': (fan_unit(4, R=3.0, lam=0.25), -2200.0), **{c: make_case(c) for c in CASES}}
        for n, (m, l) in M.items(): out['uniform ' + n] = linear(frame(m, [4] * m.n_groups, l, False, 'full'))[0]
        for c in CASES: m, l = make_case(c); out['reference ' + c] = linear(frame(m, ref(c), l, True, 'full'))[0]
        m, l = make_case('bridge'); out['reference bridge half'] = linear(frame(m, ref('bridge'), l, True, 'half'))[0]
        for k, v in out.items(): print(k, {a: float('%.3g' % b) for a, b in v.items()})
        json.dump(out, open(os.path.join(U, 'opensees.json'), 'w'), indent=1)
    else:
        path = os.path.join(U, 'opensees_nl.json'); out = json.load(open(path)) if os.path.exists(path) else {}
        for c in sys.argv[2:]:
            m, l = make_case(c)
            for live in ('full', 'half'): out[f'{c} {live}'] = p = nonlinear(frame(m, ref(c), l, True, live)); print(c, live, 'last factor %.3f' % p[-1][0], 'mm at 1.0:', [round(d, 1) for a, d in p if abs(a - 1) < 1e-6], 'end', round(p[-1][1]), flush=True)
        json.dump(out, open(path, 'w'))


if __name__ == '__main__': main(sys.argv[1])
