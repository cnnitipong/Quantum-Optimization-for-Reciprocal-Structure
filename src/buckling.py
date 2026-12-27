"""buckling.py -- linear (eigenvalue) buckling of a spatial frame: (K + mu Kg) phi = 0.

K and the consistent geometric stiffness Kg of the Euler-Bernoulli element are assembled sparse;
each beam element can be subdivided. The factor mu multiplies the whole load case.
Self test (python3 buckling.py): pinned and cantilever columns against Euler, and a portal frame
against the exact stability-function solution.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from frame3d import local_stiffness, transformation_matrix


def geometric(N, L):
    """12x12 consistent geometric stiffness for axial force N (tension positive), local axes of frame3d."""
    G = np.zeros((12, 12)); a, b, c, d = 6 / (5 * L), 1 / 10, 2 * L / 15, -L / 30
    for (v1, t1, v2, t2), s in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):
        i = [v1, t1, v2, t2]
        G[np.ix_(i, i)] += np.array([[a, s * b, -a, s * b], [s * b, c, -s * b, d], [-a, -s * b, a, -s * b], [s * b, d, -s * b, c]])
    return N * G


def critical_factor(frm, nsub=2, n_modes=1, subdivide=lambda e: True, return_mode=False):
    nodes = [np.array(p, float) for p in frm.nodes]; el = []
    for e in frm.elements:
        n = nsub if subdivide(e) else 1; ids = [e['i']]
        for q in range(1, n):
            nodes.append(nodes[e['i']] * (1 - q / n) + nodes[e['j']] * (q / n)); ids.append(len(nodes) - 1)
        ids.append(e['j']); el += [(a, b, e) for a, b in zip(ids[:-1], ids[1:])]
    nd = 6 * len(nodes); F = np.zeros(nd); F[:6 * len(frm.nodes)] = frm.load_vector()
    fixed = np.zeros(nd, bool); fixed[[6 * n + d for n, d in frm.fixed]] = True; fr = np.flatnonzero(~fixed)
    I, J, V, info = [], [], [], []
    for a, b, e in el:
        T, L = transformation_matrix(nodes[a], nodes[b], e.get('ref_vec')); kl = local_stiffness(e['E'], e['G'], e['A'], e['Iy'], e['Iz'], e['J'], L)
        d = np.r_[6 * a + np.arange(6), 6 * b + np.arange(6)]; I.append(np.repeat(d, 12)); J.append(np.tile(d, 12)); V.append((T.T @ kl @ T).ravel()); info.append((d, T, L, kl))
    I, J = np.concatenate(I), np.concatenate(J)
    K = sp.csc_matrix((np.concatenate(V), (I, J)), (nd, nd))[fr][:, fr]; lu = sl.splu(K); U = np.zeros(nd); U[fr] = lu.solve(F[fr])
    G = [(T.T @ geometric((kl @ T @ U[d])[6], L) @ T).ravel() for d, T, L, kl in info]
    Kg = sp.csc_matrix((np.concatenate(G), (I, J)), (nd, nd))[fr][:, fr]
    # K phi = mu (-Kg) phi: largest positive 1/mu of -Kg phi = (1/mu) K phi
    w, P = sl.eigsh(-Kg, k=n_modes, M=K, Minv=sl.LinearOperator(K.shape, lu.solve), which='LA'); o = np.argsort(-w); mu = 1 / w[o]
    if not return_mode: return mu
    Z = np.zeros((nd, n_modes)); Z[fr] = P[:, o]; return mu, Z[:6 * len(frm.nodes)].reshape(len(frm.nodes), 6, n_modes)


if __name__ == '__main__':
    from frame3d import Frame3D
    E, G, A, I, J = 210e9, 80.77e9, 2520e-6, 564e-8, 1128e-8
    def col(fix, n=4, L=3.0):
        f = Frame3D(); [f.add_node(0, 0, L * k / n) for k in range(n + 1)]; [f.add_element(k, k + 1, E, G, A, I, I, J) for k in range(n)]
        f.fix(0, fix[0]); f.fix(n, fix[1]) if fix[1] else None; f.add_load(n, fz=-1.0); return f
    pe = np.pi ** 2 * E * I / 9
    print('pinned  %.5f (1)' % (critical_factor(col(((0, 1, 2, 5), (0, 1))))[0] / pe), 'cantilever %.5f (0.25)' % (critical_factor(col(((0, 1, 2, 3, 4, 5), ())))[0] / pe))
    # fixed-base sway portal, equal members: kL tan(kL/2)... exact root of tan(kL) = -kL/6 between pi/2 and pi
    from scipy.optimize import brentq
    kl = brentq(lambda x: np.tan(x) + x / 6, np.pi / 2 + 1e-6, np.pi); f = Frame3D(); L = 4.0
    P = [(0, 0, 0), (0, 0, L), (L, 0, L), (L, 0, 0)]; [f.add_node(*p) for p in P]; [f.add_element(a, b, E, G, A * 1e3, I, I, J) for a, b in ((0, 1), (1, 2), (3, 2))]
    f.fix(0); f.fix(3); [f.fix(n, (1, 3, 5)) for n in (1, 2)]; f.add_load(1, fz=-1.0); f.add_load(2, fz=-1.0)
    print('portal  %.5f (1)' % (critical_factor(f, nsub=4)[0] / (kl ** 2 * E * I / L ** 2)))
