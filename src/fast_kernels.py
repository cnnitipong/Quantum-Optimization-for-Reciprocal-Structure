"""fast_kernels.py -- compiled kernels for the uniform sizing benchmark.

FastFE solves the same frame model as frame3d.py (same elements, axes, supports and
loads) with a LAPACK banded Cholesky factorisation in reverse Cuthill-McKee order.
The samplers work on the compact form of the sizing QUBO: linear rewards r[k,c], group
masses m[k,c], one target penalty and one one-hot penalty per group. All energies equal
those of the explicit QUBO matrix described in the paper (checked by test_solvers.py).
"""
import numpy as np
from numba import njit
from scipy.linalg import solveh_banded
from frame3d import local_stiffness, transformation_matrix
from model import LINK_SECTION, build_frame
from fastsolve import free_dof_permutation
from sections import CHS_CATALOG, N_SECTIONS, E_STEEL, G_STEEL

BIG = 1.0e6
PROPS = np.array([[s['A'], s['Iy'], s['J']] for s in CHS_CATALOG])
MPL = np.array([s['mass_per_len'] for s in CHS_CATALOG])


class FastFE:
    def __init__(self, model, load, link=None):
        LS = link or LINK_SECTION                                # connector section (robustness runs scale it)
        frm = build_frame(model, {k: CHS_CATALOG[0] for k in range(model.n_groups)}, load_per_node=load)
        perm, hb = free_dof_permutation(frm)
        self.n, self.hb, self.ndof = len(perm), hb, frm.ndof()
        pos = np.full(self.ndof, -1); pos[perm] = np.arange(self.n)
        self.perm = np.asarray(perm); self.F = frm.load_vector(); self.ng = model.n_groups
        idx, val, own, dofs, kg, Ls = [], [], [], [], [], []
        link_flat, link_val = [], []; nodes = np.array(model.nodes); self.link_mass = 0.0
        for e in model.elements:
            T, L = transformation_matrix(nodes[e['i']], nodes[e['j']])
            d = np.r_[e['i'] * 6 + np.arange(6), e['j'] * 6 + np.arange(6)]
            unit = [T.T @ local_stiffness(E_STEEL, G_STEEL, a, i, i, j, L) @ T
                    for a, i, j in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
            p = pos[d]; a, b = np.meshgrid(np.arange(12), np.arange(12), indexing='ij')
            ok = (p[a] >= 0) & (p[b] >= 0) & (p[a] <= p[b])
            flat = (hb + p[a][ok] - p[b][ok]) * self.n + p[b][ok]
            if e['kind'] == 'link':
                k = LS['A'] * unit[0] + LS['Iy'] * unit[1] + LS['J'] * unit[2]
                link_flat.append(flat); link_val.append(k[ok]); self.link_mass += LINK_SECTION['mass_per_len'] * L
            else:
                idx.append(flat); val.append(np.stack([u[ok] for u in unit])); own.append(np.full(ok.sum(), e['group']))
                dofs.append(d); kg.append(np.stack(unit)); Ls.append((e['group'], L))
        size = (hb + 1) * self.n; self.size = size
        self.base = np.bincount(np.concatenate(link_flat), np.concatenate(link_val), size)
        self.idx, self.val, self.own = np.concatenate(idx), np.concatenate(val, 1), np.concatenate(own)
        self.dofs, self.kg = np.array(dofs), np.array(kg)
        self.eg = np.array([g for g, _ in Ls]); self.glen = np.bincount(self.eg, [l for _, l in Ls], self.ng)
        self.m = self.glen[:, None] * MPL[None, :]; self.cache = {}; self.n_solved = 0

    def mass(self, x):
        return float(self.m[np.arange(self.ng), x].sum() + self.link_mass)

    def solve(self, x, F=None):
        c = PROPS[np.asarray(x)][self.own].T
        ab = (self.base + np.bincount(self.idx, (c * self.val).sum(0), self.size)).reshape(self.hb + 1, self.n)
        U = np.zeros(self.ndof); F = self.F if F is None else F
        U[self.perm] = solveh_banded(ab, F[self.perm], overwrite_ab=True, check_finite=False)
        return U

    def evaluate(self, x):
        """Compliance, total mass and frozen-field strain energies SE[k,c]; memoised."""
        key = tuple(int(v) for v in x)
        if key not in self.cache:
            U = self.solve(np.array(key)); u = U[self.dofs]
            e = 0.5 * np.einsum('ei,epij,ej->ep', u, self.kg, u)
            G = np.stack([np.bincount(self.eg, e[:, p], self.ng) for p in range(3)], 1)
            self.cache[key] = (float(self.F @ U), self.mass(np.array(key)), G @ PROPS.T); self.n_solved += 1
        return self.cache[key]


def build(SE, m, cur, target, w, move=2):
    """Compact QUBO: rewards with move-limit exclusion, quadratic mass weight, one-hot weight."""
    r = -SE / SE.max(); c = np.arange(SE.shape[1])[None, :]
    r = np.where(np.abs(c - np.asarray(cur)[:, None]) <= move, r, BIG)
    return r, w / target ** 2, 3.0 * (1.0 + w)


def qubo_matrix(r, m, target, a, woh):
    K, N = r.shape; mm = m.ravel(); Q = a * np.outer(mm, mm)
    Q += np.kron(np.eye(K), np.full((N, N), woh))
    np.fill_diagonal(Q, r.ravel() + a * (mm ** 2 - 2 * target * mm) - woh)
    return Q


def energy(r, m, target, a, x):
    k = np.arange(len(x)); return float(r[k, x].sum() + a * (m[k, x].sum() - target) ** 2)


@njit(cache=True)
def _block(r, m, target, a, T, reads, seed):
    np.random.seed(seed); K, N = r.shape; bestE = 1e300; best = np.zeros(K, np.int64); h = np.zeros(N); p = np.zeros(N)
    for _ in range(reads):
        x = np.array([np.random.randint(N) for _ in range(K)]); S = 0.0
        for k in range(K): S += m[k, x[k]]
        for t in T:
            for k in np.random.permutation(K):
                S0 = S - m[k, x[k]] - target; lo = 1e300
                for c in range(N):
                    h[c] = r[k, c] + a * (S0 + m[k, c]) ** 2
                hc = h[x[k]]; tot = 0.0
                for c in range(N):
                    p[c] = np.exp(min(0.0, max(-700.0, -(h[c] - hc) / t))); tot += p[c]
                u = np.random.random() * tot; s = 0.0; new = N - 1
                for c in range(N):
                    s += p[c]
                    if s > u: new = c; break
                S += m[k, new] - m[k, x[k]]; x[k] = new
        E = a * (S - target) ** 2
        for k in range(K): E += r[k, x[k]]
        if E < bestE: bestE = E; best[:] = x
    return best, bestE


@njit(cache=True)
def _single(r, m, g, K, target, a, woh, T, reads, seed):
    """Single-bit Metropolis on a flat list of bits: reward r, mass m, group g."""
    np.random.seed(seed); n = len(r); bestE = 1e300; best = np.zeros(n, np.int64)
    for _ in range(reads):
        x = np.random.randint(0, 2, n); S = 0.0; cnt = np.zeros(K, np.int64)
        for i in range(n):
            if x[i]: S += m[i]; cnt[g[i]] += 1
        for t in T:
            for i in np.random.permutation(n):
                s = 1 - 2 * x[i]; d = s * m[i]
                dE = s * r[i] + a * d * (2 * (S - target) + d) + woh * (2 * s * (cnt[g[i]] - 1) + 1)
                if dE <= 0 or np.random.random() < np.exp(max(-700.0, -dE / t)):
                    x[i] += s; S += d; cnt[g[i]] += s
        E = a * (S - target) ** 2
        for k in range(K): E += woh * (cnt[k] - 1) ** 2
        for i in range(n):
            if x[i]: E += r[i]
        if E < bestE: bestE = E; best[:] = x
    return best, bestE


def schedule(T0, sweeps, Tf=1e-3):
    return T0 * (Tf / T0) ** (np.arange(sweeps) / (sweeps - 1))


def block_sa(r, m, target, a, woh, seed, reads=25, sweeps=90):
    Q = np.abs(qubo_matrix(r, m, target, a, woh)); o = Q[np.triu_indices(len(Q), 1)]
    return _block(r, m, target, a, schedule(2 * np.percentile(o[o > 0], 95), sweeps), reads, seed)[0]


def single_sa(r, m, target, a, woh, seed, cur, reads=25, sweeps=90, reduced=False):
    """Single-flip annealer on the full QUBO, or on the QUBO without the excluded bits (reduced).
    The start temperature is the largest absolute row sum of the matrix actually annealed."""
    K, N = r.shape; keep = np.flatnonzero(r.ravel() < BIG / 2) if reduced else np.arange(K * N)
    Q = qubo_matrix(r, m, target, a, woh)[np.ix_(keep, keep)]
    b, _ = _single(r.ravel()[keep], m.ravel()[keep], keep // N, K, target, a, woh,
                   schedule(np.abs(Q).sum(1).max(), sweeps), reads, seed)
    x = np.zeros(K * N, np.int64); x[keep] = b; x = x.reshape(K, N)
    return np.where(x.any(1), x.argmax(1), cur)


@njit(cache=True)
def _descend(r, m, target, a, x, sweeps=60):
    K, N = r.shape; S = 0.0
    for k in range(K): S += m[k, x[k]]
    for _ in range(sweeps):
        ch = False
        for k in range(K):
            S0 = S - m[k, x[k]] - target; b = x[k]; e = r[k, b] + a * (S0 + m[k, b]) ** 2
            for c in range(N):
                v = r[k, c] + a * (S0 + m[k, c]) ** 2
                if v < e - 1e-15: e = v; b = c
            if b != x[k]: S += m[k, b] - m[k, x[k]]; x[k] = b; ch = True
        if not ch: break
    return x


def decode(r, m, target, a, cur):
    return _descend(r, m, target, a, np.array(cur, np.int64))


def decode_multi(r, m, target, a, cur, seed, starts=25):
    rng = np.random.default_rng(seed); best = decode(r, m, target, a, cur); e = energy(r, m, target, a, best)
    for _ in range(starts - 1):
        x = _descend(r, m, target, a, np.array([rng.choice(np.flatnonzero(v < BIG / 2)) for v in r], np.int64))
        v = energy(r, m, target, a, x)
        if v < e: best, e = x, v
    return best


def _half(r, m, ks):
    R, M, I = np.zeros(1), np.zeros(1), np.zeros((1, 0), np.int8)
    for k in ks:
        c = np.flatnonzero(r[k] < BIG / 2)
        R = (R[:, None] + r[k, c]).ravel(); M = (M[:, None] + m[k, c]).ravel()
        I = np.c_[np.repeat(I, len(c), 0), np.tile(c, len(I)).astype(np.int8)]
    return R, M, I


@njit(cache=True)
def _envelope(b, a0):
    """Lower envelope of lines a0 + b t; b sorted descending. Returns hull size, ids, break points."""
    n = len(b); h = np.zeros(n, np.int64); z = np.zeros(n); q = 0
    for i in range(n):
        if q and b[i] == b[h[q - 1]]:
            if a0[i] >= a0[h[q - 1]]: continue
            q -= 1
        while q:
            j = h[q - 1]; t = (a0[i] - a0[j]) / (b[j] - b[i])
            if q > 1 and t <= z[q - 1]: q -= 1
            else: break
        if q: j = h[q - 1]; z[q] = (a0[i] - a0[j]) / (b[j] - b[i])
        else: z[0] = -1e300
        h[q] = i; q += 1
    return h[:q], z[:q]


def exact(r, m, target, a):
    """Exact minimiser of the sizing QUBO over all one-hot designs in the window: meet in the
    middle, with the coupling through the total mass resolved by the lower envelope of lines."""
    K = len(r); A = list(range(K // 2)); B = list(range(K // 2, K))
    R1, M1, I1 = _half(r, m, A); R2, M2, I2 = _half(r, m, B)
    o = np.argsort(M2, kind='stable'); b = -2 * a * M2[o]; c0 = R2[o] + a * M2[o] ** 2
    h, z = _envelope(b, c0); t = target - M1; j = h[np.searchsorted(z, t, side='right') - 1]
    E = R1 + a * t ** 2 + c0[j] + b[j] * t; i = int(np.argmin(E))
    return np.r_[I1[i], I2[o[j[i]]]].astype(np.int64)
