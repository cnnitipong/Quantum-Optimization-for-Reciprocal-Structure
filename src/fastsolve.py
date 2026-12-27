"""fastsolve.py -- direct solution of a restrained frame by banded Cholesky factorisation.

The nodes are renumbered by the reverse Cuthill-McKee method, which makes the stiffness matrix narrowly banded, and the
factorisation runs on blocks as wide as the band. It is a direct solver of the same system as Frame3D.solve, without
approximation. fast_solve(frame) sets frame.U, frame.R and frame.K; a singular matrix raises LinAlgError.
"""
import numpy as np
from collections import deque

DOF_PER_NODE = 6


# --------------------------------------------------------------------------
# assembly (vectorised, numerically identical to Frame3D.assemble)
# --------------------------------------------------------------------------
def assemble_fast(frm):
    """Same dense K as Frame3D.assemble(), but scattering each element's
    12x12 global stiffness with one fancy-indexed += instead of a 144-step
    python double loop.  Also populates frm._elem_data exactly as
    Frame3D.assemble() does (needed by element_end_forces_local)."""
    from frame3d import transformation_matrix, local_stiffness
    n = frm.ndof()
    K = np.zeros((n, n))
    elem_data = []
    for e in frm.elements:
        ni, nj = frm.nodes[e['i']], frm.nodes[e['j']]
        T, L = transformation_matrix(ni, nj, e.get('ref_vec'))
        k_local = local_stiffness(e['E'], e['G'], e['A'], e['Iy'], e['Iz'], e['J'], L)
        k_global = T.T @ k_local @ T
        dofs = np.array([frm.gdof(e['i'], d) for d in range(6)]
                        + [frm.gdof(e['j'], d) for d in range(6)])
        K[np.ix_(dofs, dofs)] += k_global
        elem_data.append(dict(L=L, T=T, k_local=k_local, dofs=list(dofs)))
    frm._elem_data = elem_data
    return K


# --------------------------------------------------------------------------
# RCM node ordering
# --------------------------------------------------------------------------
def rcm_order(frm):
    """Reverse Cuthill-McKee node ordering of the element adjacency graph."""
    n = len(frm.nodes)
    adj = [set() for _ in range(n)]
    for e in frm.elements:
        adj[e['i']].add(e['j'])
        adj[e['j']].add(e['i'])
    adj = [sorted(a) for a in adj]
    deg = [len(a) for a in adj]
    seen = [False] * n
    order = []
    for start in sorted(range(n), key=lambda i: deg[i]):
        if seen[start]:
            continue
        seen[start] = True
        q = deque([start])
        while q:
            v = q.popleft()
            order.append(v)
            for w in sorted(adj[v], key=lambda x: deg[x]):
                if not seen[w]:
                    seen[w] = True
                    q.append(w)
    return order[::-1]


def free_dof_permutation(frm, order=None):
    """Return (perm, halfband): perm is the list of FREE global DOF indices
    in RCM order; halfband is the exact half-bandwidth of the permuted Kff
    implied by the element connectivity (max spread of any single element's
    free DOFs in permuted position space)."""
    if order is None:
        order = rcm_order(frm)
    fixed = set(frm.gdof(ni, d) for (ni, d) in frm.fixed.keys())
    perm = [DOF_PER_NODE * nd + d for nd in order for d in range(DOF_PER_NODE)
            if DOF_PER_NODE * nd + d not in fixed]
    pos = {g: k for k, g in enumerate(perm)}
    halfband = 0
    for e in frm.elements:
        ps = [pos[g] for g in
              ([DOF_PER_NODE * e['i'] + d for d in range(DOF_PER_NODE)]
               + [DOF_PER_NODE * e['j'] + d for d in range(DOF_PER_NODE)])
              if g in pos]
        if len(ps) > 1:
            halfband = max(halfband, max(ps) - min(ps))
    return perm, int(halfband)


# --------------------------------------------------------------------------
# blocked (block-tridiagonal) Cholesky solve
# --------------------------------------------------------------------------
def band_chol_solve(A, b, halfband, inplace=True):
    """Solve A x = b for symmetric positive definite, banded A (half-
    bandwidth `halfband`) by blocked Cholesky.  A is overwritten with its
    Cholesky blocks when inplace=True.  Exact direct solve."""
    n = A.shape[0]
    if n == 0:
        return np.zeros(0)
    s = max(int(halfband), 1)
    s = min(s, n)
    if not inplace:
        A = A.copy()
    nb = (n + s - 1) // s
    sl = [slice(I * s, min((I + 1) * s, n)) for I in range(nb)]

    # --- factorise: A = L L^T, L block-bidiagonal ---
    for I in range(nb):
        r = sl[I]
        if I > 0:
            p = sl[I - 1]
            Lsub = A[r, p]
            A[r, r] -= Lsub @ Lsub.T
        try:
            L = np.linalg.cholesky(A[r, r])
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"banded Cholesky failed on diagonal block {I} "
                f"(matrix not positive definite -- mechanism suspected): {exc}")
        A[r, r] = L
        if I + 1 < nb:
            q = sl[I + 1]
            A[q, r] = np.linalg.solve(L, A[q, r].T).T

    # --- forward substitution: L y = b ---
    y = np.array(b, dtype=float, copy=True)
    for I in range(nb):
        r = sl[I]
        if I > 0:
            p = sl[I - 1]
            y[r] -= A[r, p] @ y[p]
        y[r] = np.linalg.solve(A[r, r], y[r])

    # --- back substitution: L^T x = y ---
    x = y
    for I in range(nb - 1, -1, -1):
        r = sl[I]
        if I + 1 < nb:
            q = sl[I + 1]
            x[r] -= A[q, r].T @ x[q]
        x[r] = np.linalg.solve(A[r, r].T, x[r])
    return x


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------
def fast_solve(frm, want_reactions=True):
    """Drop-in replacement for Frame3D.solve(check_cond=False) using the
    RCM + blocked-banded-Cholesky path.  Sets frm.U, frm.R, frm.K."""
    K = assemble_fast(frm)
    F = frm.load_vector()
    n = frm.ndof()
    perm, halfband = free_dof_permutation(frm)
    if len(perm) == 0:
        U = np.zeros(n)
        R = K @ U - F
        frm.U, frm.R, frm.K = U, R, K
        return U, R
    idx = np.asarray(perm)
    Kp = K[np.ix_(idx, idx)]
    Fp = F[idx]
    Up = band_chol_solve(Kp, Fp, halfband, inplace=True)
    U = np.zeros(n)
    U[idx] = Up
    R = (K @ U - F) if want_reactions else np.zeros(n)
    frm.U, frm.R, frm.K = U, R, K
    return U, R
