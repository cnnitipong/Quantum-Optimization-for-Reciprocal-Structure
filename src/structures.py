"""structures.py -- the fan, the Da Vinci bridge, and the five structures of the study at engagement ratio 0.25."""
import itertools
import numpy as np
import nexorade
from model import RFModel
from sections import N_SECTIONS


def _local_basis(support_pts):
    """Best-fit-plane orthonormal basis (e1, e2, e3=normal) via SVD, and
    centroid. e3 is oriented to have a non-negative global-Z component
    where possible (falls back to +X) so the eccentricity offset is a
    consistent 'up'."""
    pts = np.asarray(support_pts, dtype=float)
    c = pts.mean(axis=0)
    q = pts - c
    if pts.shape[0] >= 3:
        _, _, Vt = np.linalg.svd(q, full_matrices=False)
        e1, e2, e3 = Vt[0], Vt[1], Vt[2]
    else:
        e1 = q[1] - q[0]
        e1 = e1 / np.linalg.norm(e1)
        tmp = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
        e3 = np.cross(e1, tmp)
        e3 = e3 / np.linalg.norm(e3)
        e2 = np.cross(e3, e1)
    if e3[2] < 0:
        e3 = -e3
        e2 = -e2
    # ensure right-handed
    if np.dot(np.cross(e1, e2), e3) < 0:
        e2 = -e2
    return c, e1, e2, e3


def pinwheel_fan(support_pts, lam, ecc, chirality=-1):
    """Build one n-beam mutually-supporting rotor from n support points.

    Returns a dict with LOCAL 0-based node list/elements:
      nodes: (M,3) array
      elements: list of (i, j, kind, beam_id)   kind in {'beam','link'}
      support_idx: list of n indices (S_k nodes)
      load_idx: list of n indices (X_k 'upper' engagement nodes)
      t_realized: list of n realised engagement fractions (for reporting)
      R_mean: mean support radius (characteristic fan size)
    """
    n = len(support_pts)
    assert n >= 3
    c, e1, e2, e3 = _local_basis(support_pts)
    S3 = np.asarray(support_pts, dtype=float)
    p2 = np.array([[(S3[k] - c) @ e1, (S3[k] - c) @ e2] for k in range(n)])

    R = np.linalg.norm(p2, axis=1)
    R_mean = R.mean()
    r_e = lam * R_mean
    theta = np.arctan2(p2[:, 1], p2[:, 0])
    alpha = np.arccos(np.clip(r_e / R, -1, 1))
    tpt_theta = theta - chirality * alpha
    T = r_e * np.stack([np.cos(tpt_theta), np.sin(tpt_theta)], axis=1)
    D = T - p2
    D = D / np.linalg.norm(D, axis=1, keepdims=True)

    def line_intersect(p_a, d_a, p_b, d_b):
        A = np.array([[d_a[0], -d_b[0]], [d_a[1], -d_b[1]]])
        rhs = p_b - p_a
        s, _ = np.linalg.solve(A, rhs)
        return p_a + s * d_a

    X = np.zeros((n, 2))
    for k in range(n):
        kp1 = (k + 1) % n
        X[k] = line_intersect(p2[k], D[k], p2[kp1], D[kp1])

    t_realized = []
    for k in range(n):
        kp1 = (k + 1) % n
        len_beam_kp1 = np.linalg.norm(X[kp1] - p2[kp1])
        len_to_conn = np.linalg.norm(X[k] - p2[kp1])
        t_realized.append(float(len_to_conn / max(len_beam_kp1, 1e-12)))

    def to3(pt2):
        return c + pt2[0] * e1 + pt2[1] * e2

    nodes = []
    elements = []
    support_idx = []
    load_idx = []

    # support nodes
    for k in range(n):
        nodes.append(to3(p2[k]))
        support_idx.append(len(nodes) - 1)

    # engagement node pairs (upper=tip of beam k, lower=interior of beam k+1)
    upper_idx = [None] * n
    lower_idx = [None] * n
    for k in range(n):
        base = to3(X[k])
        nodes.append(base + (ecc / 2.0) * e3)
        upper_idx[k] = len(nodes) - 1
        nodes.append(base - (ecc / 2.0) * e3)
        lower_idx[k] = len(nodes) - 1
        elements.append((upper_idx[k], lower_idx[k], 'link', None))

    # beam elements: beam k = S_k -> lower[k-1] -> upper[k]
    for k in range(n):
        km1 = (k - 1) % n
        elements.append((support_idx[k], lower_idx[km1], 'beam', k))
        elements.append((lower_idx[km1], upper_idx[k], 'beam', k))
        load_idx.append(upper_idx[k])

    return dict(nodes=nodes, elements=elements, support_idx=support_idx,
                load_idx=load_idx, t_realized=t_realized, R_mean=R_mean,
                n=n)


def fan_unit(n_beams, R, lam, ecc_ratio=0.06, single_group=True, load_per_node=-2200.0):
    """Fan of n beams with radius R: pinned outer ends, vertical load at every engagement point."""
    theta = np.linspace(0, 2 * np.pi, n_beams, endpoint=False)
    support_pts = [(R * np.cos(t), R * np.sin(t), 0.0) for t in theta]
    ecc = ecc_ratio * R
    fan = pinwheel_fan(support_pts, lam, ecc)

    model = RFModel()
    node_id_map = {}
    for k in range(n_beams):
        gi = model.add_node(support_pts[k])
        node_id_map[k] = gi
        model.support_idx.add(gi)

    def group_fn(beam_id):
        return 0 if single_group else beam_id

    local_to_global = model.merge_fan(fan, node_id_map, group_fn)
    # both elements of a beam carry the same member_id
    mid_counter = itertools.count(1)
    beam_elems_idx = [idx for idx, e in enumerate(model.elements) if e['kind'] == 'beam']
    for a_idx, b_idx in zip(beam_elems_idx[0::2], beam_elems_idx[1::2]):
        mid = next(mid_counter)
        model.elements[a_idx]['member_id'] = mid
        model.elements[b_idx]['member_id'] = mid

    model.n_groups = 1 if single_group else n_beams
    model.meta = dict(kind='fan_unit', n_beams=n_beams, R=R, lam=lam,
                       t_realized=fan['t_realized'], ecc=ecc,
                       load_per_node=load_per_node)
    return model


def davinci_bridge(n_bays=24, span=20.0, width=6.0, rise=None, lam=0.25,
                     ecc_ratio=0.10, load_per_node=-5500.0):
    """Da Vinci bridge with three rails of n_bays members each on a circular arch, interleaved with transverse rungs.

    Consecutive rail members end above and below the rung axis (offset ecc / 2) and are joined to it by connectors; ecc is
    proportional to the engagement ratio. Rungs span between neighbouring rails. Loads act at the rail nodes and at the
    mid-points of the rungs. Groups: 12 for the rails (rail x quarter of the span) and 4 for the rungs (parity x side).
    Supports: both ends of every rail.
    """
    if n_bays < 4:
        raise ValueError("davinci_bridge needs n_bays >= 4 for at least "
                          "one interior rung station")
    if rise is None:
        rise = 0.12 * span
    model = RFModel()
    bay = span / n_bays
    ecc = ecc_ratio * (lam / 0.25) * bay
    xs = np.linspace(0.0, span, n_bays + 1)
    a = span / 2.0
    Rc = (a ** 2 + rise ** 2) / (2 * rise)

    def z_of(x):
        dx = x - a
        val = max(Rc ** 2 - dx ** 2, 0.0)
        return rise - (Rc - np.sqrt(val))

    ys = [-width / 2.0, 0.0, width / 2.0]  # 3 rails: left, centre, right
    n_rails = len(ys)
    long_start = {}
    long_end = {}
    for si, y in enumerate(ys):
        for i in range(n_bays):
            x0, x1 = xs[i], xs[i + 1]
            if i == 0:
                n0 = model.add_node((x0, y, z_of(x0)))
                model.support_idx.add(n0)
            else:
                n0 = model.add_node((x0, y, z_of(x0) + ecc / 2.0))
                long_start[(si, i)] = n0
            if i == n_bays - 1:
                n1 = model.add_node((x1, y, z_of(x1)))
                model.support_idx.add(n1)
            else:
                n1 = model.add_node((x1, y, z_of(x1) - ecc / 2.0))
                long_end[(si, i)] = n1
            quarter = min(3, (i * 4) // n_bays)
            grp = si * 4 + quarter
            model.elements.append(dict(i=n0, j=n1, kind='beam', group=grp,
                                        member_id=('long', si, i)))

    for i in range(1, n_bays):
        x = xs[i]
        z = z_of(x)
        rail_nodes = [model.add_node((x, y, z)) for y in ys]
        parity = i % 2
        for node in rail_nodes:
            model.load_idx.append(node)
        for seg_idx in range(n_rails - 1):
            a_node = rail_nodes[seg_idx]
            b_node = rail_nodes[seg_idx + 1]
            ya, yb = ys[seg_idx], ys[seg_idx + 1]
            mid_node = model.add_node((x, 0.5 * (ya + yb), z))
            rung_grp = 12 + parity * 2 + seg_idx
            mid_id = ('rung', i, seg_idx)
            model.elements.append(dict(i=a_node, j=mid_node, kind='beam',
                                        group=rung_grp, member_id=mid_id))
            model.elements.append(dict(i=mid_node, j=b_node, kind='beam',
                                        group=rung_grp, member_id=mid_id))
            model.load_idx.append(mid_node)
        for si, node_side in enumerate(rail_nodes):
            incoming = long_end[(si, i - 1)]
            outgoing = long_start[(si, i)]
            model.elements.append(dict(i=node_side, j=incoming, kind='link', group=None))
            model.elements.append(dict(i=node_side, j=outgoing, kind='link', group=None))

    model.n_groups = 16
    model.meta = dict(kind='davinci_bridge', n_bays=n_bays, span=span, width=width, rise=rise, lam=lam, ecc=ecc, load_per_node=load_per_node)
    return model


def make_case(case, ecc=1.0):
    """The five structures, engagement ratio 0.25: 1 kN/m2 on the roofs, 5 kN/m2 on the bridge deck. ecc scales the bearing eccentricity."""
    if case == 'bridge':
        m = davinci_bridge(n_bays=24, span=20.0, width=6.0, lam=0.25, ecc_ratio=0.10 * ecc); m.meta['load_per_node'] = -5e3 * 20.0 * 6.0 / len(m.load_idx)
    else: m = dict(square=nexorade.square, hexagonal=nexorade.hexagonal, dome=nexorade.dome, vault=nexorade.vault)[case](ecc_ratio=0.07 * ecc)
    return m, m.meta['load_per_node']


def random_init(seed, n_groups):
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, N_SECTIONS)) for _ in range(n_groups)]
