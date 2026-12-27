"""model.py -- data structure of a reciprocal frame, bearing connector section, and assembly of the solvable frame."""
import numpy as np
from frame3d import Frame3D
from sections import E_STEEL, G_STEEL, RHO_STEEL


LINK_SECTION = dict(A=3e-3, Iy=3e-6, Iz=3e-6, J=6e-6, mass_per_len=RHO_STEEL * 3e-3)



class RFModel:
    def __init__(self):
        self.nodes = []       # list of (x,y,z)
        self.elements = []    # list of dict(i,j,kind,group)
        self.support_idx = set()
        self.load_idx = []
        self.meta = {}
        self.n_groups = 0

    def add_node(self, xyz):
        self.nodes.append(tuple(xyz))
        return len(self.nodes) - 1

    def merge_fan(self, fan, node_id_map, group_fn):
        """Merge a local pinwheel_fan() dict into this model.
        node_id_map: dict local_idx -> global_idx for the n support nodes
        (already registered); other (engagement/link) nodes are new.
        group_fn(local_beam_id) -> group id (int) for beam elements.
        """
        n = fan['n']
        local_to_global = {}
        for k in range(n):
            local_to_global[fan['support_idx'][k]] = node_id_map[k]
        # add remaining (engagement) nodes as new global nodes
        for li in range(len(fan['nodes'])):
            if li in local_to_global:
                continue
            gi = self.add_node(fan['nodes'][li])
            local_to_global[li] = gi
        for (i, j, kind, beam_id) in fan['elements']:
            gi, gj = local_to_global[i], local_to_global[j]
            grp = group_fn(beam_id) if kind == 'beam' else None
            self.elements.append(dict(i=gi, j=gj, kind=kind, group=grp))
        for li in fan['load_idx']:
            self.load_idx.append(local_to_global[li])
        return local_to_global


def build_frame(model: RFModel, group_section, link_section=None,
                 load_per_node=-1000.0, E=E_STEEL, G=G_STEEL):
    """Build a solvable Frame3D from an RFModel + a group->CHS-props map.

    group_section: dict group_id -> section-props dict (A, Iy, Iz, J)
    """
    if link_section is None:
        link_section = LINK_SECTION
    frm = Frame3D()
    for xyz in model.nodes:
        frm.add_node(*xyz)
    for e in model.elements:
        if e['kind'] == 'link':
            sp = link_section
        else:
            sp = group_section[e['group']]
        frm.add_element(e['i'], e['j'], E, G, sp['A'], sp['Iy'], sp['Iz'], sp['J'])
    for ni in model.support_idx: frm.fix(ni, dofs=(0, 1, 2))          # pins: translations fixed, rotations free
    for ni in model.load_idx:
        frm.add_load(ni, fz=load_per_node)
    return frm


def model_mass(model: RFModel, group_section, link_section=None):
    if link_section is None:
        link_section = LINK_SECTION
    nodes = np.array(model.nodes)
    total = 0.0
    for e in model.elements:
        L = np.linalg.norm(nodes[e['i']] - nodes[e['j']])
        if e['kind'] == 'link':
            m = link_section['mass_per_len']
        else:
            m = group_section[e['group']]['mass_per_len']
        total += m * L
    return total
