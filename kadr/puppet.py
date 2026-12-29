"""A picture bent by pins (After Effects: the Puppet tool) — the `puppet` layer: a cut-out photograph or drawing is
covered by a mesh, pins are stuck into it, and when a pin is led somewhere the picture follows like a sheet of rubber
that resists stretching: an arm waves, a head nods, a tail wags, a flag bends — from one still picture.

    - id: man
      type: puppet
      src: man.png                   a picture with transparency (the mesh covers what is not transparent)
      cutout: true                   …or a photograph whose cut-out was made by `kadr matte` (man.matte.png beside it)
      pins:                          at — where the pin is stuck, px of the picture;  to — where it is led (keys, a formula)
        hand: {at: [330, 250], to: {0: [330, 250], 1.2: [360, 150], ease: inOut}}
        head: {at: [210, 60], move: "=[14 * sin(2 * t), 0]"}      move — the same as a shift from its own place
        hip:  {at: [200, 420]}                                    neither: the pin holds its place
      mesh: 12                       the mesh's cell, px of the picture (by default chosen by the picture's size;
                                     smaller — smoother bends, slower)
    kadr puppet man.png -o look.jpg [--pins 330,250 210,60] [--mesh 12]
                                     the picture under a ruler with its mesh (and the pins tried): where to stick them
    kadr puppet photo.jpg --cutout --pose -o look.jpg
                                     a photograph of a person: macOS finds the joints (neck, shoulders, elbows,
                                     wrists, hips, knees, ankles) and the face (head, eyes, mouth, chin, crown); they
                                     are drawn and printed as pins ready for the document — lead the ones that move,
                                     the rest hold the body

What is far from every pin keeps its shape and turns as a whole with what leads it; parts that do not touch (a hand cut
out apart from the body) do not pull each other — a part without a pin stays where it is. The layer is a picture like
any other: position, scale, turn, effects, parents work on the whole of it; its size and anchor are the picture's own."""
import functools, math, os

import numpy as np
from PIL import Image

LAM = 1e4                                                    # how hard a pin holds, against 1 for a triangle keeping its shape


def _alpha(src, cutout):
    im = Image.open(src)
    if cutout:
        from .matte import out_path as beside
        return np.asarray(Image.open(beside(src)).convert('L').resize(im.size), np.float32) / 255
    if im.mode in ('RGBA', 'LA', 'PA') or 'transparency' in im.info:
        return np.asarray(im.convert('RGBA'), np.float32)[..., 3] / 255
    return np.ones((im.size[1], im.size[0]), np.float32)


def build_mesh(alpha, cell):
    """the picture's opaque part covered by a grid of cells (grown by one cell, so its soft edge is inside), each cut
    into two triangles → vertices (n, 2) picture px, triangles (m, 3), the grid's origin"""
    h, w = alpha.shape
    ny, nx = -(-h // cell), -(-w // cell)
    pad = np.zeros((ny * cell, nx * cell), np.float32)
    pad[:h, :w] = alpha
    occ = pad.reshape(ny, cell, nx, cell).max((1, 3)) > .02
    big = np.zeros((ny + 2, nx + 2), bool)                    # one cell of room on every side
    big[1:-1, 1:-1] = occ
    grown = big.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(big, dy, 0), dx, 1)
    rr, cc = np.nonzero(grown)
    ids = -np.ones((ny + 3, nx + 3), int)
    for r, c in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ids[rr + r, cc + c] = 0
    vr, vc = np.nonzero(ids == 0)
    ids[vr, vc] = np.arange(len(vr))
    V = np.stack([(vc - 1) * cell, (vr - 1) * cell], 1).astype(float)
    a, b, c_, d = ids[rr, cc], ids[rr, cc + 1], ids[rr + 1, cc], ids[rr + 1, cc + 1]
    even = (rr + cc) % 2 == 0                                  # the diagonal turns from cell to cell: no direction is favoured
    T = np.concatenate([np.stack([a, b, d], 1)[even], np.stack([a, d, c_], 1)[even], np.stack([a, b, c_], 1)[~even], np.stack([b, d, c_], 1)[~even]])
    return V, T, grown


def _bary(p, a, b, c):
    m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
    u, v = np.linalg.solve(m, np.asarray(p, float) - a)
    return 1 - u - v, u, v


class Puppet:
    """the mesh of one picture with its pins stuck: everything that does not change from frame to frame.

    Where the vertices go is found in two steps, each a set of linear equations with one answer (Igarashi, Moscovich,
    Hughes: As-Rigid-As-Possible Shape Manipulation, 2005) — so the picture follows the pins smoothly, a small move of
    a pin is a small move of everything. (The first version searched for the least stretched shape step by step, each
    vertex's surroundings turned and all put back together: that energy has several resting shapes, and from frame to
    frame the picture snapped from one to another — 44 px in one frame while the pin moved 9. Counted, not seen.)
      1. every triangle keeps its shape but may turn and change size: each vertex is written in the frame of the
         opposite edge and asked to stay there. The answer is linear in the pins' places: M1 @ pins.
      2. every triangle of the picture is laid, at its own size, over what step 1 made of it (the best turn), and the
         vertices are put where those triangles' edges want them."""

    def __init__(self, alpha, cell, pins):
        self.V, self.T, self.grown = build_mesh(alpha, cell)
        self.cell = cell
        V, T = self.V, self.T
        n, k = len(V), len(pins)
        self.at = np.asarray(pins, float).reshape(-1, 2)
        C = np.zeros((k, n))
        self.off = []                                          # pins stuck where there is no picture
        for i, p in enumerate(pins):
            for tri in T[self._near(p)]:
                w = _bary(p, *V[tri])
                if min(w) >= -1e-9:
                    C[i, tri] = w
                    break
            else:
                self.off.append(i)
        self.C = C
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        self.I, self.J = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])     # every edge, both ways (for the audit)
        self.E = V[self.I] - V[self.J]
        self.lone, self.act = [], np.zeros(0, int)
        if not n or not k:
            return
        # ---- the parts that do not touch each other: one without a pin stays, one with a single pin goes with it as it
        # is, one with two or more is bent (two pins are what fixes a part's turn and size in step 1)
        lab = np.arange(n)
        while True:
            m = lab.copy()
            np.minimum.at(m, self.I, lab[self.J])
            if (m == lab).all():
                break
            lab = m
        self.part = [-1 if i in self.off else int(lab[np.argmax(C[i])]) for i in range(k)]      # each pin's part
        self.lone = [(np.nonzero(lab == q)[0], self.part.index(q)) for q in set(self.part) if q >= 0 and self.part.count(q) == 1]
        bent = sorted(q for q in set(self.part) if q >= 0 and self.part.count(q) >= 2)
        self.act = np.nonzero(np.isin(lab, bent))[0]
        na = len(self.act)
        if not na:
            return
        idx = -np.ones(n, int)
        idx[self.act] = np.arange(na)
        Ta = idx[T[np.isin(lab[T[:, 0]], bent)]]
        Va = V[self.act]
        pins_in = [i for i in range(k) if self.part[i] in bent]
        Ca = np.zeros((k, na))
        Ca[pins_in] = C[pins_in][:, self.act]
        self.Ca = Ca
        # ---- step 1: unknowns x0, y0, x1, y1, …; for each corner of each triangle two equations with six numbers
        A1 = np.zeros((2 * na, 2 * na))
        for s in range(3):
            v0, v1, v2 = Ta[:, s], Ta[:, (s + 1) % 3], Ta[:, (s + 2) % 3]
            ed, d = Va[v1] - Va[v0], Va[v2] - Va[v0]
            l2 = (ed ** 2).sum(1)
            x, y = (d * ed).sum(1) / l2, (d[:, 0] * ed[:, 1] - d[:, 1] * ed[:, 0]) / l2    # v2 = v0 + x e + y R90(e), R90(e) = (e_y, −e_x)
            one, zero = np.ones(len(Ta)), np.zeros(len(Ta))
            cols = np.stack([2 * v0, 2 * v0 + 1, 2 * v1, 2 * v1 + 1, 2 * v2, 2 * v2 + 1], 1)
            for vals in (np.stack([x - 1, y, -x, -y, one, zero], 1),          # r_x = x2 − x0 − x (x1 − x0) − y (y1 − y0)
                         np.stack([-y, x - 1, y, -x, zero, one], 1)):         # r_y = y2 − y0 − x (y1 − y0) + y (x1 − x0)
                for a in range(6):
                    for b in range(6):
                        np.add.at(A1, (cols[:, a], cols[:, b]), vals[:, a] * vals[:, b])
        C2 = np.zeros((2 * k, 2 * na))
        C2[0::2, 0::2], C2[1::2, 1::2] = Ca, Ca
        self.M1 = np.linalg.solve(A1 + LAM * C2.T @ C2, LAM * C2.T)    # step 1 is M1 @ (the pins' places)
        # ---- step 2: the same matrix every frame — its inverse once
        A2 = np.zeros((na, na))
        self.ti, self.tj = np.concatenate([Ta[:, 0], Ta[:, 1], Ta[:, 2]]), np.concatenate([Ta[:, 1], Ta[:, 2], Ta[:, 0]])   # each triangle's three edges
        np.add.at(A2, (self.ti, self.ti), 1.0)
        np.add.at(A2, (self.tj, self.tj), 1.0)
        np.add.at(A2, (self.ti, self.tj), -1.0)
        np.add.at(A2, (self.tj, self.ti), -1.0)
        self.A2inv = np.linalg.inv(A2 + LAM * Ca.T @ Ca)
        self.Ta = Ta
        self.rd = Va[Ta] - Va[Ta].mean(1)[:, None]             # each triangle's corners from its middle
        self.re = Va[self.ti] - Va[self.tj]                    # each triangle edge as it is in the picture

    def _near(self, p):
        """the triangles that may hold the point: those whose box does"""
        tv = self.V[self.T]
        lo, hi = tv.min(1), tv.max(1)
        return np.nonzero((lo[:, 0] <= p[0]) & (hi[:, 0] >= p[0]) & (lo[:, 1] <= p[1]) & (hi[:, 1] >= p[1]))[0]

    def solve(self, to, step1=False):
        """where every vertex goes when the pins are led to `to` (k, 2)"""
        V = self.V
        to = np.asarray(to, float).reshape(-1, 2)
        P = V.copy()
        if len(to) == 0 or len(V) == 0 or np.abs(to - self.at).max() < 1e-9:
            return P
        for verts, pin in self.lone:
            P[verts] += to[pin] - self.at[pin]
        na = len(self.act)
        if not na:
            return P
        P1 = (self.M1 @ to.ravel()).reshape(-1, 2)
        if step1:
            P[self.act] = P1
            return P
        pt = P1[self.Ta]
        pd = pt - pt.mean(1)[:, None]                          # each triangle after step 1, from its middle
        th = np.arctan2((self.rd[..., 0] * pd[..., 1] - self.rd[..., 1] * pd[..., 0]).sum(1), (self.rd * pd).sum((1, 2)))   # its best turn
        c, s = np.tile(np.cos(th), 3), np.tile(np.sin(th), 3)
        f = np.stack([c * self.re[:, 0] - s * self.re[:, 1], s * self.re[:, 0] + c * self.re[:, 1]], 1)   # its edges at their own size, turned
        rhs = np.stack([np.bincount(self.ti, f[:, a], na) - np.bincount(self.tj, f[:, a], na) for a in (0, 1)], 1) + LAM * self.Ca.T @ to
        P[self.act] = self.A2inv @ rhs
        return P


_puppets = {}


def puppet_of(L):
    key = (L['src'], os.path.getmtime(L['src']), L['cutout'], L['mesh'], tuple(map(tuple, L['pin_at'])))
    hit = _puppets.get(key)
    if hit is None:
        if len(_puppets) > 32:
            _puppets.clear()
        hit = _puppets[key] = Puppet(_alpha(L['src'], L['cutout']), L['mesh'], L['pin_at'])
    return hit


def auto_cell(alpha):
    """a cell that gives about 900 cells over what is opaque (never under 6 px): bends stay smooth, the mesh is made in a second"""
    area = float((alpha > .02).sum())
    return int(max(6, round(math.sqrt(max(area, 1.0) / 900))))


IK_KEYS = {'id', 'pins', 'tip', 'bend', 'limits', 'target', 'space', 'weight', 'blend', 'hold', 'softness'}
HOLD_KEYS = {'in', 'out', 'blend', 'target', 'layer', 'at', 'anchor', 'offset', 'space'}
TARGET_KEYS = {'layer', 'at', 'anchor', 'offset', 'to', 'space'}


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _parse_ik_target(F, lid, raw_t, default_space, where):
    """Parse an IK goal: a layer id string, `{layer, at, anchor, offset}`, or a 2D point/keys/formula `{to, space}`."""
    if raw_t is None:
        return None
    if isinstance(raw_t, str) and not raw_t.startswith('='):
        tlid = raw_t.strip()
        F.__dict__.setdefault('_ik_targets', []).append((where, lid, tlid))
        return {'kind': 'layer', 'layer': tlid, 'at': None, 'anchor': None, 'offset': None}
    if isinstance(raw_t, dict) and 'layer' in raw_t:
        for k in raw_t:
            if k not in ('layer', 'at', 'anchor', 'offset'):
                F.issue('error', f'неизвестное поле «{k}» цели IK; есть layer, at, anchor, offset', where, k, {'layer', 'at', 'anchor', 'offset'})
        if 'at' in raw_t and 'anchor' in raw_t:
            F.issue('error', 'у цели IK укажите либо at (px слоя), либо anchor (доли 0..1)', where)
        tlid = str(raw_t['layer']).strip()
        F.__dict__.setdefault('_ik_targets', []).append((where, lid, tlid))
        p_at = F.prop(raw_t['at'], f'{where}.at', 2) if 'at' in raw_t else None
        p_an = F.prop(raw_t['anchor'], f'{where}.anchor', 2) if 'anchor' in raw_t else None
        p_of = F.prop(raw_t['offset'], f'{where}.offset', 2) if 'offset' in raw_t else None
        for pr in (p_at, p_an, p_of):
            if pr is not None:
                pr.film, pr.t_in = F, 0.0
        return {'kind': 'layer', 'layer': tlid, 'at': p_at, 'anchor': p_an, 'offset': p_of}
    if isinstance(raw_t, dict) and ('to' in raw_t or 'space' in raw_t):
        for k in raw_t:
            if k not in ('to', 'space'):
                F.issue('error', f'неизвестное поле «{k}» цели IK; есть to, space или layer', where, k, TARGET_KEYS)
        sp = str(raw_t.get('space', default_space))
        if sp not in ('layer', 'world'):
            F.issue('error', 'space у цели IK: layer (px картинки) или world (px кадра)', where)
            sp = default_space
        if 'to' not in raw_t:
            F.issue('error', 'у цели IK с полем space нужно поле to: [x, y]', where)
            return None
        pr = F.prop(raw_t['to'], f'{where}.to', 2)
        pr.film, pr.t_in = F, 0.0
        return {'kind': 'point', 'to': pr, 'space': sp}
    pr = F.prop(raw_t, where, 2)
    pr.film, pr.t_in = F, 0.0
    return {'kind': 'point', 'to': pr, 'space': default_space}


def _eval_ik_target(F, L, tg, t):
    """Evaluate parsed IK target `tg` at time `t` → (px, py) in puppet `L`'s picture coordinates."""
    from .render import layer_point_world, world_to_layer
    if tg['kind'] == 'layer':
        if F is None:
            return (0.0, 0.0)
        B = F._by_id.get(tg['layer'])
        if B is None:
            return (0.0, 0.0)
        at_v = tg['at'].at(t) if tg['at'] is not None else None
        an_v = tg['anchor'].at(t) if tg['anchor'] is not None else None
        of_v = tg['offset'].at(t) if tg['offset'] is not None else (0.0, 0.0)
        wx, wy = layer_point_world(F, B, t, at=at_v, anchor_uv=an_v, offset=of_v)
        return world_to_layer(F, L, t, wx, wy)
    pt = tg['to'].at(t)
    if tg['space'] == 'world' and F is not None:
        return world_to_layer(F, L, t, pt[0], pt[1])
    return (float(pt[0]), float(pt[1]))


def parse(F, L, lid, out):
    from . import avatar
    avatar.parse_takes(F, L, lid, out)
    raw_src = L.get('src')
    if not raw_src and out.get('takes'):
        src = out['takes'][0]['src']
    else:
        src = F.resolve(str(raw_src or ''))
    out['src'], out['cutout'] = src, bool(L.get('cutout', False))
    out['psize'], out['cell'], out['pin_at'], out['pins'], out['pin_names'], out['mesh'] = (100.0, 100.0), 16.0, [], [], [], 16
    out['ik'], out['pin_aux'], out['rigid'], out['limbs'], out['chains'] = [], {}, [], [], []
    if not os.path.isfile(src):
        F.issue('error', f"нет файла {L.get('src')}", lid)
        return
    try:
        if out['cutout']:
            from .matte import out_path as beside
            if not os.path.exists(beside(src)):
                F.issue('error', f'вырезки ещё нет: сначала kadr matte {L["src"]}', lid)
                out['cutout'] = False
        alpha = _alpha(src, out['cutout'])
    except (OSError, ValueError) as e:
        F.issue('error', f'{L.get("src")}: не читается как картинка ({e})', lid)
        return
    h, w = alpha.shape
    out['psize'] = (float(w), float(h))
    if not (alpha > .02).any():
        F.issue('error', 'картинка целиком прозрачная: булавки ставить не во что', lid)
        return
    cell = L.get('mesh')
    if cell is None:
        cell = auto_cell(alpha)
    elif not (isinstance(cell, (int, float)) and 3 <= cell <= 200):
        F.issue('error', 'mesh: ячейка сетки, от 3 до 200 px картинки', lid)
        cell = auto_cell(alpha)
    out['mesh'] = int(round(cell))
    out['cell'] = float(out['mesh'])
    pins = L.get('pins') or {}
    has_avatar_only = bool(L.get('takes'))
    if (not isinstance(pins, dict) or not pins) and not has_avatar_only:
        F.issue('error', 'pins: {имя: {at: [x, y], to: … или move: …}, …} — хотя бы одна булавка', lid)
        return
    pin_idx = {}
    if not pins and has_avatar_only:
        ys, xs = np.nonzero(alpha > 0.2)
        cx0 = float(np.median(xs)) if len(xs) else w * 0.5
        cy0 = float(np.median(ys)) if len(ys) else h * 0.5
        pin_idx['_anchor'] = 0
        out['pin_at'].append((cx0, cy0))
        out['pins'].append((None, False))
        out['pin_names'].append('_anchor')
    for name, p in (pins.items() if isinstance(pins, dict) else ()):
        where = f'{lid}.pins.{name}'
        if not isinstance(p, dict) or not (isinstance(p.get('at'), (list, tuple)) and len(p['at']) == 2):
            F.issue('error', 'булавке нужно at: [x, y] — где она на картинке', where)
            continue
        for k in p:
            if k not in ('at', 'to', 'move'):
                F.issue('error', f'неизвестное «{k}»; у булавки есть at, to, move', where, k, {'at', 'to', 'move'})
        if 'to' in p and 'move' in p:
            F.issue('error', 'одно из двух: to (куда прийти) или move (на сколько сдвинуться)', where)
        at = (float(p['at'][0]), float(p['at'][1]))
        pr = F.prop(p['to'], f'{where}.to', 2) if 'to' in p else F.prop(p['move'], f'{where}.move', 2) if 'move' in p else None
        if pr is not None:
            pr.film, pr.t_in = F, 0.0
        pin_idx[str(name)] = len(out['pin_at'])
        out['pin_at'].append(at)
        out['pins'].append((pr, 'move' in p))
        out['pin_names'].append(str(name))
    if not out['pin_at']:
        return

    raw_ik = L.get('ik')
    if raw_ik is not None:
        entries = []
        if isinstance(raw_ik, dict):
            entries = [(str(cn), cs) for cn, cs in raw_ik.items()]
        elif isinstance(raw_ik, (list, tuple)):
            for idx_c, cs in enumerate(raw_ik):
                cname = str(cs.get('id', f'ik{idx_c}')) if isinstance(cs, dict) else f'ik{idx_c}'
                entries.append((cname, cs))
        else:
            F.issue('error', 'ik: нужен словарь {имя: {pins: [плечо, локоть, кисть], target: …}} или список таких цепочек', f'{lid}.ik')
        for cname, cs in entries:
            where = f'{lid}.ik.{cname}'
            if not isinstance(cs, dict):
                F.issue('error', 'цепочка IK должна быть словарём {pins: [плечо, локоть, кисть], target: …}', where)
                continue
            for k in cs:
                if k not in IK_KEYS:
                    F.issue('error', f'неизвестное поле «{k}» в цепочке IK', where, k, IK_KEYS)
            jp = cs.get('pins')
            if not (isinstance(jp, (list, tuple)) and len(jp) == 3):
                F.issue('error', 'pins в цепочке IK — список из трёх булавок: [плечо, локоть, кисть]', where)
                continue
            jnames = [str(x) for x in jp]
            if any(jn not in pin_idx for jn in jnames):
                for jn in jnames:
                    if jn not in pin_idx:
                        F.issue('error', f'в pins слоя нет булавки «{jn}»', where, jn, set(pin_idx))
                continue
            if len(set(jnames)) < 3:
                F.issue('error', 'три сустава цепочки IK (плечо, локоть, кисть) должны быть разными булавками', where)
                continue
            i_root, i_mid, i_end = (pin_idx[jn] for jn in jnames)
            i_tip, tip_aux = i_end, False
            if cs.get('tip') is not None:
                tp = cs['tip']
                if isinstance(tp, str):
                    if tp not in pin_idx:
                        F.issue('error', f'tip: в pins слоя нет булавки «{tp}»', where, tp, set(pin_idx))
                        continue
                    if pin_idx[tp] in (i_root, i_mid):
                        F.issue('error', 'tip не может совпадать с плечом или локтем цепочки IK', where)
                        continue
                    i_tip = pin_idx[tp]
                elif isinstance(tp, (list, tuple)) and len(tp) == 2:
                    try:
                        tat = (float(tp[0]), float(tp[1]))
                    except (TypeError, ValueError):
                        F.issue('error', 'tip: нужно имя булавки или координаты [x, y] на картинке', where)
                        continue
                    i_tip = len(out['pin_at'])
                    tip_aux = True
                    out['pin_aux'][i_tip] = cname
                    out['pin_at'].append(tat)
                    out['pins'].append((None, False))
                    out['pin_names'].append(f'{cname}.tip')
                else:
                    F.issue('error', 'tip: нужно имя булавки или координаты [x, y] на картинке', where)
                    continue
            S0, E0, W0, F0 = out['pin_at'][i_root], out['pin_at'][i_mid], out['pin_at'][i_end], out['pin_at'][i_tip]
            L1 = math.hypot(E0[0] - S0[0], E0[1] - S0[1])
            L2 = math.hypot(F0[0] - E0[0], F0[1] - E0[1])
            L2w = math.hypot(W0[0] - E0[0], W0[1] - E0[1])
            if L1 < 1e-3 or L2 < 1e-3 or L2w < 1e-3:
                F.issue('error', 'суставы цепочки IK стоят в одной точке: длины костей должны быть больше нуля', where)
                continue
            th1_0 = math.atan2(E0[1] - S0[1], E0[0] - S0[0])
            th2_0 = math.atan2(F0[1] - E0[1], F0[0] - E0[0])
            phi_0 = _wrap_pi(th2_0 - th1_0)
            e0x, e0y = (F0[0] - E0[0]) / L2, (F0[1] - E0[1]) / L2
            w_par = (W0[0] - E0[0]) * e0x + (W0[1] - E0[1]) * e0y
            w_perp = (W0[0] - E0[0]) * (-e0y) + (W0[1] - E0[1]) * e0x
            uw0x, uw0y = (W0[0] - E0[0]) / L2w, (W0[1] - E0[1]) / L2w
            f_par = (F0[0] - E0[0]) * uw0x + (F0[1] - E0[1]) * uw0y
            f_perp = (F0[0] - E0[0]) * (-uw0y) + (F0[1] - E0[1]) * uw0x

            bend_raw = cs.get('bend', 'auto')
            if bend_raw in ('cw', 'right', 1, '+1'):
                bend_sign = 1.0
            elif bend_raw in ('ccw', 'left', -1, '-1'):
                bend_sign = -1.0
            elif bend_raw == 'auto':
                cr = (F0[0] - S0[0]) * (E0[1] - S0[1]) - (F0[1] - S0[1]) * (E0[0] - S0[0])
                bend_sign = 1.0 if cr >= 0.0 else -1.0
            else:
                F.issue('error', f'bend «{bend_raw}»: нужно cw, ccw или auto', where)
                bend_sign = 1.0

            sh_lim, el_lim = None, None
            lims = cs.get('limits')
            if lims is not None:
                if not isinstance(lims, dict) or any(k not in ('shoulder', 'elbow') for k in lims):
                    F.issue('error', 'limits: нужен словарь {shoulder: [мин°, макс°], elbow: [мин°, макс°]}', f'{where}.limits')
                else:
                    for lk in ('shoulder', 'elbow'):
                        if lk in lims:
                            lv = lims[lk]
                            if not (isinstance(lv, (list, tuple)) and len(lv) == 2):
                                F.issue('error', f'limits.{lk}: нужно два угла в градусах [от, до] относительно исходной позы', f'{where}.limits')
                            else:
                                a_deg, b_deg = float(lv[0]), float(lv[1])
                                if a_deg > b_deg:
                                    F.issue('error', f'limits.{lk}: нижний предел ({a_deg:g}°) больше верхнего ({b_deg:g}°)', f'{where}.limits')
                                    a_deg, b_deg = b_deg, a_deg
                                pair = (math.radians(a_deg), math.radians(b_deg))
                                if lk == 'shoulder':
                                    sh_lim = pair
                                else:
                                    el_lim = pair

            sp_dflt = str(cs.get('space', 'layer'))
            if sp_dflt not in ('layer', 'world'):
                F.issue('error', 'space: layer (px картинки) или world (px кадра)', where)
                sp_dflt = 'layer'
            blend_dflt = max(0.0, float(cs.get('blend', 0.15)))
            softness = max(0.0, float(cs.get('softness', 0.0)))
            w_prop = F.prop(cs.get('weight', 1.0), f'{where}.weight')
            w_prop.film, w_prop.t_in = F, 0.0
            base_tg = _parse_ik_target(F, lid, cs.get('target'), sp_dflt, f'{where}.target') if 'target' in cs else None

            holds = []
            raw_hold = cs.get('hold')
            if raw_hold is not None:
                if isinstance(raw_hold, dict):
                    h_items = [raw_hold]
                elif isinstance(raw_hold, (list, tuple)) and len(raw_hold) == 2 and not isinstance(raw_hold[0], (list, tuple, dict)):
                    h_items = [raw_hold]
                elif isinstance(raw_hold, (list, tuple)):
                    h_items = list(raw_hold)
                else:
                    F.issue('error', 'hold: интервал [от, до], словарь {in, out, …} или список интервалов', f'{where}.hold')
                    h_items = []
                for hi_idx, hit in enumerate(h_items):
                    hw = f'{where}.hold[{hi_idx}]'
                    if isinstance(hit, (list, tuple)) and len(hit) == 2:
                        t_a, t_b = F.time(hit[0], hw), F.time(hit[1], hw)
                        if t_b < t_a:
                            F.issue('error', f'конец удержания ({t_b:.2f} с) раньше начала ({t_a:.2f} с)', hw)
                            t_a, t_b = t_b, t_a
                        holds.append({'in': t_a, 'out': t_b, 'blend': blend_dflt, 'target': base_tg, 'extra_offset': None})
                    elif isinstance(hit, dict):
                        for k in hit:
                            if k not in HOLD_KEYS:
                                F.issue('error', f'неизвестное поле «{k}» в hold; есть in, out, blend, layer, target, at, anchor, offset, space', hw, k, HOLD_KEYS)
                        if 'in' not in hit or 'out' not in hit:
                            F.issue('error', 'в словаре hold нужны поля in и out (интервал удержания контакта)', hw)
                            continue
                        t_a, t_b = F.time(hit['in'], hw), F.time(hit['out'], hw)
                        if t_b < t_a:
                            F.issue('error', f'конец удержания ({t_b:.2f} с) раньше начала ({t_a:.2f} с)', hw)
                            t_a, t_b = t_b, t_a
                        bl_i = max(0.0, float(hit.get('blend', blend_dflt)))
                        h_sp = str(hit.get('space', sp_dflt))
                        htg = base_tg
                        extra_off = None
                        if 'target' in hit:
                            htg = _parse_ik_target(F, lid, hit['target'], h_sp, hw)
                        elif 'layer' in hit:
                            sub_d = {k: hit[k] for k in ('layer', 'at', 'anchor', 'offset') if k in hit}
                            htg = _parse_ik_target(F, lid, sub_d, h_sp, hw)
                        elif any(k in hit for k in ('at', 'anchor', 'offset')) and base_tg and base_tg['kind'] == 'layer':
                            sub_d = {'layer': base_tg['layer']}
                            for k in ('at', 'anchor', 'offset'):
                                if k in hit:
                                    sub_d[k] = hit[k]
                            htg = _parse_ik_target(F, lid, sub_d, h_sp, hw)
                            if 'at' not in hit and 'anchor' not in hit:
                                htg['at'], htg['anchor'] = base_tg['at'], base_tg['anchor']
                        elif 'offset' in hit:
                            extra_off = F.prop(hit['offset'], f'{hw}.offset', 2)
                            extra_off.film, extra_off.t_in = F, 0.0
                        holds.append({'in': t_a, 'out': t_b, 'blend': bl_i, 'target': htg, 'extra_offset': extra_off})
                    else:
                        F.issue('error', 'элемент hold — пара [от, до] или словарь {in, out, …}', hw)

            if base_tg is None and (not holds or any(h_['target'] is None for h_ in holds)):
                F.issue('error', 'цепочке IK нужна цель target (слой или точка [x, y]) в самой цепочке или в каждом интервале hold', where)
                continue

            out['ik'].append({
                'name': cname, 'root': i_root, 'mid': i_mid, 'end': i_end, 'tip': i_tip, 'tip_aux': tip_aux,
                'L1': L1, 'L2': L2, 'L2w': L2w, 'th1_0': th1_0, 'th2_0': th2_0, 'phi_0': phi_0,
                'w_par': w_par, 'w_perp': w_perp, 'f_par': f_par, 'f_perp': f_perp,
                'bend': bend_sign, 'sh_lim': sh_lim, 'el_lim': el_lim,
                'weight': w_prop, 'target': base_tg, 'holds': holds, 'softness': softness,
            })

    n = int((build_mesh(alpha, out['mesh'])[2]).sum())
    if n > 2600:
        F.issue('error', f'сетка слишком мелкая для такой картинки: {n} ячеек (предел 2600). Возьмите mesh побольше — {int(math.ceil(out["mesh"] * math.sqrt(n / 2000)))} или больше', lid)
        out['pin_at'], out['pins'], out['pin_names'], out['ik'] = [], [], [], []
        return
    pup = puppet_of(out)
    for k in pup.off:
        if k in out['pin_aux']:
            F.issue('error', f'точка tip стоит на прозрачном месте картинки ({out["pin_at"][k][0]:g}, {out["pin_at"][k][1]:g}): посмотрите, где сетка — kadr puppet {L["src"]} -o лист.jpg', f'{lid}.ik.{out["pin_aux"][k]}.tip')
        else:
            F.issue('error', f'булавка стоит на прозрачном месте картинки ({out["pin_at"][k][0]:g}, {out["pin_at"][k][1]:g}): посмотрите, где сетка — kadr puppet {L["src"]} -o лист.jpg', f'{lid}.pins.{out["pin_names"][k]}')
    for ch in list(out['ik']):
        used = (ch['root'], ch['mid'], ch['end'], ch['tip'])
        if any(idx in pup.off for idx in used):
            out['ik'].remove(ch)
            continue
        if len({pup.part[idx] for idx in used}) > 1:
            F.issue('error', f'суставы цепочки IK «{ch["name"]}» стоят на несвязанных частях вырезки — цепочка должна лежать на одном куске сетки', f'{lid}.ik.{ch["name"]}')
            out['ik'].remove(ch)

    avatar.parse_rigid(F, L, lid, out, pin_idx)
    avatar.parse_limbs(F, L, lid, out, pin_idx)
    avatar.parse_chains(F, L, lid, out, pin_idx)


def _hold_weight(h_entry, t):
    t0, t1, bl = h_entry['in'], h_entry['out'], h_entry['blend']
    if t0 <= t <= t1:
        return 1.0
    if bl > 1e-6 and t0 - bl < t < t0:
        u = (t - (t0 - bl)) / bl
        return u * u * (3.0 - 2.0 * u)
    if bl > 1e-6 and t1 < t < t1 + bl:
        u = 1.0 - (t - t1) / bl
        return u * u * (3.0 - 2.0 * u)
    return 0.0


def _solve_ik_chain(ch, out, goal, w):
    """Analytical 2-bone IK from `out[root]` to `goal` (picture px) with fixed bend sign, joint angle limits,
    unreachable clamping and smooth polar limb blending against manual pins → over_reach px (0 when reachable)."""
    S = out[ch['root']]
    L1, L2 = ch['L1'], ch['L2']
    dx, dy = goal[0] - S[0], goal[1] - S[1]
    r_raw = math.hypot(dx, dy)
    rmax = L1 + L2
    rmin = abs(L1 - L2) + 1e-5
    over_reach = max(0.0, r_raw - rmax)
    if r_raw > 1e-6:
        ux, uy = dx / r_raw, dy / r_raw
    else:
        ux, uy = math.cos(ch['th1_0']), math.sin(ch['th1_0'])

    r = r_raw
    soft = ch['softness']
    if soft > 1e-6 and r > max(rmin, rmax - soft):
        knee = max(rmin, rmax - soft)
        span = max(1e-6, rmax - knee)
        r = knee + span * (1.0 - math.exp(-(r - knee) / span))
    r = min(rmax, max(rmin, r))

    s_bend = ch['bend']
    el_lim = ch['el_lim']
    if el_lim is not None:
        pa, pb = ch['phi_0'] + el_lim[0], ch['phi_0'] + el_lim[1]
        # Intersect allowed elbow deflection with the chosen bend half-circle (s_bend > 0 => phi in [-pi, 0], else [0, pi])
        ha, hb = (-math.pi, 0.0) if s_bend > 0 else (0.0, math.pi)
        ia, ib = max(pa, ha), min(pb, hb)
        if ia <= ib:
            ca, cb = math.cos(ia), math.cos(ib)
            c_lo, c_hi = min(ca, cb), max(ca, cb)
            r_el_lo = math.sqrt(max(1e-8, L1 * L1 + L2 * L2 + 2.0 * L1 * L2 * c_lo))
            r_el_hi = math.sqrt(max(1e-8, L1 * L1 + L2 * L2 + 2.0 * L1 * L2 * c_hi))
            r = min(r_el_hi, max(r_el_lo, r))

    cos_a = max(-1.0, min(1.0, (L1 * L1 + r * r - L2 * L2) / max(2.0 * L1 * r, 1e-9)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    th_d = math.atan2(uy, ux)
    th1 = th_d + s_bend * math.atan2(sin_a, cos_a)

    sh_clamped = False
    if ch['sh_lim'] is not None:
        d1 = _wrap_pi(th1 - ch['th1_0'])
        lo1, hi1 = ch['sh_lim']
        if d1 < lo1 or d1 > hi1:
            th1 = ch['th1_0'] + max(lo1, min(hi1, d1))
            sh_clamped = True

    Ex = S[0] + L1 * math.cos(th1)
    Ey = S[1] + L1 * math.sin(th1)
    aim_x, aim_y = (goal[0], goal[1]) if sh_clamped else (S[0] + r * ux, S[1] + r * uy)
    th2 = math.atan2(aim_y - Ey, aim_x - Ex)
    if el_lim is not None:
        pa, pb = ch['phi_0'] + el_lim[0], ch['phi_0'] + el_lim[1]
        ha, hb = (-math.pi, 0.0) if s_bend > 0 else (0.0, math.pi)
        ia, ib = max(pa, ha), min(pb, hb)
        phi = _wrap_pi(th2 - th1)
        if ia <= ib:
            phi = max(ia, min(ib, phi))
        else:
            d2 = _wrap_pi(phi - ch['phi_0'])
            phi = ch['phi_0'] + max(el_lim[0], min(el_lim[1], d2))
        th2 = th1 + phi

    ex2, ey2 = math.cos(th2), math.sin(th2)
    Fx, Fy = Ex + L2 * ex2, Ey + L2 * ey2
    Wx = Ex + ch['w_par'] * ex2 - ch['w_perp'] * ey2
    Wy = Ey + ch['w_par'] * ey2 + ch['w_perp'] * ex2

    i_mid, i_end, i_tip = ch['mid'], ch['end'], ch['tip']
    if w >= 1.0 - 1e-7:
        out[i_mid] = (Ex, Ey)
        out[i_end] = (Wx, Wy)
        if i_tip != i_end:
            out[i_tip] = (Fx, Fy)
        return over_reach

    # Smooth polar limb interpolation between manual pose and IK pose so bones never collapse mid-blend
    Em = out[i_mid]
    Wm = out[i_end]
    r1_m = math.hypot(Em[0] - S[0], Em[1] - S[1])
    t1_m = math.atan2(Em[1] - S[1], Em[0] - S[0]) if r1_m > 1e-6 else th1
    r1_b = (1.0 - w) * r1_m + w * L1
    t1_b = t1_m + w * _wrap_pi(th1 - t1_m)
    Eb = (S[0] + r1_b * math.cos(t1_b), S[1] + r1_b * math.sin(t1_b))

    rw_m = math.hypot(Wm[0] - Em[0], Wm[1] - Em[1])
    tw_m = math.atan2(Wm[1] - Em[1], Wm[0] - Em[0]) if rw_m > 1e-6 else th2
    rw_ik = math.hypot(Wx - Ex, Wy - Ey)
    tw_ik = math.atan2(Wy - Ey, Wx - Ex) if rw_ik > 1e-6 else th2
    rw_b = (1.0 - w) * rw_m + w * rw_ik
    tw_b = tw_m + w * _wrap_pi(tw_ik - tw_m)
    Wb = (Eb[0] + rw_b * math.cos(tw_b), Eb[1] + rw_b * math.sin(tw_b))

    out[i_mid] = Eb
    out[i_end] = Wb
    if i_tip != i_end:
        if ch['tip_aux']:
            uwx, uwy = math.cos(tw_b), math.sin(tw_b)
            scale_w = rw_b / max(ch['L2w'], 1e-6)
            out[i_tip] = (Eb[0] + scale_w * (ch['f_par'] * uwx - ch['f_perp'] * uwy),
                          Eb[1] + scale_w * (ch['f_par'] * uwy + ch['f_perp'] * uwx))
        else:
            Fm = out[i_tip]
            rf_m = math.hypot(Fm[0] - Em[0], Fm[1] - Em[1])
            tf_m = math.atan2(Fm[1] - Em[1], Fm[0] - Em[0]) if rf_m > 1e-6 else th2
            rf_b = (1.0 - w) * rf_m + w * L2
            tf_b = tf_m + w * _wrap_pi(th2 - tf_m)
            out[i_tip] = (Eb[0] + rf_b * math.cos(tf_b), Eb[1] + rf_b * math.sin(tf_b))
    return over_reach


def _primary_targets(L, t, F=None, ik_info=None):
    if F is None:
        F = L.get('parent')
    out = []
    for at, (pr, rel) in zip(L['pin_at'], L['pins']):
        if pr is None:
            out.append(at)
        else:
            v = pr.at(t)
            out.append((at[0] + v[0], at[1] + v[1]) if rel else (v[0], v[1]))
    ik_list = L.get('ik')
    if ik_list:
        for ch in ik_list:
            if ch['tip_aux'] and ch['tip'] != ch['end']:
                Em, Wm = out[ch['mid']], out[ch['end']]
                rw = math.hypot(Wm[0] - Em[0], Wm[1] - Em[1])
                if rw > 1e-6:
                    uwx, uwy = (Wm[0] - Em[0]) / rw, (Wm[1] - Em[1]) / rw
                    k_s = rw / max(ch['L2w'], 1e-6)
                    out[ch['tip']] = (Em[0] + k_s * (ch['f_par'] * uwx - ch['f_perp'] * uwy),
                                      Em[1] + k_s * (ch['f_par'] * uwy + ch['f_perp'] * uwx))
        for ch in ik_list:
            w_base = max(0.0, min(1.0, float(ch['weight'].at(t))))
            if w_base <= 1e-7:
                continue
            if ch['holds']:
                w_sum, gx_sum, gy_sum = 0.0, 0.0, 0.0
                for h_ent in ch['holds']:
                    wh = _hold_weight(h_ent, t)
                    if wh > 1e-7 and h_ent['target'] is not None:
                        gx, gy = _eval_ik_target(F, L, h_ent['target'], t)
                        if h_ent['extra_offset'] is not None:
                            ox, oy = h_ent['extra_offset'].at(t)
                            gx, gy = gx + ox, gy + oy
                        w_sum += wh
                        gx_sum += wh * gx
                        gy_sum += wh * gy
                if w_sum <= 1e-7:
                    continue
                w_eff = w_base * min(1.0, w_sum)
                goal = (gx_sum / w_sum, gy_sum / w_sum)
            else:
                w_eff = w_base
                goal = _eval_ik_target(F, L, ch['target'], t)
            if w_eff <= 1e-7:
                continue
            over = _solve_ik_chain(ch, out, goal, w_eff)
            if ik_info is not None:
                ik_info.append((ch['name'], over, ch['L1'] + ch['L2'], w_eff))
    return out


def targets(L, t, F=None, ik_info=None):
    if F is None:
        F = L.get('parent')
    out = _primary_targets(L, t, F, ik_info=ik_info)
    if L.get('chains'):
        from . import avatar
        out = avatar.eval_chains(F, L, t, lambda tau: _primary_targets(L, tau, F), out)
    return np.array(out, float).reshape(-1, 2)


def state_stamp(F, L, t, pup_to=None):
    """Hashable cache stamp of puppet `L` at `t` covering solved pins and multi-pose `takes`."""
    if pup_to is None:
        pup_to = targets(L, t, F)
    p_key = tuple(np.round(pup_to.ravel(), 4)) if pup_to.size else ()
    if not L.get('takes'):
        return p_key
    from . import avatar
    t_key = None
    if L.get('takes'):
        t_key = tuple((os.path.basename(sp), round(w, 4), round(sx, 2), round(sy, 2))
                      for sp, w, (sx, sy) in avatar.active_take_blend(L, t))
    return (p_key, t_key)


def pin_world(F, L, name, t):
    """World/frame px (wx, wy) of named pin `name` (after IK) on puppet layer `L` at time `t`."""
    from .render import _points_to_screen, _pre_cam_world_xy
    names = L.get('pin_names') or ()
    if name not in names:
        raise ValueError(f'у puppet-слоя «{L["id"]}» нет булавки «{name}»')
    idx = names.index(name)
    pt = targets(L, t, F)[idx:idx + 1]
    scr = _points_to_screen(F, L, t, pt)
    if scr is None:
        return _pre_cam_world_xy(F, L, t)
    return float(scr[0, 0]), float(scr[0, 1])


def audit(F, L, limit=500):
    """what the eye would catch in the bent picture, found by counting → [(first frame, last frame, words)]:
    a fold (triangles of the mesh turned inside out: a pin led too far, across the picture itself), a stretch (pins
    pulled apart further than the picture can follow without thinning), a jump (in one frame the picture moves several times further than in the frames before and after: a free end
    swinging far and fast on a turning forearm is not one — its speed changes from frame to frame little by little),
    and an IK target out of reach."""
    if not L['pin_at'] or (all(pr is None for pr, _ in L['pins']) and not L.get('ik') and not L.get('chains')):
        return []
    from . import avatar
    area = lambda P, T: (P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1]) - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0])
    pieces = [(q, spec, pins, area(q.V, q.T), np.hypot(*q.E.T)) for q, spec, pins in avatar.pieces_of(L) if len(q.T)]   # the body and each cut-out limb: every one bends by itself
    i0, i1 = int(math.ceil(L['in'] * F.fps - 1e-6)), min(int(math.ceil(min(L['out'], F.duration) * F.fps - 1e-6)), F.frames)
    fold, stretch, prev, moved, over_ik = [], [], None, {}, {}
    for i in range(i0, min(i1, i0 + limit)):
        ik_info = []
        to = targets(L, i / F.fps, F, ik_info=ik_info)
        for cname, over_px, rmax, w_eff in ik_info:
            if w_eff >= 0.05 and over_px > 1.0:
                over_ik.setdefault(cname, []).append((i, over_px, rmax))
        Ps = []
        for q, spec, pins, a0, e0 in pieces:
            P = avatar.solve_puppet(q, spec, to[pins])
            Ps.append(P)
            if (area(P, q.T) * a0 < 0).mean() > .002 and (not fold or fold[-1] != i):   # (a pin's own neighbourhood twisted by a large turn is one or two triangles of thousands)
                fold.append(i)
            e = np.hypot(*(P[q.I] - P[q.J]).T) / e0
            if float(np.sort(e)[-max(1, len(e) // 20)]) > 1.5 and (not stretch or stretch[-1] != i):   # one edge in twenty half as long again: not a twist at one joint, the picture is being pulled
                stretch.append(i)
        P = np.concatenate(Ps) if Ps else to
        if prev is not None:
            moved[i] = float(np.abs(P - prev).max())
        prev = P
    from .check import ranges, event_jerk_frames
    ev_frames = event_jerk_frames(F, L)
    jump = [i for i, d in moved.items() if i not in ev_frames and d > 8 and i - 1 in moved and i + 1 in moved and d > 3 * max(moved[i - 1], moved[i + 1])]
    out = []
    for a, b in ranges(fold):
        out.append((a, b, 'картинка на булавках сложилась складкой: булавку увели слишком далеко, поперёк самой картинки'))
    for a, b in ranges(stretch):
        out.append((a, b, 'булавки растягивают картинку в полтора раза и больше: она тянется как резина; разведите их меньше'))
    for a, b in ranges(jump):
        out.append((a, b, 'картинка на булавках дёргается: за один кадр она сдвигается в разы дальше, чем в соседних. Так бывает, когда булавку ведут сквозь саму картинку или почти вплотную к другой'))
    for cname, hits in over_ik.items():
        by_f = {i: ov for i, ov, _ in hits}
        rmax = hits[0][2]
        for a, b in ranges([i for i, _, _ in hits]):
            worst = max(by_f[i] for i in range(a, b + 1))
            out.append((a, b, f'цепочка IK «{cname}» не дотягивается до цели до {worst:.0f} px (длина руки {rmax:.0f} px) — вытягивание ограничено; придвиньте цель или сам слой'))
    return out


@functools.lru_cache(8)
def _picture(src, mtime, cutout):
    import skia
    a = np.asarray(Image.open(src).convert('RGBA')).copy()
    if cutout:
        a[..., 3] = np.round(_alpha(src, True) * 255).astype(np.uint8)
    pm = a.astype(np.float32)
    pm[..., :3] *= pm[..., 3:] / 255                           # the mesh is drawn from colour already times its alpha: no dark rim
    pm = np.ascontiguousarray(np.round(pm).astype(np.uint8))
    img = skia.Image.fromarray(pm, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType, copy=True)
    return img, img.withDefaultMipmaps()


def render(F, L, t, sc, view=None, to=None):
    """the bent picture at t at `sc` px per picture px → (x0, y0, w, h in picture px, premultiplied PIL RGBa) or None"""
    import skia
    if not L['pin_at']:
        return None
    if L.get('rigid') or L.get('limbs') or L.get('takes'):
        from . import avatar
        return avatar.render_avatar(F, L, t, sc, view=view, to=to)
    pup = puppet_of(L)
    P = pup.solve(targets(L, t, F) if to is None else to)
    lo, hi = np.floor(P.min(0)) - 1, np.ceil(P.max(0)) + 1
    if view is not None:
        lo = np.maximum(lo, [math.floor(view[0]), math.floor(view[1])])
        hi = np.minimum(hi, [math.ceil(view[2]), math.ceil(view[3])])
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        return None
    sc = min(sc, math.sqrt(40e6 / max(1.0, float((hi - lo).prod()))))
    W, H = int(math.ceil((hi[0] - lo[0]) * sc)), int(math.ceil((hi[1] - lo[1]) * sc))
    if W <= 0 or H <= 0:
        return None
    img, img_mip = _picture(L['src'], os.path.getmtime(L['src']), L['cutout'])
    uv_idx = getattr(pup, '_skia_uv_idx', None)
    if uv_idx is None:
        uv_idx = pup._skia_uv_idx = (
            [skia.Point(float(x), float(y)) for x, y in pup.V],
            [int(i) for i in pup.T.ravel()],
        )
    buf = np.zeros((H, W, 4), np.uint8)
    surf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    c = surf.getCanvas()
    c.scale(sc, sc)
    c.translate(-float(lo[0]), -float(lo[1]))
    samp = skia.SamplingOptions(skia.CubicResampler.Mitchell()) if sc >= .7 else skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    paint = skia.Paint(Shader=(img if sc >= .7 else img_mip).makeShader(skia.TileMode.kDecal, skia.TileMode.kDecal, samp))
    vt = skia.Vertices(skia.Vertices.kTriangles_VertexMode, [skia.Point(float(x), float(y)) for x, y in P], uv_idx[0], None, uv_idx[1])
    c.drawVertices(vt, paint)
    surf.flushAndSubmit()
    if not buf[..., 3].any():
        return None
    return float(lo[0]), float(lo[1]), W / sc, H / sc, Image.fromarray(buf, 'RGBa')


JOINTS = ('crown', 'face', 'nose', 'eye_l', 'eye_r', 'mouth', 'chin', 'neck', 'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 'wrist_l', 'wrist_r',
          'hip_l', 'hip_r', 'knee_l', 'knee_r', 'ankle_l', 'ankle_r', 'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')


def joints(src, cutout=False, cell=None, sure=.3):
    """the person's joints and the points of the face that can be pins: seen with confidence and standing on the mesh
    → {name: (x, y)}. The middle of the face is called head (the nose of the body's joints when no face is seen)"""
    from .matte import pose
    found = pose(src)
    alpha = _alpha(src, cutout)
    pup = Puppet(alpha, int(cell or auto_cell(alpha)), [])
    out = {}
    for name in JOINTS:
        if name in found and found[name][2] >= sure:
            x, y = found[name][:2]
            if any(min(_bary((x, y), *pup.V[tri])) >= -1e-9 for tri in pup.T[pup._near((x, y))]):
                key = 'head' if name in ('face', 'nose') else name
                if key not in out:
                    out[key] = (round(x), round(y))
    return out


def sheet(src, out, pins=(), cell=None, cutout=False, names=()):
    """the picture under a ruler with its mesh and the pins tried → a file to look at; → (cell, cells, pins off the picture)"""
    from PIL import ImageDraw, ImageFont
    from .render import font_file
    font = ImageFont.truetype(font_file('Arial'), 15)
    alpha = _alpha(src, cutout)
    h, w = alpha.shape
    cell = int(cell or auto_cell(alpha))
    pup = Puppet(alpha, cell, [tuple(p) for p in pins])
    k = min(3.0, max(1.0, 1400 / max(w, h))) if max(w, h) < 1400 else 1400 / max(w, h)
    m = 46                                                     # the ruler's margin
    rgb = np.asarray(Image.open(src).convert('RGB'), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((xx // 16 + yy // 16) % 2 == 0)[..., None], 62.0, 78.0)
    base = Image.fromarray(np.round(rgb * alpha[..., None] + board * (1 - alpha[..., None])).astype(np.uint8)).resize((int(w * k), int(h * k)), Image.LANCZOS)
    page = Image.new('RGB', (base.width + m + 8, base.height + m + 8), '#16181d')
    page.paste(base, (m, m))
    d = ImageDraw.Draw(page, 'RGBA')
    for a, b, c_ in pup.T:
        pts = [(m + pup.V[i][0] * k, m + pup.V[i][1] * k) for i in (a, b, c_, a)]
        d.line(pts, fill=(80, 220, 255, 70), width=1)
    step = 50 if max(w, h) <= 700 else 100 if max(w, h) <= 1600 else 200
    for x in range(0, w + 1, step):
        d.line([(m + x * k, m - 8), (m + x * k, m + base.height)], fill=(255, 255, 255, 46), width=1)
        d.text((m + x * k + 2, 4), str(x), fill='#ffd060', font=font)
    for y in range(0, h + 1, step):
        d.line([(m - 8, m + y * k), (m + base.width, m + y * k)], fill=(255, 255, 255, 46), width=1)
        d.text((4, m + y * k + 2), str(y), fill='#ffd060', font=font)
    for i, p in enumerate(pins):
        x, y = m + p[0] * k, m + p[1] * k
        col = '#ff3030' if i in pup.off else '#ffe000'
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=col, width=3)
        d.text((x + 11, y - 9), (f'{names[i]}  ' if i < len(names) and names[i] else '') + f'{p[0]:g},{p[1]:g}' + (' — мимо' if i in pup.off else ''), fill=col, font=font, stroke_width=3, stroke_fill='#101216')
    page.save(out, quality=92)
    return cell, int(pup.grown.sum()), [pins[i] for i in pup.off]
