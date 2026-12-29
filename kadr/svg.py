"""Vector pictures from files (the `svg` layer; an outline for 3D from any picture):

    type: svg
    src: logo.svg          drawn by Skia from the file itself: paths, groups, gradients, strokes — sharp at any size and
                           zoom, because it is drawn anew at the size it shows at (a layer like any: it moves, turns in
                           3D, takes effects and mattes)
    size: [w, h]           the box it is fitted into, keeping its proportions (default: the file's own size)
    color: "#ffffff"       its shape in one colour (an icon drawn black made white), keeping its transparency

    in a 3D scene:  {shape: extrude, src: logo.svg | logo.png, height: 30, depth: 6, bevel: .6}
                           the file's shape — wherever it is not transparent — given thickness (kadr/extrude.py)"""
import functools, math, os, re

import numpy as np
from PIL import Image


@functools.lru_cache(16)
def _dom(path, mtime):
    import skia
    dom = skia.SVGDOM.MakeFromStream(skia.FILEStream(path))    # from the file itself: a stream over bytes Python has let go of reads rubbish
    if dom is None:
        raise ValueError(f'{os.path.basename(path)}: не читается как SVG')
    sz = dom.containerSize()
    w, h = float(sz.width()), float(sz.height())
    if w <= 0 or h <= 0:                                       # no width / height: the viewBox says how large it is
        m = re.search(r'viewBox\s*=\s*["\']\s*([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)', open(path, encoding='utf-8', errors='replace').read())
        w, h = (float(m.group(3)), float(m.group(4))) if m else (100.0, 100.0)
        dom.setContainerSize(skia.Size(w, h))
    return dom, w, h


def size_of(path):
    """the file's own size, px"""
    _, w, h = _dom(path, os.path.getmtime(path))
    return w, h


def picture(path, w, h, sc, color=None):
    """the file drawn into a w × h box (fitted, centred) at sc px per content px → premultiplied RGBA uint8"""
    import skia
    dom, sw, sh = _dom(path, os.path.getmtime(path))
    W, H = max(1, int(math.ceil(w * sc))), max(1, int(math.ceil(h * sc)))
    surf = skia.Surface.MakeRaster(skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType))
    c = surf.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))
    k = min(w / sw, h / sh)
    if color is not None:                                      # its shape in one colour: drawn into a layer that keeps only the alpha
        c.saveLayer(None, skia.Paint(ColorFilter=skia.ColorFilters.Blend(skia.Color(*[int(round(v)) for v in color[:3]]), skia.BlendMode.kSrcIn)))
    c.scale(sc, sc)
    c.translate((w - sw * k) / 2, (h - sh * k) / 2)
    c.scale(k, k)
    dom.render(c)
    if color is not None:
        c.restore()
    return surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)


def parse(F, L, lid, out):
    src = F.resolve(str(L.get('src', '')))
    out['src'] = src
    w, h = 100.0, 100.0
    if not os.path.isfile(src):
        F.issue('error', f"нет файла {L.get('src')}", lid)
    else:
        try:
            w, h = size_of(src)
        except (ValueError, OSError) as e:
            F.issue('error', str(e), lid)
    s = L.get('size')
    if s is not None:
        if not (isinstance(s, (list, tuple)) and len(s) == 2):
            F.issue('error', 'size: [w, h] — рамка, в которую вписывается рисунок', lid)
        else:
            w, h = float(s[0]), float(s[1])
    out['psize'] = (w, h)
    out['cell'] = 16.0
    out['tint'] = None
    if L.get('color') is not None:
        from .doc import color
        try:
            out['tint'] = color(L['color'])
        except (ValueError, TypeError) as e:
            F.issue('error', str(e), lid)
    out['trim'] = F.prop(L['trim'], f'{lid}.trim', 2) if 'trim' in L else None
    out['stroke_width'] = F.prop(L['stroke_width'], f'{lid}.stroke_width') if 'stroke_width' in L else None


def _svg_num(s, dflt=0.0):
    if s is None:
        return dflt
    m = re.match(r'^\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)', str(s))
    return float(m.group(1)) if m else dflt


def _svg_color(s):
    if not s:
        return None
    v = str(s).strip()
    if v.lower() in ('none', 'transparent'):
        return None
    if v.lower().startswith('url('):                           # a gradient: while the contour is drawn on, white; the picture itself fades in after it
        return (255, 255, 255)
    if v.lower() == 'currentcolor':
        return (255, 255, 255)
    m = re.match(r'rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', v, re.I)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    NAMED = {'black': (0, 0, 0), 'white': (255, 255, 255), 'red': (255, 0, 0), 'green': (0, 128, 0),
             'blue': (0, 0, 255), 'gray': (128, 128, 128), 'grey': (128, 128, 128), 'yellow': (255, 255, 0),
             'cyan': (0, 255, 255), 'magenta': (255, 0, 255), 'orange': (255, 165, 0)}
    if v.lower() in NAMED:
        return NAMED[v.lower()]
    from .doc import color
    try:
        return tuple(int(round(c)) for c in color(v))
    except Exception:
        return (255, 255, 255)


def _svg_matrix(tf_str):
    import skia
    M = skia.Matrix()
    if not tf_str:
        return M
    for fn, args_s in re.findall(r'([A-Za-z]+)\s*\(([^)]*)\)', tf_str):
        nums = [float(x) for x in re.findall(r'[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?', args_s)]
        if not nums:
            continue
        t = skia.Matrix()
        fn_l = fn.lower()
        if fn_l == 'translate':
            t.setTranslate(nums[0], nums[1] if len(nums) > 1 else 0.0)
        elif fn_l == 'scale':
            t.setScale(nums[0], nums[1] if len(nums) > 1 else nums[0])
        elif fn_l == 'rotate':
            if len(nums) >= 3:
                t.setRotate(nums[0], nums[1], nums[2])
            else:
                t.setRotate(nums[0])
        elif fn_l == 'skewx':
            t.setSkew(math.tan(math.radians(nums[0])), 0.0)
        elif fn_l == 'skewy':
            t.setSkew(0.0, math.tan(math.radians(nums[0])))
        elif fn_l == 'matrix' and len(nums) >= 6:
            t = skia.Matrix.MakeAll(nums[0], nums[2], nums[4], nums[1], nums[3], nums[5], 0.0, 0.0, 1.0)
        M.preConcat(t)
    return M


@functools.lru_cache(32)
def _svg_shapes(path, mtime):
    """Extract vector paths + paint styles from an .svg file for native Trim Paths animation"""
    import xml.etree.ElementTree as ET
    import skia
    from .render import svg_path
    root = ET.parse(path).getroot()
    vb = root.attrib.get('viewBox')
    if vb:
        nums = [float(x) for x in re.findall(r'[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?', vb)]
        vx, vy, vw, vh = nums if len(nums) == 4 else (0.0, 0.0, 100.0, 100.0)
    else:
        _, dw, dh = _dom(path, mtime)
        vx, vy, vw, vh = 0.0, 0.0, dw, dh
    items = []

    def walk(el, mat, inh):
        tag = el.tag.split('}')[-1].lower()
        if tag in ('defs', 'clippath', 'mask', 'style', 'metadata', 'title', 'desc', 'lineargradient', 'radialgradient', 'symbol'):
            return
        cur = dict(inh)
        if 'style' in el.attrib:
            for part in el.attrib['style'].split(';'):
                if ':' in part:
                    k_, v_ = part.split(':', 1)
                    cur[k_.strip().lower()] = v_.strip()
        for k_ in ('fill', 'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin', 'opacity', 'stroke-opacity', 'fill-opacity', 'fill-rule'):
            if k_ in el.attrib:
                cur[k_] = el.attrib[k_].strip()
        m_here = skia.Matrix()
        m_here.preConcat(mat)
        if 'transform' in el.attrib:
            m_here.preConcat(_svg_matrix(el.attrib['transform']))
        if tag in ('svg', 'g', 'a'):
            for ch in el:
                walk(ch, m_here, cur)
            return
        p = skia.Path()
        if tag == 'path' and el.attrib.get('d'):
            p = svg_path(el.attrib['d'])
        elif tag == 'line':
            p.moveTo(_svg_num(el.attrib.get('x1')), _svg_num(el.attrib.get('y1')))
            p.lineTo(_svg_num(el.attrib.get('x2')), _svg_num(el.attrib.get('y2')))
        elif tag in ('polyline', 'polygon') and el.attrib.get('points'):
            ns = [float(x) for x in re.findall(r'[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?', el.attrib['points'])]
            pts = list(zip(ns[0::2], ns[1::2]))
            if pts:
                p.moveTo(*pts[0])
                for q in pts[1:]:
                    p.lineTo(*q)
                if tag == 'polygon':
                    p.close()
        elif tag == 'rect':
            rx_, ry_ = _svg_num(el.attrib.get('rx')), _svg_num(el.attrib.get('ry'))
            rx_ = rx_ if rx_ > 0 else ry_
            ry_ = ry_ if ry_ > 0 else rx_
            rc = skia.Rect.MakeXYWH(_svg_num(el.attrib.get('x')), _svg_num(el.attrib.get('y')),
                                    _svg_num(el.attrib.get('width')), _svg_num(el.attrib.get('height')))
            if rx_ > 0 or ry_ > 0:
                p.addRRect(skia.RRect.MakeRectXY(rc, rx_, ry_))
            else:
                p.addRect(rc)
        elif tag == 'circle':
            r_ = _svg_num(el.attrib.get('r'))
            cx_, cy_ = _svg_num(el.attrib.get('cx')), _svg_num(el.attrib.get('cy'))
            if r_ > 0:
                p.addOval(skia.Rect.MakeXYWH(cx_ - r_, cy_ - r_, 2 * r_, 2 * r_))
        elif tag == 'ellipse':
            rx_, ry_ = _svg_num(el.attrib.get('rx')), _svg_num(el.attrib.get('ry'))
            cx_, cy_ = _svg_num(el.attrib.get('cx')), _svg_num(el.attrib.get('cy'))
            if rx_ > 0 and ry_ > 0:
                p.addOval(skia.Rect.MakeXYWH(cx_ - rx_, cy_ - ry_, 2 * rx_, 2 * ry_))
        if p.isEmpty():
            return
        if cur.get('fill-rule') == 'evenodd':
            p.setFillType(skia.PathFillType.kEvenOdd)
        tp = skia.Path()
        p.transform(m_here, tp)
        op_all = max(0.0, min(1.0, _svg_num(cur.get('opacity'), 1.0)))
        fill_c = _svg_color(cur.get('fill', '#000000'))
        stroke_c = _svg_color(cur.get('stroke', 'none'))
        sw_val = max(0.0, _svg_num(cur.get('stroke-width'), 1.5))
        f_op = op_all * max(0.0, min(1.0, _svg_num(cur.get('fill-opacity'), 1.0)))
        s_op = op_all * max(0.0, min(1.0, _svg_num(cur.get('stroke-opacity'), 1.0)))
        cap = cur.get('stroke-linecap', 'round').lower()
        join = cur.get('stroke-linejoin', 'round').lower()
        items.append((tp, fill_c, f_op, stroke_c, sw_val, s_op, cap, join))

    walk(root, skia.Matrix(), {})
    return (vx, vy, max(vw, 1e-3), max(vh, 1e-3)), tuple(items)


def picture_trimmed(path, w, h, sc, trim_pair, color=None, stroke_w=None):
    """Draw an .svg file with After Effects Trim Paths [t0, t1] across its vector contours"""
    import skia
    t0, t1 = max(0.0, float(trim_pair[0])), min(1.0, float(trim_pair[1]))
    W, H = max(1, int(math.ceil(w * sc))), max(1, int(math.ceil(h * sc)))
    if t1 <= t0 + 1e-5:
        return np.zeros((H, W, 4), np.uint8)
    (vx, vy, sw, sh), items = _svg_shapes(path, os.path.getmtime(path))
    if not items:
        return picture(path, w, h, sc, color)
    surf = skia.Surface.MakeRaster(skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType))
    c = surf.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))
    k = min(w / sw, h / sh)
    c.scale(sc, sc)
    c.translate((w - sw * k) / 2, (h - sh * k) / 2)
    c.scale(k, k)
    c.translate(-vx, -vy)
    pe = skia.TrimPathEffect.Make(t0, t1) if (t0 > 1e-5 or t1 < 1.0 - 1e-5) else None
    span = t1 - t0
    CAPS = {'round': skia.Paint.kRound_Cap, 'butt': skia.Paint.kButt_Cap, 'square': skia.Paint.kSquare_Cap}
    JOINS = {'round': skia.Paint.kRound_Join, 'miter': skia.Paint.kMiter_Join, 'bevel': skia.Paint.kBevel_Join}
    dflt_sw = max(1.2, min(sw, sh) * 0.03)
    # a drawing with fills ends as the drawing itself: the traced contour dissolves into it over the last 30 % of the way.
    # Its contour used to vanish, and its gradients to appear, in the one frame when the trim reached 1
    dissolve = stroke_w is None and any(it[1] is not None and it[2] > 0 for it in items)
    for tp, fill_c, f_op, stroke_c, sw_val, s_op, cap, join in items:
        if fill_c is not None and stroke_c is None:
            # Filled-only SVG silhouette: trace its contour while drawing on, and fade fill in smoothly at completion
            col_u = color if color is not None else fill_c
            if span > 0.70 and f_op > 0 and not dissolve:
                fa = min(1.0, (span - 0.70) / 0.30) * f_op
                c.drawPath(tp, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style,
                                          Color=skia.Color(int(col_u[0]), int(col_u[1]), int(col_u[2]), int(round(255 * fa)))))
            pt = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                            StrokeWidth=float(stroke_w if stroke_w is not None else dflt_sw),
                            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
                            Color=skia.Color(int(col_u[0]), int(col_u[1]), int(col_u[2]), int(round(255 * f_op))))
            if pe is not None:
                pt.setPathEffect(pe)
            c.drawPath(tp, pt)
        else:
            if fill_c is not None and f_op > 0 and span > 0.75 and not dissolve:
                col_f = color if color is not None else fill_c
                fa = min(1.0, (span - 0.75) / 0.25) * f_op
                c.drawPath(tp, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style,
                                          Color=skia.Color(int(col_f[0]), int(col_f[1]), int(col_f[2]), int(round(255 * fa)))))
            if stroke_c is not None and s_op > 0:
                col_s = color if color is not None else stroke_c
                pt = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                StrokeWidth=float(stroke_w if stroke_w is not None else sw_val),
                                StrokeCap=CAPS.get(cap, skia.Paint.kRound_Cap),
                                StrokeJoin=JOINS.get(join, skia.Paint.kRound_Join),
                                Color=skia.Color(int(col_s[0]), int(col_s[1]), int(col_s[2]), int(round(255 * s_op))))
                if pe is not None:
                    pt.setPathEffect(pe)
                c.drawPath(tp, pt)
    out = surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    if dissolve and span > 0.70:
        f = (span - 0.70) / 0.30
        f = f * f * (3 - 2 * f)
        out = np.round(out * (1 - f) + picture(path, w, h, sc, color).astype(np.float32) * f).astype(np.uint8)
    return out


def render(L, sc, t=0.0):
    w, h = L['psize']
    sc = min(sc, math.sqrt(40e6 / max(1.0, w * h)))
    tr = L['trim'].at(t) if L.get('trim') is not None else (0.0, 1.0)
    sw_over = L['stroke_width'].at(t) if L.get('stroke_width') is not None else None
    if tr == (0.0, 1.0) and sw_over is None:
        a = picture(L['src'], w, h, sc, L['tint'])
    else:
        if tr[1] <= tr[0] + 1e-5:
            return None
        a = picture_trimmed(L['src'], w, h, sc, tr, L['tint'], sw_over)
    if not a[..., 3].any():
        return None
    return 0.0, 0.0, a.shape[1] / sc, a.shape[0] / sc, Image.fromarray(np.ascontiguousarray(a), 'RGBa')


# ---------------- an outline out of any picture ----------------
def mask(path, long_side=2048):
    """how opaque the file is, drawn large: an SVG by Skia, anything else by its own alpha (a picture with none: by how
    dark it is) → (h, w) float 0 … 1"""
    if path.lower().endswith('.svg'):
        w, h = size_of(path)
        k = long_side / max(w, h)
        return picture(path, w, h, k)[..., 3].astype(np.float32) / 255
    im = Image.open(path)
    if im.mode in ('RGBA', 'LA', 'PA') or 'transparency' in im.info:
        a = np.asarray(im.convert('RGBA'))[..., 3].astype(np.float32) / 255
    else:
        a = 1 - np.asarray(im.convert('L')).astype(np.float32) / 255
    k = long_side / max(a.shape)
    if abs(k - 1) > .05:
        a = np.asarray(Image.fromarray(a, 'F').resize((max(2, int(round(a.shape[1] * k))), max(2, int(round(a.shape[0] * k)))), Image.LANCZOS))
    return np.clip(a, 0, 1)


def _table():
    """for each of a cell's sixteen states: the pairs of edges (0 top, 1 right, 2 bottom, 3 left) a line runs between,
    each turned so that the inside is always on the same hand — worked out, not written by hand: with one pair turned
    the wrong way two pieces began at the same point, one was lost, and every outline fell into scraps"""
    mid = {0: (.5, 0), 1: (1, .5), 2: (.5, 1), 3: (0, .5)}
    corner = [(0, 0), (1, 0), (1, 1), (0, 1)]                  # top-left 1, top-right 2, bottom-right 4, bottom-left 8
    edges_of = {0: (3, 0), 1: (0, 1), 2: (1, 2), 3: (2, 3)}    # the two edges that meet at each corner
    out = {}
    for code in range(1, 15):
        inside = [k for k in range(4) if code >> k & 1]
        if len(inside) == 2 and (inside[1] - inside[0]) == 2:  # a saddle: each inside corner cut off by itself
            pairs = [(edges_of[k], k) for k in inside]
        else:
            cut = [e for e in range(4) if ((code >> e) & 1) != ((code >> ((e + 1) % 4)) & 1)]     # edge e joins corner e and e + 1
            pairs = [((cut[0], cut[1]), inside[0])]
        segs = []
        for (e0, e1), k in pairs:
            p, q, c = np.array(mid[e0]), np.array(mid[e1]), np.array(corner[k])
            turn = (q[0] - p[0]) * (c[1] - p[1]) - (q[1] - p[1]) * (c[0] - p[0])
            segs.append((e0, e1) if turn > 0 else (e1, e0))
        out[code] = segs
    return out


def contours(m, level=.5):
    """the closed lines where the mask crosses `level` (marching squares, the crossing found between the two pixels it
    lies between) → [(n, 2) float] in the mask's px, y down"""
    m = np.pad(np.asarray(m, np.float32), 1)
    h, w = m.shape
    a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, 1:], m[1:, :-1]         # the corners of each cell: top-left, top-right, bottom-right, bottom-left
    code = (a > level) * 1 + (b > level) * 2 + (c > level) * 4 + (d > level) * 8
    ys, xs = np.nonzero((code > 0) & (code < 15))

    def cross(v0, v1):
        return (level - v0) / np.where(np.abs(v1 - v0) > 1e-9, v1 - v0, 1e-9)
    A, B, C, Dv = a[ys, xs], b[ys, xs], c[ys, xs], d[ys, xs]
    top = np.stack([xs + cross(A, B), ys.astype(np.float32)], 1)
    right = np.stack([xs + 1.0, ys + cross(B, C)], 1)
    bottom = np.stack([xs + cross(Dv, C), ys + 1.0], 1)
    left = np.stack([xs.astype(np.float32), ys + cross(A, Dv)], 1)
    E = (top, right, bottom, left)
    TABLE = _table()
    # a crossing is named by the grid edge it lies on, not by where it is: two crossings a thousandth of a pixel apart
    # (a line passing by a pixel's corner) are still two — named by their rounded place they were one, and outlines broke
    def name(e, y, x):
        return (0, y + (e == 2), x) if e in (0, 2) else (1, y, x + (e == 1))
    segs = {}
    cd = code[ys, xs]
    for k in range(len(ys)):
        y, x = int(ys[k]), int(xs[k])
        for e0, e1 in TABLE[int(cd[k])]:
            segs[name(e0, y, x)] = (E[e0][k], name(e1, y, x))
    out = []
    while segs:
        start, (p, nxt) = next(iter(segs.items()))
        del segs[start]
        loop = [p]
        while nxt != start:
            got = segs.pop(nxt, None)
            if got is None:                                    # an open end (cannot be, the mask is padded): drop the piece
                loop = None
                break
            loop.append(got[0])
            nxt = got[1]
        if loop is not None and len(loop) >= 3:
            out.append(np.array(loop, float) - 1.0)            # the padding taken off
    return out


def simplify(p, tol):
    """a closed line with the points it does not need taken out (none of them farther than `tol` from the line left)"""
    n = len(p)
    if n < 8:
        return p
    far = int(np.argmax(np.hypot(*(p - p[0]).T)))
    keep = np.zeros(n + 1, bool)
    q = np.concatenate([p, p[:1]])
    keep[[0, far, n]] = True
    stack = [(0, far), (far, n)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = q[i], q[j]
        ab = b - a
        ln = math.hypot(*ab)
        seg = q[i + 1:j] - a
        d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / ln if ln > 1e-9 else np.hypot(*seg.T)
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return q[:-1][keep[:-1]]


def outline(path, height):
    """the shape of a file — wherever it is not transparent — as a Skia path, y up, centred, `height` units tall"""
    import skia
    m = mask(path)
    p = skia.Path()
    p.setFillType(skia.PathFillType.kEvenOdd)
    for c in contours(m):
        c = simplify(c, .6)
        if len(c) >= 3:
            p.moveTo(float(c[0, 0]), float(c[0, 1]))
            for x, y in c[1:]:
                p.lineTo(float(x), float(y))
            p.close()
    b = p.getBounds()
    if b.height() <= 0:
        raise ValueError(f'{os.path.basename(path)}: в файле нечего обвести (он весь прозрачный?)')
    k = height / b.height()
    mt = skia.Matrix()
    mt.setTranslate(-b.centerX(), -b.centerY())
    mt.postScale(k, -k)
    out = skia.Path()
    p.transform(mt, out)
    return out
