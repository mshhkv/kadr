"""The film document: loading, validation, time expressions (seconds or words of the voice-over) and animated properties."""
import threading
import difflib, json, math, os, re
import yaml

TRANS = {'fade_in', 'fade_out', 'wipe_in', 'wipe_out'}
COMMON = {'id', 'type', 'position', 'shift', 'z', 'scale', 'opacity', 'in', 'out', 'blend', 'rotation', 'blur', 'shadow', 'mask', 'filter',
          'matte', 'popout', 'shatter', 'effects', 'parent', 'anchor', 'skew', 'rotation_x', 'rotation_y', 'perspective', 'perspective_origin', 'backface',
          'corner_pin', 'blur_space', 'visible', 'echo', 'posterize', 'clip_effects', 'pop'} | TRANS
MATTES = ('alpha', 'alpha_inverted', 'luma', 'luma_inverted')
BLENDS = {'normal', 'multiply', 'screen', 'overlay', 'soft-light', 'add', 'darken', 'lighten', 'color-dodge', 'color-burn', 'hard-light',
          'difference', 'exclusion', 'subtract', 'hue', 'saturation', 'color', 'luminosity',
          # AE stencils: everything under the layer (in its group / comp) shows only where the layer is — or is not
          'stencil-alpha', 'stencil-luma', 'silhouette-alpha', 'silhouette-luma'}
TYPES = {
    'camera': {'id', 'type', 'position', 'target', 'deadzone', 'max_speed', 'max_accel', 'zoom', 'focus', 'focus_target', 'focus_lag', 'breathing', 'aperture', 'max_blur', 'bokeh', 'in', 'out'},
    'adjustment': COMMON | {'size', 'radius'},
    'solid': COMMON | {'color', 'size'},
    'image': COMMON | {'src', 'size', 'crop', 'grade', 'flip', 'seq_offset', 'tile', 'tile_scale', 'tile_offset', 'cutout'},
    'video': COMMON | {'src', 'size', 'crop', 'grade', 'flip', 'from', 'speed', 'volume', 'loop', 'until', 'delogo', 'loudness', 'loudness_of', 'max_gain', 'sound_to', 'audio_filter', 'time', 'frame_blend', 'stabilize', 'stab_of', 'cutout', 'reframe', 'reframe_of', 'duck_music', 'segments', 'crossfade', 'role', 'tonemap'},
    'text': COMMON | {'text', 'font', 'weight', 'features', 'size', 'color', 'align', 'line_height', 'tracking', 'stroke', 'animate', 'max_width', 'fit_width',
             'box', 'valign', 'spans'},
    'gradient': COMMON | {'kind', 'stops', 'angle', 'center', 'radius', 'size', 'interpolate'},
    'noise': COMMON | {'frequency', 'octaves', 'seed', 'color', 'levels'},
    'shape': COMMON | {'shape', 'size', 'radius', 'points', 'd', 'fill', 'stroke', 'trim', 'arrow', 'anchor', 'closed', 'fill_rule',
                       'text', 'font', 'weight', 'features', 'font_size', 'tracking', 'align', 'line_height', 'along', 'along_offset',
                       'paths', 'round_corners', 'wiggle_paths', 'offset', 'repeat', 'count', 'ratio'},        # curves as data: kadr/paths.py
    'comp': COMMON | {'layers', 'size', 'time', 'speed', 'background', 'src'},
    'group': COMMON | {'isolate', 'layout'},            # a null object / auto-layout stack: moves, scales, turns its children (parent: id)
    'dust': COMMON | {'count', 'seed', 'color', 'drift', 'sizes', 'alphas'},
    'particles': COMMON | {'src', 'size', 'cell', 'mode', 'start', 'sweep', 'direction', 'wind', 'spread', 'turbulence', 'gravity',
                           'life', 'jitter', 'seed', 'shrink', 'crop', 'grade'},
    # particle systems (kadr/psys.py): what is born, flies and dies; points and the lines between them
    'emitter': COMMON | {'size', 'seed', 'prewarm', 'emit', 'particle', 'forces', 'collide', 'links'},
    'plexus': COMMON | {'size', 'seed', 'points', 'links', 'triangles', 'turn', 'lens', 'fade'},
    'svg': COMMON | {'src', 'size', 'color', 'trim', 'stroke_width'},                       # a vector picture from a file (kadr/svg.py)
    'puppet': COMMON | {'src', 'cutout', 'pins', 'mesh', 'ik', 'rigid', 'limbs', 'chains', 'takes'},  # a picture bent by pins (kadr/puppet.py)
    'chart': COMMON | {'size', 'kind', 'data', 'src', 'columns', 'progress', 'stagger', 'color', 'colors', 'range', 'axis', 'labels', 'values', 'font', 'weight',
                       'width', 'dots', 'smooth', 'head', 'fill', 'gap', 'round', 'hole', 'legend'},   # bars, a line, a pie from numbers (kadr/chart.py)
    # sound as a picture (kadr/sound.py): its frequencies as bars, its own curve
    'spectrum': COMMON | {'size', 'audio', 'bands', 'range', 'axis', 'shape', 'mirror', 'symmetric', 'ring', 'gap', 'round', 'color', 'width', 'gain', 'db', 'fall', 'floor'},
    'wave': COMMON | {'size', 'audio', 'window', 'span', 'shape', 'bars', 'gap', 'round', 'color', 'played', 'width', 'gain', 'norm', 'mirror', 'ring'},
    # a 3D scene drawn by the core (kadr/scene3d.py): from a file or written here from simple bodies
    'scene3d': COMMON | {'size', 'src', 'clip', 'scene', 'samples', 'time', 'look', 'nodes', 'camera', 'cuts', 'rig', 'lights', 'materials', 'use_film_lights', 'occlude_by'},
    'captions': {'id', 'type', 'position', 'opacity', 'in', 'out', 'font', 'weight', 'features', 'size', 'color', 'highlight', 'max_chars', 'lines',
                 'line_height', 'shadow', 'fade_in', 'fade_out'},
}
from . import safe as _safe
LAYER_REF_PROPS = {'x', 'y', 'w', 'h', 'ink_h', 'left', 'right', 'top', 'bottom', 'ink_top', 'ink_bottom',
                   'world', 'at', 'start', 'end', 'out', 'in_', 'vx', 'vy', 'vz', 'speed', 'point', 'pin',
                   'word_x', 'word_y', 'word_w', 'word_h', 'word_left', 'word_right', 'word_top', 'word_bottom',
                   'word_pos', 'word_size', 'word_box', 'path_pos', 'path_x', 'path_y', 'path_angle'}
_safe.ATTRS |= {k for keys in TYPES.values() for k in keys if k.isidentifier()} | LAYER_REF_PROPS      # layer("id").anything a layer can have
FILM_KEYS = {'size', 'fps', 'duration', 'background', 'words', 'words_of', 'audio', 'loudness', 'style', 'root', 'plugins', 'motion_blur', 'dither', 'color_space', 'filmic', 'room', 'vars', 'poses', 'events', 'lights', 'safe', 'avoid', 'avoid_faces', 'pacing'}
SPAN_KEYS = {'match', 'nth', 'underline', 'color', 'font', 'size'}
UNDERLINE_KEYS = {'thickness', 'offset', 'skip_ink', 'snap', 'color'}
AUDIO_KEYS = {'id', 'src', 'at', 'peak_at', 'from', 'to', 'segments', 'crossfade', 'speed', 'volume', 'loudness', 'loudness_of', 'max_gain', 'role', 'duck', 'duck_eq', 'duck_music', 'fade_in', 'fade_out', 'audio_filter', 'mute', 'pan', 'pan_to', 'room'}
SIDES = {'left', 'right', 'top', 'bottom'}
SHADOW = dict(blur=6.0, offset=(0.0, 2.0), opacity=0.7, color=(0, 0, 0))
PATH_ITEM = {'shape', 'size', 'radius', 'points', 'd', 'closed', 'at', 'op', 'text', 'font', 'weight', 'features', 'font_size', 'tracking',
             'align', 'line_height', 'along', 'along_offset', 'count', 'ratio'}   # what an item of a shape's `paths` may say
GRADE = ('contrast', 'saturation', 'sepia', 'brightness', 'gamma', 'balance')
EASES = {'linear', 'in', 'out', 'inOut', 'hold', 'inQuad', 'outQuad', 'inOutQuad', 'inCubic', 'outCubic', 'inOutCubic',
         'inQuart', 'outQuart', 'inOutQuart', 'inExpo', 'outExpo', 'inOutExpo', 'inBack', 'outBack', 'inOutBack'}
EASE_POW = re.compile(r'^(in|out|inOut)Pow(\d+(?:\.\d+)?)$')       # inPow2.4: Remotion Easing.in(Easing.poly(2.4))


def _flat_pts(v):
    """[[x, y] × 4] → [x, y, …] (8 numbers), also inside keys {time: value} and {v: value}"""
    def f(x):
        if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple)):
            return [float(c) for q in x for c in q]
        return x
    if isinstance(v, dict):
        return {k: ({**x, 'v': f(x.get('v'))} if isinstance(x, dict) else f(x)) if k not in ('ease', 'arc', 'bounces', 'bounce_decay') else x for k, x in v.items()}
    return f(v)


class Issue:
    def __init__(self, level, msg, where=''):
        self.level, self.msg, self.where = level, msg, where

    def __str__(self):
        return f"{self.level.upper():5} {self.where + ': ' if self.where else ''}{self.msg}"


class DocError(Exception):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('\n'.join(map(str, issues)))


def norm_word(w):
    return re.sub(r'[^\w]+', '', w.lower().replace('ё', 'е'))


def color(v):
    if isinstance(v, (list, tuple)):
        return tuple(float(c) for c in v[:3])
    if str(v).strip().lower() == 'transparent':               # CSS: rgba(0, 0, 0, 0) — its alpha is the stop's
        return (0, 0, 0)
    h = str(v).strip().lstrip('#')
    if re.fullmatch(r'[0-9a-fA-F]{3,4}', h):                   # #rgb / #rgba, as CSS
        h = ''.join(c * 2 for c in h)
    if not re.fullmatch(r'[0-9a-fA-F]{6}([0-9a-fA-F]{2})?', h):
        raise ValueError(f'цвет «{v}»: нужен #rrggbb (или #rgb), список [r, g, b] или transparent')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---------------- easing ----------------
BEZ = {'in': (0.42, 0, 1, 1), 'out': (0, 0, 0.58, 1), 'inOut': (0.42, 0, 0.58, 1)}


def bezier(u, p):
    """CSS-style cubic-bezier(x1, y1, x2, y2) evaluated at progress u"""
    x1, y1, x2, y2 = p
    t = u
    for _ in range(8):                                     # solve x(t) = u
        x = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t ** 2 * x2 + t ** 3 - u
        dx = 3 * (1 - t) ** 2 * x1 + 6 * (1 - t) * t * (x2 - x1) + 3 * t ** 2 * (1 - x2)
        if abs(dx) < 1e-9:
            break
        t = min(1, max(0, t - x / dx))
    return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3


POW = {'inQuad': ('in', 2), 'outQuad': ('out', 2), 'inOutQuad': ('inOut', 2),
       'inCubic': ('in', 3), 'outCubic': ('out', 3), 'inOutCubic': ('inOut', 3),
       'inQuart': ('in', 4), 'outQuart': ('out', 4), 'inOutQuart': ('inOut', 4)}
_E10 = 1 - 2 ** -10


def expo(u, side):
    """exponential ease normalised to end exactly at 0 and 1 (the raw curve stops at 0.999: 1898 instead of 1900)"""
    if side == 'out':
        return 1.0 if u >= 1 else (1 - 2 ** (-10 * u)) / _E10
    if side == 'in':
        return 0.0 if u <= 0 else (2 ** (10 * (u - 1)) - 2 ** -10) / _E10
    return expo(2 * u, 'in') / 2 if u < 0.5 else 0.5 + expo(2 * u - 1, 'out') / 2


_BK = 1.70158


def back(u, side):
    """overshoot ease (AE «Back», easings.net): goes ~10 % past the end and settles; in — pulls back first"""
    if side == 'in':
        return (_BK + 1) * u ** 3 - _BK * u ** 2
    if side == 'out':
        v = u - 1
        return 1 + (_BK + 1) * v ** 3 + _BK * v ** 2
    c = _BK * 1.525
    return ((2 * u) ** 2 * ((c + 1) * 2 * u - c)) / 2 if u < 0.5 else ((2 * u - 2) ** 2 * ((c + 1) * (2 * u - 2) + c) + 2) / 2


def ease(u, kind):
    """named curves (Remotion/AE: in/out/inOut × Quad/Cubic, CSS in/out/inOut) or [x1, y1, x2, y2] — a bezier like AE's velocity handles"""
    if isinstance(kind, (list, tuple)):
        return bezier(u, kind)
    if kind == 'linear':
        return u
    if kind == 'hold':
        return 0.0
    if kind in ('inExpo', 'outExpo', 'inOutExpo'):
        return expo(u, {'inExpo': 'in', 'outExpo': 'out', 'inOutExpo': 'inOut'}[kind])
    if kind in ('inBack', 'outBack', 'inOutBack'):
        return back(u, kind[:-4])
    m = EASE_POW.match(kind) if kind not in POW and kind not in BEZ else None
    if m or kind in POW:
        side, p = (m[1], float(m[2])) if m else POW[kind]
        if side == 'in':
            return u ** p
        if side == 'out':
            return 1 - (1 - u) ** p
        return 2 ** (p - 1) * u ** p if u < 0.5 else 1 - (-2 * u + 2) ** p / 2
    return bezier(u, BEZ[kind])


# ---------------- formulas ----------------
def wiggle(freq, amp, seed=0, t=0.0):
    """smooth pseudo-random wobble (sum of incommensurate sines), like AE's wiggle — deterministic"""
    s = seed * 12.9898
    return amp * (0.5 * math.sin(t * freq * 6.2831 + s) + 0.3 * math.sin(t * freq * 2.3 * 6.2831 + 2 * s) +
                  0.2 * math.sin(t * freq * 5.1 * 6.2831 + 3 * s))


def spring(x, damping=10.0, stiffness=100.0, mass=1.0):
    """0 → 1 with overshoot, x seconds after the start (the spring of Remotion / react-spring, from rest)"""
    if x <= 0:
        return 0.0
    z, w0 = damping / (2 * math.sqrt(stiffness * mass)), math.sqrt(stiffness / mass)
    if z < 1:
        w1 = w0 * math.sqrt(1 - z * z)
        return 1 - math.exp(-z * w0 * x) * (z * w0 / w1 * math.sin(w1 * x) + math.cos(w1 * x))
    if z == 1:
        return 1 - math.exp(-w0 * x) * (1 + w0 * x)
    w2 = w0 * math.sqrt(z * z - 1)
    return 1 - math.exp(-z * w0 * x) * (z * w0 / w2 * math.sinh(w2 * x) + math.cosh(w2 * x))


def wob(x, amp, freq=1.8, decay=4.0):
    """a damped sine after a landing (AE's inertial bounce), x seconds after it"""
    return 0.0 if x < 0 else amp * math.sin(2 * math.pi * freq * x) * math.exp(-decay * x)


def iv(t, a, b, v0, v1, kind='outExpo'):
    """value between v0 and v1 while t goes a → b, clamped outside, along a named curve"""
    if b <= a:
        return v1 if t >= b else v0
    return v0 + (v1 - v0) * ease(min(1.0, max(0.0, (t - a) / (b - a))), kind)


def thousands(n):
    """35000 → «35 000» (the way ru-RU writes it, with a plain space)"""
    return f'{int(round(n)):,}'.replace(',', ' ')


def _eval_ballistic_seg(u, v0, v1, arc_spec, bounces=0, decay=0.45):
    """Interpolate from `v0` to `v1` at segment progress `u` in [0, 1] with parabolic apex lift `arc_spec`
    (positive scalar lifts upward in screen Y: `-4*H*q*(1-q)`, or vector `[ax, ay]` adds `+4*a*q*(1-q)`)
    and optional Newtonian floor/table `bounces` decaying in height by `decay` and duration by `sqrt(decay)`."""
    is_tup = isinstance(v0, (list, tuple))
    if arc_spec is None:
        return tuple(a + (b - a) * u for a, b in zip(v0, v1)) if is_tup else (v0 + (v1 - v0) * u)
    if is_tup:
        n = len(v0)
        if isinstance(arc_spec, (list, tuple)):
            avec = tuple(float(arc_spec[i]) if i < len(arc_spec) else 0.0 for i in range(n))
        else:
            # Scalar `arc: 160` on [x, y] (or [x, y, z]) lifts Y upward on screen (-160 px at apex)
            h = float(arc_spec)
            avec = tuple((-h if i == 1 else 0.0) for i in range(n))
    else:
        avec = -float(arc_spec[0] if isinstance(arc_spec, (list, tuple)) else arc_spec)
    B = max(0, int(bounces or 0))
    if B == 0:
        p = 4.0 * u * (1.0 - u)
        if is_tup:
            return tuple(a + (b - a) * u + c * p for a, b, c in zip(v0, v1, avec))
        return float(v0 + (v1 - v0) * u + avec * p)
    d = max(0.02, min(0.92, float(decay)))
    r = math.sqrt(d)
    weights = [r ** b for b in range(B + 1)]
    W = sum(weights)
    s = min(W, max(0.0, u * W))
    cur = 0.0
    b_idx, q = B, 1.0
    for bi, wb in enumerate(weights):
        if s <= cur + wb + 1e-12 or bi == B:
            b_idx = bi
            q = min(1.0, max(0.0, (s - cur) / max(wb, 1e-12)))
            break
        cur += wb
    p = 4.0 * q * (1.0 - q) * (d ** b_idx)
    if is_tup:
        out = []
        for i, (a, b, c) in enumerate(zip(v0, v1, avec)):
            if abs(c) > 1e-9:
                # Along the bounce axis, main flight (b=0) lands on `b` at q=1, then rebounds off `b` B times
                base = (a + (b - a) * q) if b_idx == 0 else b
                out.append(base + c * p)
            else:
                out.append(a + (b - a) * u)
        return tuple(out)
    base = (v0 + (v1 - v0) * q) if b_idx == 0 else v1
    return float(base + avec * p)


def _bounce_impact_times(t0, t1, bounces, decay=0.45):
    B = max(0, int(bounces or 0))
    if B <= 0 or t1 <= t0:
        return ()
    d = max(0.02, min(0.92, float(decay)))
    r = math.sqrt(d)
    weights = [r ** b for b in range(B + 1)]
    W = sum(weights)
    out, acc = [], 0.0
    for wb in weights[:-1]:
        acc += wb
        out.append(t0 + (t1 - t0) * (acc / W))
    out.append(t1)
    return tuple(out)


def ballistic(t, t0, p0, t1, p1, arc=160.0, bounces=0, decay=0.45):
    """Closed-form parabolic flight & multi-bounce helper for YAML formulas: `=ballistic(t, 0.4, [200, 900], 1.2, [820, 1200], 180, 2)`."""
    if t <= t0 or t1 <= t0:
        return tuple(float(c) for c in p0) if isinstance(p0, (list, tuple)) else float(p0)
    if t >= t1:
        return tuple(float(c) for c in p1) if isinstance(p1, (list, tuple)) else float(p1)
    u = (float(t) - float(t0)) / (float(t1) - float(t0))
    v0 = tuple(float(c) for c in p0) if isinstance(p0, (list, tuple)) else float(p0)
    v1 = tuple(float(c) for c in p1) if isinstance(p1, (list, tuple)) else float(p1)
    return _eval_ballistic_seg(u, v0, v1, arc, bounces, decay)


EXPR_ENV = {k: getattr(math, k) for k in dir(math) if not k.startswith('_')}
EXPR_ENV.update(abs=abs, min=min, max=max, round=round, int=int, str=str, clamp=lambda x, a, b: max(a, min(b, x)), wiggle=wiggle,
                spring=spring, wob=wob, iv=iv, ballistic=ballistic,
                ease=lambda kind, u: ease(min(1.0, max(0.0, u)), kind), thousands=thousands)


def _sound():
    from . import sound
    return sound


def np_interp(n, rows):
    """the moment of beat n (1 is the first; 2.5 — halfway from the second to the third)"""
    i = int(n) - 1
    return rows[i] + (rows[min(i + 1, len(rows) - 1)] - rows[i]) * (n - int(n))


def _track():
    from . import track
    return track


# ---------------- the film ----------------
_depth = threading.local()                                     # how deep formulas are asking one another (a loop is an error)


class LayerRef:
    """another layer inside a formula — After Effects' pick-whip: `layer("dial").rotation`, `layer("a").position[0]`,
    `layer("a").x`, `layer("a").world` (where its pivot is in the frame, through its parents), `layer("a").w` / `.h` (how
    wide and tall its content is — a plate that fits a text), any of its properties
    by name; `layer("a").at(t - 0.2).position` — as it was at another time (a follower that lags)"""

    def __init__(self, film, L, t):
        self._film, self._L, self._t = film, L, t

    def at(self, t):
        return LayerRef(self._film, self._L, float(t))

    def __getattr__(self, name):
        L, t = self._L, self._t
        if name in ('x', 'y'):
            return L['position'].at(t)[0 if name == 'x' else 1]
        if name == 'world':
            from .render import place
            p = place(self._film, L, t)
            return (p[0], p[1]) if p is not None else L['position'].at(t)
        if name in ('w', 'h', 'ink_h'):                        # its content's size at t, with its scale: a box that fits a text
            from .render import content_size, text_ink_y, text_of, text_size_of, layout_args
            sz = content_size(self._film, L, t)
            sc = L['scale'].at(t) if isinstance(L.get('scale'), Prop) else 1
            k = sc[0 if name == 'w' else 1] if isinstance(sc, tuple) else sc
            val = float(sz[0 if name == 'w' else 1]) * abs(k)
            if name == 'ink_h' and L['type'] == 'text':
                txt = text_of(L, t)
                iy = text_ink_y(L['font'], text_size_of(L, txt), txt, *layout_args(L)) if txt.strip() else None
                if iy is not None:
                    val *= (iy[1] - iy[0])
            return val
        if name in ('left', 'right', 'top', 'bottom', 'ink_top', 'ink_bottom'):
            from .render import bbox, text_ink_y, text_of, text_size_of, layout_args
            b = bbox(self._film, L, t)
            if b is None:
                px, py = L['position'].at(t)
                return float(px if name in ('left', 'right') else py)
            x0, y0, x1, y1 = b
            if L['type'] == 'text':
                txt = text_of(L, t)
                iy = text_ink_y(L['font'], text_size_of(L, txt), txt, *layout_args(L)) if txt.strip() else None
                if iy is not None:
                    h_ = y1 - y0
                    y0, y1 = y0 + h_ * iy[0], y0 + h_ * iy[1]
            return float({'left': x0, 'right': x1, 'top': y0, 'ink_top': y0, 'bottom': y1, 'ink_bottom': y1}[name])
        if name in ('vx', 'vy', 'vz', 'speed') and not (name == 'speed' and L['type'] in ('video', 'comp', 'scene3d') and L.get('speed') is not None):   # (a clip's own `speed` stays what it always was: how fast it plays)
            from .render import layer_velocity
            vx, vy, vz, spd = layer_velocity(self._film, L, t)
            return {'vx': vx, 'vy': vy, 'vz': vz, 'speed': spd}[name]
        if name in ('word_x', 'word_y', 'word_w', 'word_h', 'word_left', 'word_right', 'word_top', 'word_bottom',
                    'word_pos', 'word_size', 'word_box'):
            from .render import text_word_box

            def _wfn(query, occurrence=1, _n=name):
                x0, y0, x1, y1 = text_word_box(self._film, L, t, query, int(occurrence))
                cx_, cy_, w_, h_ = (x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0
                if _n == 'word_box':
                    return (x0, y0, x1, y1)
                if _n == 'word_pos':
                    return (cx_, cy_)
                if _n == 'word_size':
                    return (w_, h_)
                return {'word_x': cx_, 'word_y': cy_, 'word_w': w_, 'word_h': h_,
                        'word_left': x0, 'word_right': x1, 'word_top': y0, 'word_bottom': y1}[_n]
            return _wfn
        if name in ('path_pos', 'path_x', 'path_y', 'path_angle'):
            from .render import shape_path_point

            def _pfn(u, _n=name):
                px_, py_, ang_ = shape_path_point(self._film, L, t, float(u))
                if _n == 'path_pos':
                    return (px_, py_)
                return {'path_x': px_, 'path_y': py_, 'path_angle': ang_}[_n]
            return _pfn
        if name == 'point':
            from .render import layer_point_world
            return lambda x=None, y=None, _L=L, _t=t, _f=self._film: \
                layer_point_world(_f, _L, _t, at=(float(x), float(y)) if x is not None and y is not None else None)
        if name == 'pin':
            if L['type'] != 'puppet':
                raise ValueError(f'pin() работает только у слоя type: puppet (а «{L["id"]}» — {L["type"]})')
            from . import puppet
            return lambda pname, _L=L, _t=t, _f=self._film: puppet.pin_world(_f, _L, str(pname), _t)
        if name in ('in_', 'start'):
            return L['in']
        if name in ('out', 'end'):
            return L['out']
        v = L.get(name)
        if isinstance(v, Prop):
            return v.at(t)
        if isinstance(v, (int, float, tuple, str)) and not isinstance(v, bool):
            return v
        raise ValueError(f'у слоя «{L["id"]}» нет свойства «{name}», на которое ссылается формула')


def _ref_prop(film, lid, t, prop):
    """layer(lid).<prop> for a formula's function that takes the property's NAME: a string is not seen by safe.py's check of
    attributes, so the same list is asked here — `follow("a", 0, 0, "_film")` handed the formula the engine itself"""
    prop = str(prop)
    if prop.startswith('_') or prop not in _safe.ATTRS:
        raise ValueError(f'follow: у слоя нет свойства «{prop}»')
    return getattr(film.layer_ref(str(lid), float(t)), prop)


def _follow_eval(film, t, lid, lag=0.10, bounce=0.25, prop='position', offset=None):
    """Physical damped-spring follower tracking `layer(lid).<prop>` across time: stateless & frame-order independent
    (exact Stieltjes convolution with the 2nd-order spring step response), supporting 1D numbers and 2D/3D points."""
    lag_s = max(0.0, float(lag))
    if lag_s <= 1e-4:
        val = _ref_prop(film, lid, t, prop)
    else:
        b_cl = max(0.0, min(0.92, float(bounce)))
        zeta = max(0.18, 1.0 - 0.82 * b_cl)
        w0 = 2.4 / max(lag_s, 0.004)
        dmp = 2.0 * zeta * w0
        stf = w0 * w0
        win = min(1.4, max(lag_s * 3.0, 6.2 / max(zeta * w0, 1.0)))
        M = 20
        # Non-uniform grid finer near s=0 where spring impulse peaks
        grid = [win * ((k / M) ** 1.35) for k in range(M + 1)]
        S = [spring(s, damping=dmp, stiffness=stf, mass=1.0) for s in grid]
        acc = None
        for k in range(M):
            wk = S[k + 1] - S[k]
            smid = 0.5 * (grid[k] + grid[k + 1])
            vk = _ref_prop(film, lid, t - smid, prop)
            if isinstance(vk, (list, tuple)):
                acc = [wk * float(c) for c in vk] if acc is None else [a + wk * float(c) for a, c in zip(acc, vk)]
            else:
                acc = wk * float(vk) if acc is None else acc + wk * float(vk)
        w_tail = 1.0 - S[-1]
        v_tail = _ref_prop(film, lid, t - grid[-1], prop)
        if isinstance(v_tail, (list, tuple)):
            val = tuple(a + w_tail * float(c) for a, c in zip(acc, v_tail))
        else:
            val = float(acc + w_tail * float(v_tail))
    if offset is not None:
        if isinstance(val, (list, tuple)) and isinstance(offset, (list, tuple)):
            return tuple(float(a) + float(b) for a, b in zip(val, offset))
        if not isinstance(val, (list, tuple)) and isinstance(offset, (int, float)):
            return float(val) + float(offset)
    return val


def _impulse_eval(tau, amp=1.0, freq=2.0, decay=6.5):
    """Physical impact recoil / camera kick `tau` seconds after contact: 0 before contact, exact peak `amp` (1D scalar
    or 2D/3D vector) right after contact, ringing down at `freq` Hz (or single smooth kick when `freq <= 0`)."""
    is_vec = isinstance(amp, (list, tuple))
    if tau <= 0.0:
        return tuple(0.0 for _ in amp) if is_vec else 0.0
    d = max(1e-4, float(decay))
    f = float(freq)
    if f > 1e-4:
        w = 2.0 * math.pi * f
        s_pk = math.atan2(w, d) / w
        pk = max(1e-6, math.sin(w * s_pk) * math.exp(-d * s_pk))
        k = (math.sin(w * tau) * math.exp(-d * tau)) / pk
    else:
        k = math.e * d * tau * math.exp(-d * tau)
    return tuple(float(c) * k for c in amp) if is_vec else float(amp) * k


def _linear_le_zero_interval(p0, dp):
    """Sub-interval [u0, u1] <= [0, 1] where `p0 + dp * u <= 0`, or None."""
    if abs(dp) <= 1e-12:
        return (0.0, 1.0) if p0 <= 0.0 else None
    root = -p0 / dp
    if dp > 0.0:
        return (0.0, min(1.0, root)) if root >= 0.0 else None
    return (max(0.0, root), 1.0) if root <= 1.0 else None


def _swept_box_interval(ba0, bb0, ba1, bb1, dist):
    """Exact sub-interval [u_enter, u_exit] <= [0, 1] where linearly swept AABBs `ba(u)` and `bb(u)` come within `dist` px."""
    u0, u1 = 0.0, 1.0
    # Overlap on X: ba_x0(u) - bb_x1(u) <= dist  AND  bb_x0(u) - ba_x1(u) <= dist; same on Y
    checks = (
        (ba0[0] - bb0[2] - dist, (ba1[0] - ba0[0]) - (bb1[2] - bb0[2])),
        (bb0[0] - ba0[2] - dist, (bb1[0] - bb0[0]) - (ba1[2] - ba0[2])),
        (ba0[1] - bb0[3] - dist, (ba1[1] - ba0[1]) - (bb1[3] - bb0[3])),
        (bb0[1] - ba0[3] - dist, (bb1[1] - bb0[1]) - (ba1[3] - ba0[3])),
    )
    for p0, dp in checks:
        iv_ = _linear_le_zero_interval(p0, dp)
        if iv_ is None:
            return None
        u0, u1 = max(u0, iv_[0]), min(u1, iv_[1])
        if u0 > u1:
            return None
    return (u0, u1)


def _swept_disc_interval(pa0, pb0, pa1, pb1, rad):
    """Exact sub-interval [u_enter, u_exit] <= [0, 1] where ||(pa(u) - pb(u))|| <= rad."""
    rx0, ry0 = pa0[0] - pb0[0], pa0[1] - pb0[1]
    dvx, dvy = (pa1[0] - pa0[0]) - (pb1[0] - pb0[0]), (pa1[1] - pa0[1]) - (pb1[1] - pb0[1])
    a = dvx * dvx + dvy * dvy
    c = rx0 * rx0 + ry0 * ry0 - rad * rad
    if a <= 1e-12:
        return (0.0, 1.0) if c <= 0.0 else None
    b = 2.0 * (rx0 * dvx + ry0 * dvy)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(max(0.0, disc))
    r0, r1 = (-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)
    u0, u1 = max(0.0, min(r0, r1)), min(1.0, max(r0, r1))
    return (u0, u1) if u0 <= u1 else None


class Prop:
    """constant, keyframes [(t, value, ease_of_segment_starting_here)], or a formula «=…» evaluated every frame with
    t (film seconds), lt (seconds since the layer began) and math (sin, cos, pi, …) plus wiggle(freq, amp, seed)"""

    def __init__(self, value=None, keys=None, expr=None, t_in=0.0, bounce_times=()):
        self.value, self.keys, self.expr, self.t_in = value, keys, expr, t_in
        self.bounce_times = tuple(bounce_times)
        self.film = None                                       # set when the layer is done: formulas may ask other layers

    @property
    def animated(self):
        return self.keys is not None or self.expr is not None

    def at(self, t):
        if self.expr is not None:
            env = {'__builtins__': {}, **EXPR_ENV, 't': t, 'lt': t - self.t_in,
                   'impulse': lambda when, amp=1.0, freq=2.0, decay=6.5, offset=0.0, _t=t:
                   _impulse_eval(_t - (float(when) + float(offset)), amp, freq, decay)}   # globals: a lambda sees them too
            if self.film is not None:                          # links: layer("id").position, var("name") — at this t
                film = self.film
                env['layer'] = lambda lid, _t=t: film.layer_ref(str(lid), _t)
                env['var'] = lambda name, _t=t: film.var(str(name), _t)
                env['amp'] = lambda src=None, _t=t, **k: _sound().amp(film, k.pop('t', _t), src, **k)     # sound: kadr/sound.py
                env['band'] = lambda lo, hi, src=None, _t=t, **k: _sound().band(film, k.pop('t', _t), lo, hi, src, **k)
                env['track'] = lambda lid, name=None, _t=t: _track().ref(film, lid, name, _t)             # footage: kadr/track.py
                env['pose'] = lambda name, what, _t=t: film.pose(str(name), str(what), _t)                # a puppet's poses: film.poses
                env['beat'] = lambda src=None, _t=t: _sound().beat_pos(film, _t, src)                     # where in the music's beats
                env['follow'] = lambda lid, lag=0.10, bounce=0.25, prop='position', offset=None, _t=t: \
                    _follow_eval(film, _t, lid, lag, bounce, prop, offset)
                def _imp(when, amp=1.0, freq=2.0, decay=6.5, offset=0.0, _t=t, _f=film):
                    if isinstance(when, str):
                        ev = _f._find_event(when)
                        if ev is not None and ev.get('pending'):
                            return tuple(0.0 for _ in amp) if isinstance(amp, (list, tuple)) else 0.0
                        tw = _f.event_time(when)
                    else:
                        tw = float(when)
                    return _impulse_eval(_t - (tw + float(offset)), amp, freq, decay)
                env['event'] = lambda name: film.event_time(str(name))
                env['impulse'] = _imp
                _depth.n = getattr(_depth, 'n', 0) + 1
                try:
                    if _depth.n > 48:
                        raise ValueError('формулы ссылаются друг на друга по кругу (layer / var)')
                    v = eval(self.expr, env)
                finally:
                    _depth.n -= 1
            else:
                v = eval(self.expr, env)
            if isinstance(v, str):
                return v                                       # a text made by a formula (a counter)
            return tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v)
        if self.keys is None:
            return self.value
        k = self.keys
        t = t + 6e-4                                           # keys are written rounded to 1 ms: a frame never lands a hair early
        if t <= k[0][0]:
            return k[0][1]
        if t >= k[-1][0]:
            return k[-1][1]
        for seg0, seg1 in zip(k, k[1:]):
            t0, v0, e = seg0[0], seg0[1], seg0[2]
            t1, v1 = seg1[0], seg1[1]
            if t0 <= t < t1:
                u = ease((t - t0) / (t1 - t0), e)
                arc_cfg = seg0[3] if len(seg0) > 3 else None
                if arc_cfg is not None:
                    return _eval_ballistic_seg(u, v0, v1, *arc_cfg)
                if isinstance(v0, tuple):
                    return tuple(a + (b - a) * u for a, b in zip(v0, v1))
                return v0 + (v1 - v0) * u

    def times(self):
        return [k[0] for k in self.keys] if self.keys else []


def _time_keys(d):
    """{time: value, …, ease} — keys of an animated property (a rectangle mask moving: {0: [x0, y0, x1, y1], 1: […]}),
    not a mask drawn as a curve ({d | shape | paths…}): every key a number, a word: / beat: time or ease"""
    def is_time(k):
        if isinstance(k, (int, float)):
            return True
        if not isinstance(k, str):
            return False
        if k == 'ease' or k.startswith(('word:', 'beat:')):
            return True
        try:
            float(k)
            return True
        except ValueError:
            return False
    return bool(d) and all(is_time(k) for k in d) and any(k != 'ease' for k in d)


class Film:
    """a film document; `data` + `parent` make a nested composition (a comp layer): it shares the parent's words,
    fps, root and style, and has its own size and layers"""

    def __init__(self, path=None, data=None, parent=None):
        try:
            self._load(path, data, parent)
        except DocError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError, IndexError) as e:   # the last net: never a Python trace instead of words
            if os.environ.get('KADR_DEBUG'):
                raise
            if type(e) is ValueError and re.search('[а-яё]', str(e)):          # said in words where it was raised (a missing file, a clip without picture)
                raise DocError([Issue('error', str(e), '')]) from None
            raise DocError([Issue('error', f'в документе значение не того вида ({type(e).__name__}: {e}) — скорее всего в разделе film: число записано словом, '
                                           f'список — одним значением или наоборот. KADR_DEBUG=1 покажет место в разборе', str(path or ''))]) from None

    def _load(self, path=None, data=None, parent=None):
        self.path = os.path.abspath(path) if path else (parent.path if parent else os.path.abspath('film.yaml'))
        self.dir = os.path.dirname(self.path)
        self.issues = []
        self._links, self._by_id, self.vars, self._parent_film = [], {}, {}, parent
        raw = yaml.safe_load(open(path, encoding='utf-8')) if path else data
        self._from_data = path is None and parent is None       # built in code: its author's own (may_read)
        f = dict(raw.get('film') or {})
        if parent is not None:
            for k in ('fps', 'style', 'root', 'plugins'):
                f.setdefault(k, getattr(parent, '_film_' + k, None) if k in ('style', 'plugins') else
                             {'fps': parent.fps, 'root': parent.root}[k])
            f.setdefault('size', [parent.W, parent.H])
            f.setdefault('background', None)
        self._film_style, self._film_plugins = f.get('style', ''), f.get('plugins') or []
        for k in f:
            if k not in FILM_KEYS:
                self.issue('error', f'неизвестное поле film.{k}', 'film', k, FILM_KEYS)
        self.root = os.path.join(self.dir, os.path.expanduser(str(f['root']))) if 'root' in f else self.dir   # relative media paths start here
        self.W, self.H = map(int, f.get('size', [1920, 1080]))
        self.fps = float(f.get('fps', 25))
        if not (1 <= self.W <= 16384 and 1 <= self.H <= 16384 and self.W * self.H <= 8192 * 8192 and 1 <= self.fps <= 240):
            raise DocError([Issue('error', f'film: size {self.W}×{self.H} при {self.fps:g} кадр/с — допустимо до 16384 по стороне, до 67 млн точек, от 1 до 240 кадров в секунду', 'film')])
        depth_, up_ = 0, parent
        while up_ is not None:
            depth_, up_ = depth_ + 1, up_._parent_film
        if depth_ > 12:
            raise DocError([Issue('error', 'вставки (comp) вложены глубже 12 — скорее всего вставка включает саму себя', 'film')])
        bg = f.get('background', '#000000')
        self.background = color(bg) if bg is not None else None          # None (a comp's default): transparent
        # 8-bit output is dithered by ±1 level (render.to_u8): no banding in dark gradients of a video. A design frame
        # (a post, a slide rebuilt from Figma) wants its flat brand colours exact instead: `dither: false`
        dt = f.get('dither', parent.dither if parent is not None else True)
        if not isinstance(dt, bool):
            self.issue('error', f'film.dither: true (по умолчанию: ±1 уровень шума против полос в градиентах видео) или false '
                                f'(точные цвета — для макетов и постов), а не «{dt}»', 'film')
            dt = True
        self.dither = dt
        self.words = parent.words if parent is not None and not f.get('words') else self.load_words(f.get('words'))
        self._words_of = str(f['words_of']).strip() if f.get('words_of') else None
        if self._words_of and self.words:
            self.words = self._remap_words_from_raw(self.words, self._words_of, raw)
        from . import plugins
        named = [os.path.join(self.dir, os.path.expanduser(str(p))) for p in self._film_plugins]            # next to the document, not under root
        plugins.load(film=named)
        for d in named:                                        # a film's own plugins are programs: run only from places the user trusts
            if os.path.abspath(d) in plugins.REFUSED:
                self.issue('error', f'фильм подключает код из папки {d} (plugins) — это программа, и она не запущена: папка не в списке доверенных. '
                                    f'Если это ваша папка или вы прочли, что в ней: kadr trust "{os.path.abspath(d)}". Чужой фильм с кодом запускать так же осторожно, как чужую программу', 'film.plugins')
        self.templates = {**plugins.TEMPLATES, **(raw.get('templates') or {})}
        self.raw_templates = raw.get('templates') or {}
        self.by_style = set()                                      # ids of layers a style drew (not the document's own)
        shot_layers, shots_end = [], 0.0
        if raw.get('shots'):                                       # the film as shots in a channel style → plain layers
            from .shots import expand
            shot_layers, shots_end = expand(self, raw['shots'], f.get('style', ''))
        self.shots = raw.get('shots') or []
        self.shot_kinds = getattr(self, 'shot_kinds', {})
        if 'duration' in f:
            self.duration = self.time(f['duration'], 'film.duration')
        else:
            seg_end = self._auto_segments_end(raw)
            self.duration = shots_end or seg_end or (self.words[-1][2] + 0.5 if self.words else 5.0)
        # a comp that names no duration has no end of its own: a layer in it without `out` lives as long as the comp
        # layer shows it (it used to end at the guess above — 5 s without a voice-over — and the comp went empty there,
        # silently; `time: =t` ran past it at once)
        self._open_end = parent is not None and 'duration' not in f and not shots_end
        if shot_layers:
            from .shots import clamp
            shot_layers = clamp(shot_layers, self.duration)
        self.loudness = f.get('loudness', -16)
        self.safe = f.get('safe')
        self.avoid_faces = bool(f.get('avoid_faces', False))
        self.pacing = bool(f.get('pacing', False))
        self.avoid = []
        for bi, bx in enumerate(f.get('avoid') or []):
            if isinstance(bx, (list, tuple)) and len(bx) == 4:
                self.avoid.append(tuple(map(float, bx)))
            else:
                self.issue('error', f'film.avoid[{bi}]: нужен прямоугольник [x0, y0, x1, y1] в px кадра', 'film.avoid')
        mb = f.get('motion_blur', parent.motion_blur if parent is not None else None)
        if mb is True:                                         # `motion_blur: true` — the usual 180° shutter ({} read as «off»)
            mb = {'shutter': 180}
        if mb and not isinstance(mb, dict):
            raise DocError([Issue('error', f'motion_blur: {mb!r} — нужно true (обычный затвор 180°) или {{shutter: градусы, max: копий, step: px}}', 'film')])
        self.motion_blur = None if not mb else dict(shutter=float(mb.get('shutter', 180)), max=int(mb.get('max', 32)),
                                                    step=float(mb.get('step', 2.5)))   # px between copies at most
        cs_raw = str(f.get('color_space', parent.color_space if parent is not None else 'srgb')).strip().lower()
        if cs_raw not in ('srgb', 'linear', 'linear_filmic'):
            self.issue('error', f'film.color_space «{cs_raw}»: нужно srgb, linear или linear_filmic', 'film.color_space')
            cs_raw = 'srgb'
        self.color_space = cs_raw
        self.linear_light = cs_raw in ('linear', 'linear_filmic')
        fm_raw = f.get('filmic')
        if fm_raw is None and cs_raw == 'linear_filmic':
            fm_raw = True
        if fm_raw is True:
            self.filmic = {'exposure': 1.0, 'contrast': 1.05, 'rolloff': 0.85, 'saturation': 1.02}
        elif isinstance(fm_raw, dict):
            for k_ in fm_raw:
                if k_ not in ('exposure', 'contrast', 'rolloff', 'saturation'):
                    self.issue('error', f'film.filmic.{k_}: есть exposure, contrast, rolloff, saturation', 'film.filmic')
            self.filmic = {
                'exposure': float(fm_raw.get('exposure', 1.0)),
                'contrast': float(fm_raw.get('contrast', 1.05)),
                'rolloff': float(fm_raw.get('rolloff', 0.85)),
                'saturation': float(fm_raw.get('saturation', 1.02)),
            }
        else:
            self.filmic = None
        self.room = self._parse_room(f.get('room'), 'film.room')
        self.events = {}
        self._touched_pending_events = set()
        self._has_collide_events = False
        self._ik_targets = []
        self._parse_events_initial(f.get('events') or {})
        self._parent_film, self._links, self._by_id = parent, [], {}
        self.audio = [self.parse_audio(a, i) for i, a in enumerate(f.get('audio', []))]
        # film.vars — the film's own controls (After Effects' sliders): numbers, lists, keys or formulas any formula
        # reads with var("name"); one place to turn what many layers follow
        self.vars = {str(k): self.param(v, f'vars.{k}') for k, v in (f.get('vars') or {}).items()}
        self.poses = self.parse_poses(f.get('poses') or {})
        self.lights = self._parse_lights(f.get('lights') or {})
        for v in self.vars.values():
            if isinstance(v, Prop):
                v.film = self
        self.layers = []
        self._mattes, self._parents, self._maps = [], [], []
        ids = set()
        listed, masks = [], {}
        for i, L in enumerate(shot_layers + (raw.get('layers') or [])):
            lid = str(L.get('id', f'layer{i}'))
            L = dict(L)
            helpers, mlist = [], []
            if L.get('matte') is not None:
                raw_m = L.pop('matte')
                mlist += list(raw_m) if isinstance(raw_m, (list, tuple)) else [raw_m]
            if L.get('type') == 'adjustment' and L.get('size') is not None:
                box_s = {'id': f'{lid}.adjbox', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'fill': '#ffffff',
                         'size': L['size'], 'radius': L.get('radius', 0), 'position': L.get('position', [self.W / 2, self.H / 2])}
                for k_ in ('in', 'out', 'rotation', 'scale', 'shift', 'parent', 'skew', 'rotation_x', 'rotation_y', 'perspective', 'corner_pin'):
                    if k_ in L:
                        box_s[k_] = L[k_]
                masks[box_s['id']] = lid
                helpers.append((box_s['id'], box_s))
                mlist.append({'src': box_s['id'], 'mode': 'alpha'})
            if isinstance(L.get('mask'), dict) and not _time_keys(L['mask']):                # a mask drawn as a curve: composes cleanly with cutout & matte
                L, shape, m_entry = self.curve_mask(lid, L)
                masks[shape['id']] = lid
                helpers.append((shape['id'], shape))
                mlist.append(m_entry)
            if L.get('cutout') and L.get('type') != 'puppet':  # the person cut out (kadr matte): composes cleanly with mask & matte
                L, hidden, m_entry = self.cutout(lid, L)
                if hidden:
                    helpers.append((hidden['id'], hidden))
                    mlist.append(m_entry)
            if mlist:
                L['matte'] = mlist[0] if len(mlist) == 1 else mlist
            listed.append((lid, L))
            listed += helpers
        for lid, L in listed:
            if lid in ids:
                self.issue('error', 'id повторяется', lid)
            ids.add(lid)
            try:
                self.layers.append(self.parse_layer(lid, L))
            except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
                # a value of the wrong kind somewhere in the layer (a colour where a number goes, a word where a list
                # goes): said as a document error with the layer's name, not as a traceback out of the parser
                if os.environ.get('KADR_DEBUG'):
                    raise
                self.issue('error', f'значение не того вида: {e} — число записано словом или цветом, список — одним значением? (KADR_DEBUG=1 покажет место в разборе)', lid)
                continue
            if lid in masks:
                self.layers[-1]['mask_of'] = masks[lid]
        for lid, src in self._mattes:
            if src not in ids:
                self.issue('error', f'matte: нет слоя «{src}» в этой композиции', lid, src, ids)
            elif src == lid:
                self.issue('error', 'matte: слой не может быть маской самому себе', lid)
        self._by_id = {L['id']: L for L in self.layers}
        self._wire_parents(ids)
        if self._words_of:
            audio_ids = {a['id'] for a in self.audio if a.get('id')}
            if self._words_of not in self._by_id and self._words_of not in audio_ids:
                self.issue('error', f'film.words_of: нет видео-слоя или аудио-дорожки с id «{self._words_of}»', 'film.words_of')
        self._apply_group_layouts()
        self.camera = next((L for L in self.layers if L['type'] == 'camera'), None)
        if self._has_collide_events:
            self._finalize_collide_events(f, listed, masks, ids)
        self.check_links()
        for lid, src in self._maps:                            # an effect's second picture: a layer of this composition
            if src not in ids:
                self.issue('error', f'effects map: нет слоя «{src}» в этой композиции', lid, src, ids)
            elif src == lid:
                self.issue('error', 'effects map: слой не может быть картой самому себе', lid)
        if self.camera is not None:
            if self.camera.get('target_layer'):
                tl = self.camera['target_layer']
                if tl not in self._by_id:
                    self.issue('error', f'camera.target: нет слоя «{tl}» в этой композиции', self.camera['id'], tl, ids)
                elif tl == self.camera['id']:
                    self.issue('error', 'camera.target: камера не может целиться сама в себя', self.camera['id'])
            for _, fc_val in (self.camera.get('focus_cues') or ()):
                if isinstance(fc_val, str) and fc_val not in self._by_id:
                    self.issue('error', f'camera.focus_target: нет слоя «{fc_val}» в этой композиции', self.camera['id'], fc_val, ids)
        errors = [x for x in self.issues if x.level == 'error']
        if errors and parent is None:
            raise DocError(errors)

    @property
    def frames(self):
        return int(round(self.duration * self.fps))

    def _wire_parents(self, ids):
        by_id = {L['id']: L for L in self.layers}
        for L in self.layers:
            L.pop('parent_layer', None)
        for lid, pid in self._parents:                         # parent chains: the parent must exist, no loops
            if pid not in by_id:
                self.issue('error', f'parent: нет слоя «{pid}» в этой композиции', lid, pid, ids)
                continue
            by_id[lid]['parent_layer'] = by_id[pid]
        for L in self.layers:
            seen, q = {L['id']}, L.get('parent_layer')
            while q is not None:
                if q['id'] in seen:
                    self.issue('error', 'parent: слои ссылаются друг на друга по кругу', L['id'])
                    L.pop('parent_layer', None)
                    break
                seen.add(q['id'])
                q = q.get('parent_layer')

    # ---------- events ----------
    EVENT_KEYS = {'at', 'collide', 'between', 'occurrence', 'distance', 'mode', 'offset', 'layers', 'window'}

    def _parse_event_window(self, w_raw, where):
        if w_raw is None:
            return None
        if isinstance(w_raw, (int, float)) and not isinstance(w_raw, bool):
            return max(0, int(round(float(w_raw))))
        s = str(w_raw).strip().lower()
        try:
            if s.endswith('f'):
                return max(0, int(round(float(s[:-1]))))
            if s.endswith('s'):
                return max(0, int(round(float(s[:-1]) * self.fps)))
            return max(0, int(round(float(s))))
        except ValueError:
            self.issue('error', f'window «{w_raw}»: нужно число кадров (или секунды с «s», например 0.08s)', where)
            return None

    def _parse_events_initial(self, raw_ev):
        """Parse `film.events`: manual timestamps resolve right away (supporting relative `event:other+0.2`);
        trajectory-collision events (`collide: [a, b]`) register as pending until layer geometries are built."""
        if not raw_ev:
            return
        if not isinstance(raw_ev, dict):
            self.issue('error', 'film.events: нужен словарь {имя: секунда | {at: …} | {collide: [слой1, слой2]}}', 'film.events')
            return
        manual_raw = {}
        for raw_name, spec in raw_ev.items():
            name = str(raw_name).strip()
            where = f'film.events.{name}'
            if not re.fullmatch(r'[A-Za-zА-Яа-яЁё_][\w.\-]*', name):
                self.issue('error', f'имя события «{name}» — буквы, цифры, подчёркивание, точка или дефис', where)
                continue
            if not isinstance(spec, dict):
                manual_raw[name] = (spec, 0.0, set(), False, self._parse_event_window(None, where), where)
                continue
            for k in spec:
                if k not in self.EVENT_KEYS:
                    self.issue('error', f'неизвестное поле «{k}» у события', where, k, self.EVENT_KEYS)
            if ('at' in spec) == ('collide' in spec):
                self.issue('error', 'событию нужно одно из двух: at (время) или collide: [слой1, слой2] (пересечение траекторий)', where)
                continue
            off = float(spec.get('offset', 0.0))
            explicit = 'layers' in spec and spec['layers'] is not None
            lset = set()
            if explicit:
                if not isinstance(spec['layers'], (list, tuple)):
                    self.issue('error', 'layers у события: список id слоёв-участников удара', where)
                else:
                    lset = {str(x) for x in spec['layers']}
            win_f = self._parse_event_window(spec.get('window'), where)
            if 'at' in spec:
                manual_raw[name] = (spec['at'], off, lset, explicit, win_f, where)
            else:
                col = spec['collide']
                if not (isinstance(col, (list, tuple)) and len(col) == 2):
                    self.issue('error', 'collide: нужен список из двух id слоёв [слой1, слой2]', where)
                    continue
                la, lb = str(col[0]).strip(), str(col[1]).strip()
                if la == lb:
                    self.issue('error', 'collide: нужны два разных слоя', where)
                    continue
                mode = str(spec.get('mode', 'box'))
                if mode not in ('box', 'center'):
                    self.issue('error', f'collide mode «{mode}»: нужно box или center', where)
                    mode = 'box'
                occ = int(spec.get('occurrence', 1))
                if occ < 1:
                    self.issue('error', 'occurrence должен быть ≥ 1', where)
                    occ = 1
                dist = float(spec.get('distance', 0.0))
                btw = spec.get('between')
                if btw is not None and not (isinstance(btw, (list, tuple)) and len(btw) == 2):
                    self.issue('error', 'between: нужен интервал поиска [от, до] в секундах', where)
                    btw = None
                self._has_collide_events = True
                self.events[name] = {
                    't': 0.0, 'pending': True, 'offset': off,
                    'layers': set(lset), 'explicit_layers': explicit,
                    'collide_pair': {la, lb}, 'auto_layers': set(), 'poses': set(),
                    'window_frames': win_f, 'where': where,
                    'collide': (la, lb, btw, occ, dist, mode),
                }
        # Resolve manual events in dependency order so `hit2: "event:hit1 + 0.3"` works cleanly
        rem = dict(manual_raw)
        while rem:
            progressed = False
            for name, (at_expr, off, lset, explicit, win_f, where) in list(rem.items()):
                s = str(at_expr).strip() if isinstance(at_expr, str) else ''
                me = self.EVENT_TIME.match(s) if s else None
                if me and me['name'] in rem:
                    continue
                t_val = self.time(at_expr, where) + off
                self.events[name] = {
                    't': float(t_val), 'pending': False, 'offset': off,
                    'layers': set(lset), 'explicit_layers': explicit,
                    'collide_pair': set(), 'auto_layers': set(), 'poses': set(),
                    'window_frames': win_f, 'where': where, 'collide': None,
                }
                del rem[name]
                progressed = True
            if not progressed:
                cyc = ', '.join(rem)
                for name, (_, _, lset, explicit, win_f, where) in rem.items():
                    self.issue('error', f'события ссылаются друг на друга по кругу ({cyc})', where)
                    self.events[name] = {
                        't': 0.0, 'pending': False, 'offset': 0.0,
                        'layers': set(lset), 'explicit_layers': explicit,
                        'collide_pair': set(), 'auto_layers': set(), 'poses': set(),
                        'window_frames': win_f, 'where': where, 'collide': None,
                    }
                break

    def _find_trajectory_contact(self, La, Lb, t0, t1, occurrence=1, distance=0.0, mode='box'):
        """Continuous sub-frame segment collision check across [t0, t1] so fast objects crossing between two frames
        are never missed → exact contact timestamp `t_hit` or None."""
        from .render import bbox, _pre_cam_world_xy, content_size, place
        if t1 <= t0:
            return None
        step = 1.0 / max(self.fps, 30.0)
        n_steps = max(1, int(math.ceil((t1 - t0) / step)))
        dt = (t1 - t0) / n_steps

        def box_at(L, tau):
            return bbox(self, L, tau)

        def center_rad(L, tau):
            p = place(self, L, tau)
            if p is None:
                return None, 0.0
            w, h = content_size(self, L, tau)
            return (float(p[0]), float(p[1])), 0.25 * (w + h) * abs(float(p[2]))

        def touching_at(tau, eff_r):
            if mode == 'box':
                ba, bb = box_at(La, tau), box_at(Lb, tau)
                if ba is None or bb is None:
                    return False
                return (ba[0] - bb[2] <= distance and bb[0] - ba[2] <= distance
                        and ba[1] - bb[3] <= distance and bb[1] - ba[3] <= distance)
            ca, _ = center_rad(La, tau)
            cb, _ = center_rad(Lb, tau)
            if ca is None or cb is None:
                return False
            return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= eff_r

        hits = 0
        was_touching = False
        for k in range(n_steps):
            ta = t0 + k * dt
            tb = min(t1, ta + dt)
            if tb <= ta + 1e-9:
                continue
            iv_u, eff_r = None, distance
            if mode == 'box':
                ba0, bb0 = box_at(La, ta), box_at(Lb, ta)
                ba1, bb1 = box_at(La, tb), box_at(Lb, tb)
                if ba0 is None or bb0 is None or ba1 is None or bb1 is None:
                    was_touching = False
                    continue
                iv_u = _swept_box_interval(ba0, bb0, ba1, bb1, distance)
            else:
                ca0, ra0 = center_rad(La, ta)
                cb0, rb0 = center_rad(Lb, ta)
                ca1, _ = center_rad(La, tb)
                cb1, _ = center_rad(Lb, tb)
                if ca0 is None or cb0 is None or ca1 is None or cb1 is None:
                    was_touching = False
                    continue
                eff_r = distance if distance > 0 else (ra0 + rb0)
                iv_u = _swept_disc_interval(ca0, cb0, ca1, cb1, eff_r)
            if iv_u is None:
                was_touching = False
                continue
            u_en, u_ex = iv_u
            if not was_touching or u_en > 1e-5:
                hits += 1
                if hits == occurrence:
                    if u_en <= 1e-7 and touching_at(ta, eff_r):
                        return float(ta)
                    # Bisect between `ta` (outside) and `t_mid` (inside the swept contact chord) for curved trajectories
                    t_lo = ta
                    t_hi = ta + 0.5 * (u_en + u_ex) * (tb - ta)
                    if touching_at(t_hi, eff_r):
                        for _ in range(12):
                            tm = 0.5 * (t_lo + t_hi)
                            if touching_at(tm, eff_r):
                                t_hi = tm
                            else:
                                t_lo = tm
                        return float(t_hi)
                    return float(ta + u_en * (tb - ta))
            was_touching = (u_ex >= 1.0 - 1e-5)
        return None

    def _finalize_collide_events(self, f_raw, listed, masks, ids):
        """Solve all `collide: [a, b]` events on the built trajectories, then refresh only the properties/layers/audio/poses
        that referenced those pending events."""
        for name, ev in self.events.items():
            if not ev.get('pending'):
                continue
            la, lb, btw, occ, dist, mode = ev['collide']
            where = ev['where']
            if la not in self._by_id:
                self.issue('error', f'collide: нет слоя «{la}» в этой композиции', where, la, ids)
                ev['pending'] = False
                continue
            if lb not in self._by_id:
                self.issue('error', f'collide: нет слоя «{lb}» в этой композиции', where, lb, ids)
                ev['pending'] = False
                continue
            if la in self._touched_pending_events or lb in self._touched_pending_events:
                # Allowed only if it was an inner puppet pin/pose rather than outer placement; warn if self-referential
                pass
            La, Lb = self._by_id[la], self._by_id[lb]
            if btw is not None:
                t0, t1 = self.time(btw[0], f'{where}.between'), self.time(btw[1], f'{where}.between')
            else:
                t0 = max(0.0, La['in'], Lb['in'])
                t1 = min(self.duration, La['out'], Lb['out'])
            t_hit = self._find_trajectory_contact(La, Lb, t0, t1, occ, dist, mode)
            ev['pending'] = False
            if t_hit is None:
                self.issue('warn', f'событие «{name}»: траектории «{la}» и «{lb}» не пересекаются на [{t0:.2f}, {t1:.2f}] с', where)
                ev['t'] = float(t0 + ev['offset'])
            else:
                ev['t'] = float(t_hit + ev['offset'])

        from .render import _MEMO
        _MEMO.clear()
        self.__dict__.pop('_phys_cache', None)
        touched = set(self._touched_pending_events)
        self._touched_pending_events.clear()
        if not touched:
            return
        if any(w == 'audio' for w in touched):
            self.audio = [self.parse_audio(a, i) for i, a in enumerate(f_raw.get('audio', []))]
        if any(w == 'vars' for w in touched):
            self.vars = {str(k): self.param(v, f'vars.{k}') for k, v in (f_raw.get('vars') or {}).items()}
            for v in self.vars.values():
                if isinstance(v, Prop):
                    v.film = self
        if any(w == 'lights' for w in touched):
            self.lights = self._parse_lights(f_raw.get('lights') or {})
        if any(w == 'poses' for w in touched):
            prev_poses = self.poses
            self.poses = self.parse_poses(f_raw.get('poses') or {})
            for pname, pbody in prev_poses.items():
                if pname not in self.poses:
                    self.poses[pname] = pbody
                else:
                    for dk, dv in pbody['defaults'].items():
                        if dk not in self.poses[pname]['defaults']:
                            self.poses[pname]['defaults'][dk] = dv
                            self.poses[pname]['tracks'].setdefault(dk, [])
        layer_ids = {w for w in touched if w in self._by_id}
        if layer_ids:
            raw_map = dict(listed)
            self._links = [x for x in self._links if x[0].split('.')[0] not in layer_ids]
            self._ik_targets = [x for x in self._ik_targets if x[1] not in layer_ids]
            self._mattes = [x for x in self._mattes if x[0] not in layer_ids]
            self._maps = [x for x in self._maps if x[0] not in layer_ids]
            self._parents = [x for x in self._parents if x[0] not in layer_ids]
            for idx_l, old_L in enumerate(self.layers):
                lid = old_L['id']
                if lid in layer_ids and lid in raw_map:
                    new_L = self.parse_layer(lid, raw_map[lid])
                    if lid in masks:
                        new_L['mask_of'] = masks[lid]
                    self.layers[idx_l] = new_L
            self._by_id = {L['id']: L for L in self.layers}
            self._wire_parents(ids)
            self._apply_group_layouts()
            self.camera = next((L for L in self.layers if L['type'] == 'camera'), None)

    def _find_event(self, name):
        f = self
        while f is not None:
            ev = getattr(f, 'events', {}).get(name)
            if ev is not None:
                return ev
            f = f._parent_film
        return None

    def _known_events(self):
        out, f = set(), self
        while f is not None:
            out |= set(getattr(f, 'events', {}))
            f = f._parent_film
        return out

    def _note_event_ref(self, ev, where):
        if not where:
            return
        head = where.split('.')[0]
        if head == 'film':
            parts = where.split('.')
            if len(parts) >= 3 and parts[1] == 'poses':
                ev['poses'].add(parts[2])
            if ev.get('pending') and len(parts) >= 2 and parts[1] in ('audio', 'poses'):
                self._touched_pending_events.add(parts[1])
        elif head == 'vars':
            if ev.get('pending'):
                self._touched_pending_events.add('vars')
        elif head == 'lights':
            if ev.get('pending'):
                self._touched_pending_events.add('lights')
        else:
            ev['auto_layers'].add(head)
            if ev.get('pending'):
                self._touched_pending_events.add(head)

    LIGHT_KEYS = {'at', 'layer', 'anchor', 'offset', 'z', 'pos3d', 'color', 'intensity', 'radius'}

    def _parse_lights(self, raw_lights):
        """Parse shared `film.lights` usable simultaneously by 2.5D `relight` and 3D `scene3d` (`use_film_lights`)."""
        out = {}
        if not raw_lights:
            return out
        if not isinstance(raw_lights, dict):
            self.issue('error', 'film.lights: нужен словарь {имя: {at: [x, y] | layer, z: 140, color: "#22ff99", intensity: 1.2, radius: 360}}', 'film.lights')
            return out
        for raw_name, spec in raw_lights.items():
            name = str(raw_name).strip()
            where = f'lights.{name}'
            if not isinstance(spec, dict):
                self.issue('error', 'источник в film.lights должен быть словарём', where)
                continue
            for k in spec:
                if k not in self.LIGHT_KEYS:
                    self.issue('error', f'неизвестное поле «{k}» в film.lights; есть {", ".join(sorted(self.LIGHT_KEYS))}', where, k, self.LIGHT_KEYS)
            lay = str(spec['layer']).strip() if 'layer' in spec and spec['layer'] is not None else None
            at_raw = spec.get('at')
            p_at = None
            if isinstance(at_raw, str) and not at_raw.startswith('=') and lay is None:
                lay = at_raw.strip()
            elif at_raw is not None:
                p_at = self.prop(at_raw, f'{where}.at', 2)
            p_an = self.prop(spec['anchor'], f'{where}.anchor', 2) if 'anchor' in spec else None
            p_of = self.prop(spec.get('offset', [0.0, 0.0]), f'{where}.offset', 2)
            p_z = self.prop(spec.get('z', 140.0), f'{where}.z')
            p_3d = self.prop(spec['pos3d'], f'{where}.pos3d', 3) if 'pos3d' in spec else None
            p_int = self.prop(spec.get('intensity', 1.2), f'{where}.intensity')
            p_rad = self.prop(spec.get('radius', 360.0), f'{where}.radius')
            col_rgb = color(spec.get('color', '#ffffff'))
            for pr in (p_at, p_an, p_of, p_z, p_3d, p_int, p_rad):
                if isinstance(pr, Prop):
                    pr.film, pr.t_in = self, 0.0
            out[name] = {
                'name': name, 'layer': lay, 'at': p_at, 'anchor': p_an, 'offset': p_of,
                'z': p_z, 'pos3d': p_3d, 'color': col_rgb, 'intensity': p_int, 'radius': p_rad,
                'where': where,
            }
        return out

    def _find_light(self, name):
        f = self
        while f is not None:
            lt = getattr(f, 'lights', {}).get(name)
            if lt is not None:
                return f, lt
            f = f._parent_film
        return None, None

    def eval_light(self, name, t):
        from .render import layer_point_world
        owner, lt = self._find_light(name)
        if lt is None:
            return None
        ox, oy = lt['offset'].at(t)
        if lt['layer'] is not None and lt['layer'] in owner._by_id:
            B = owner._by_id[lt['layer']]
            at_v = lt['at'].at(t) if lt['at'] is not None else None
            an_v = lt['anchor'].at(t) if lt['anchor'] is not None else None
            wx, wy = layer_point_world(owner, B, t, at=at_v, anchor_uv=an_v, offset=(ox, oy))
        elif lt['at'] is not None:
            pt = lt['at'].at(t)
            wx, wy = float(pt[0]) + ox, float(pt[1]) + oy
        else:
            wx, wy = owner.W * 0.5 + ox, owner.H * 0.5 + oy
        return {
            'name': name,
            'xy': (float(wx), float(wy)),
            'z': float(lt['z'].at(t)),
            'pos3d': tuple(float(c) for c in lt['pos3d'].at(t)) if lt['pos3d'] is not None else None,
            'color': lt['color'],
            'intensity': max(0.0, float(lt['intensity'].at(t))),
            'radius': max(1.0, float(lt['radius'].at(t))),
            'film_size': (owner.W, owner.H),
        }

    def all_light_names(self):
        out, f = [], self
        while f is not None:
            for k in getattr(f, 'lights', {}):
                if k not in out:
                    out.append(k)
            f = f._parent_film
        return out

    def event_time(self, name):
        ev = self._find_event(name)
        if ev is not None:
            return float(ev['t'])
        raise ValueError(f'формула читает event("{name}"), а в film.events такого события нет')

    def audio_filter(self, chain, where):
        """a sound's filter chain, checked: named ffmpeg filters with plain values only (kadr/safe.py)"""
        if not chain:
            return None
        try:
            return _safe.audio_filter(chain)
        except _safe.Refused as e:
            self.issue('error', str(e), where)
            return None

    def may_read(self, p):
        """a film reads the files of its own folder. A film that lies in a folder the user trusts (`kadr trust`; the same
        list a film's plugins are run by) reads anything — it is the user's own work. Otherwise a document from a
        stranger could draw any file of the machine into its frames (a key, a note, a photo) or have it read out in an
        error. A film built in code, with no document, is its author's own"""
        top = self
        while top._parent_film is not None:
            top = top._parent_film
        free = top.__dict__.get('_free')
        if free is None:
            from . import plugins
            free = top._free = top.__dict__.get('_from_data', False) or plugins.trusted(top.dir)
        if free:
            return True
        real = os.path.realpath(p)                             # (a link inside the folder that leads out of it is out of it)
        return any(real == b or real.startswith(b + os.sep) for b in (os.path.realpath(top.dir), os.path.dirname(os.path.realpath(__file__))))

    def resolve(self, p):
        p = os.path.expanduser(str(p))
        p = p if os.path.isabs(p) else os.path.join(self.root, p)
        if not self.may_read(p):
            seen = self.__dict__.setdefault('_refused', set())
            if p not in seen:
                seen.add(p)
                top = self
                while top._parent_film is not None:
                    top = top._parent_film
                self.issue('error', f'файл {p} лежит вне папки фильма, и он не прочитан: фильм из папки, которой не доверено, читает только её. '
                                    f'Если фильм ваш: kadr trust "{top.dir}" (или папку выше, где лежит вся работа) — тогда ему доступно всё, и свой код тоже', 'film')
            return os.path.join(self.dir, '.вне папки фильма', os.path.basename(p))
        return p

    def issue(self, level, msg, where='', key=None, choices=None):
        if key is not None and choices:
            near = difflib.get_close_matches(str(key), sorted(choices), n=1)
            if near:
                msg += f' (может быть, {near[0]}?)'
        self.issues.append(Issue(level, msg, where))

    def resolve_fonts(self, raw_font, weight=None, lid='', fallback_on_err=False):
        """resolve relative font files against film.root (enforcing may_read), validate existence, and attach #wght="""
        from .render import font_file
        items = [str(x) for x in (raw_font if isinstance(raw_font, list) else [raw_font])]
        out = []
        for raw in items:
            path, sep, axes = raw.partition('#')
            looks_path = ('/' in path or '\\' in path or path.lower().endswith(('.ttf', '.otf', '.ttc')))
            if not os.path.isabs(path) and (looks_path or os.path.isfile(os.path.join(self.root, path))):
                path = self.resolve(path)
            elif os.path.isabs(path):
                if not self.may_read(path) and not any(os.path.realpath(path).startswith(os.path.realpath(d) + os.sep) for d in ('C:/Windows/Fonts', '/System/Library/Fonts', '/Library/Fonts', '/usr/share/fonts', '/usr/local/share/fonts') if os.path.exists(d)):
                    path = self.resolve(path)
            try:
                font_file(path)
            except (FileNotFoundError, OSError) as e:
                self.issue('error', str(e), lid)
                if fallback_on_err:
                    return 'Arial'
            tag = f'#wght={float(weight):g}' if weight is not None else (f'#{axes}' if sep else '')
            out.append(path + tag)
        return '|'.join(out)

    def _parse_duck_music(self, val, where):
        if val is None or val is False:
            return 0.0
        if val is True:
            return -60.0
        try:
            v = float(val)
            return -abs(v) if v != 0 else 0.0
        except (TypeError, ValueError):
            self.issue('error', 'duck_music: true, false или ослабление в дБ (например -18)', where)
            return 0.0

    ROOM_PRESETS = {
        'tight_studio': {'preset': 'tight_studio', 'mix': 0.10, 'decay': 0.24},
        'small_booth': {'preset': 'small_booth', 'mix': 0.08, 'decay': 0.16},
        'cinema_hall': {'preset': 'cinema_hall', 'mix': 0.16, 'decay': 0.58},
    }

    def _parse_room(self, raw_rm, where):
        if raw_rm is None or raw_rm is False or raw_rm == 'none':
            return None
        if raw_rm is True:
            return dict(self.ROOM_PRESETS['tight_studio'])
        if isinstance(raw_rm, str):
            p = raw_rm.strip()
            if p not in self.ROOM_PRESETS:
                self.issue('error', f'room «{p}»: нужно tight_studio, small_booth или cinema_hall', where, p, set(self.ROOM_PRESETS))
                return None
            return dict(self.ROOM_PRESETS[p])
        if isinstance(raw_rm, dict):
            for k in raw_rm:
                if k not in ('preset', 'mix', 'decay'):
                    self.issue('error', f'неизвестное поле «{k}» в room; есть preset, mix, decay', where, k, {'preset', 'mix', 'decay'})
            p = str(raw_rm.get('preset', 'tight_studio')).strip()
            if p not in self.ROOM_PRESETS:
                self.issue('error', f'room.preset «{p}»: нужно tight_studio, small_booth или cinema_hall', where, p, set(self.ROOM_PRESETS))
                p = 'tight_studio'
            base = self.ROOM_PRESETS[p]
            return {
                'preset': p,
                'mix': max(0.0, min(1.0, float(raw_rm.get('mix', base['mix'])))),
                'decay': max(0.05, min(3.0, float(raw_rm.get('decay', base['decay'])))),
            }
        self.issue('error', 'room: true, false, tight_studio | small_booth | cinema_hall или {preset, mix, decay}', where)
        return None

    def parse_audio(self, a, i):
        where = f'film.audio[{i}]'
        for k in a:
            if k not in AUDIO_KEYS:
                self.issue('error', f'неизвестное поле «{k}»', where, k, AUDIO_KEYS)
        src = self.resolve(a['src'])
        exists = os.path.exists(src)
        if not exists:
            self.issue('error', f'нет файла {a["src"]}', where)
        role = a.get('role', 'voice')
        if role not in ('voice', 'music', 'fx'):
            self.issue('error', f'role «{role}»: нужно voice, music или fx', where)
        dflt = {'voice': -17.0, 'music': -32.0, 'fx': None}.get(role)
        start = self.time(a.get('from', 0), where)
        end = self.time(a['to'], where) if 'to' in a else None
        if 'at' in a and 'peak_at' in a:
            self.issue('error', 'у дорожки указаны и at, и peak_at — оставьте одно', where)
        deq = a.get('duck_eq', False)
        duck_eq = -4.0 if deq is True else (0.0 if deq is False or deq is None else -abs(float(deq)))
        segs = self._parse_segments(a.get('segments'), f'{where}.segments') if a.get('segments') is not None else None
        spd_a = float(a.get('speed', 1.0))
        if spd_a <= 0:
            self.issue('error', 'speed должен быть > 0', where)
            spd_a = 1.0
        if 'peak_at' in a:
            target = self.time(a['peak_at'], where)
            off = 0.0
            if segs:
                self.issue('error', 'peak_at и segments вместе не работают: у склейки нет одного пика — поставьте её по at', where)
            elif exists:
                try:
                    off = _sound().peak_offset(src, start, end) / spd_a
                except ValueError as e:
                    self.issue('error', str(e), where)
            at_val = target - off
        else:
            at_val = self.time(a.get('at', 0), where)
        lof = a.get('loudness_of', 'file')
        if lof not in ('file', 'part'):
            self.issue('error', f'loudness_of «{lof}»: file (по всему файлу, как всегда) или part (по звучащему куску)', where)
        pan_prop = self.prop(a['pan'], f'{where}.pan') if 'pan' in a and a['pan'] is not None else None
        if isinstance(pan_prop, Prop):
            pan_prop.film, pan_prop.t_in = self, at_val
        pan_to = str(a['pan_to']).strip() if a.get('pan_to') is not None else None
        if 'room' in a:
            rm_cfg = self._parse_room(a['room'], f'{where}.room')
        else:
            rm_cfg = dict(self.room) if (getattr(self, 'room', None) is not None and role in ('voice', 'fx')) else None
        return dict(id=str(a['id']) if a.get('id') is not None else None,   # a name for formulas and sound layers: amp("id")
                    mute=bool(a.get('mute', False)),            # heard by formulas and sound layers, not put into the film's sound
                    src=src, role=role, at=at_val, start=start,
                    end=end, segments=segs, speed=spd_a, crossfade=max(0.0, float(a.get('crossfade', 0.012))),
                    volume=float(a.get('volume', 0)),
                    loudness=a.get('loudness', dflt), loudness_of=lof, max_gain=float(a.get('max_gain', 99)),
                    duck=float(a.get('duck', -6 if role == 'music' else 0)),
                    duck_eq=duck_eq, duck_music=self._parse_duck_music(a.get('duck_music'), where),
                    fade_in=float(a.get('fade_in', 0)), fade_out=float(a.get('fade_out', 0)), where=where,
                    pan=pan_prop, pan_to=pan_to, room=rm_cfg,
                    audio_filter=self.audio_filter(a.get('audio_filter'), where))       # any ffmpeg audio filter chain: eq, compressor, echo, pitch…

    def _parse_segments(self, raw_segs, where):
        if not isinstance(raw_segs, (list, tuple)) or not raw_segs:
            self.issue('error', 'segments: нужен непустой список пар [[от, до], …] в секундах исходника', where)
            return None
        out = []
        for idx, pair in enumerate(raw_segs):
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                self.issue('error', f'segments[{idx}]: нужна пара [от, до] в секундах исходника', where)
                continue
            try:
                s0, s1 = float(pair[0]), float(pair[1])
            except (TypeError, ValueError):
                self.issue('error', f'segments[{idx}]: границы должны быть числами секунд исходника', where)
                continue
            if s0 < 0 or s1 <= s0 + 0.005:
                self.issue('error', f'segments[{idx}]: [{s0}, {s1}] — конец сегмента должен быть больше начала (≥ 0)', where)
                continue
            out.append((s0, s1))
        return tuple(out) if out else None

    @staticmethod
    def _auto_segments_end(raw):
        best = 0.0
        for L in (raw.get('layers') or []):
            if isinstance(L, dict) and L.get('type') == 'video' and isinstance(L.get('segments'), (list, tuple)):
                try:
                    t_in = float(L.get('in', 0.0))
                    spd = max(1e-6, float(L.get('speed', 1.0)))
                    tot = sum(max(0.0, float(b) - float(a)) for a, b in L['segments'] if isinstance(a, (int, float)) and isinstance(b, (int, float)))
                    best = max(best, t_in + tot / spd)
                except Exception:
                    pass
        return best

    def _remap_words_from_raw(self, words, target_id, raw):
        """Map raw-source Whisper/Groq words [(norm, s, e, txt)] onto the edited film timeline of layer/audio `target_id`
        (`segments` + `speed` + `in`/`at` + `from`), dropping words that fall inside cut-out pauses or bad takes."""
        src_entry, is_audio = None, False
        for L in (raw.get('layers') or []):
            if isinstance(L, dict) and str(L.get('id', '')) == target_id:
                src_entry = L
                break
        if src_entry is None:
            for A in ((raw.get('film') or {}).get('audio') or []):
                if isinstance(A, dict) and str(A.get('id', '')) == target_id:
                    src_entry, is_audio = A, True
                    break
        if src_entry is None:
            self.issue('error', f'film.words_of: слой «{target_id}» не найден среди layers и film.audio — слова остались по времени исходника '
                                f'(слой, который рисует shots или стиль, здесь указать нельзя)', 'film.words_of')
            return words
        try:
            t_in = float(src_entry.get('at' if is_audio else 'in', 0.0))
            spd = max(1e-6, float(src_entry.get('speed', 1.0)))
            raw_segs = src_entry.get('segments')
            if isinstance(raw_segs, (list, tuple)) and raw_segs:
                segs = [(float(a), float(b)) for a, b in raw_segs if float(b) > float(a)]
            else:
                s0 = float(src_entry.get('from', 0.0))
                s1 = float(src_entry.get('to' if is_audio else 'until', 1e9) or 1e9)
                segs = [(s0, s1)]
        except (TypeError, ValueError):
            self.issue('error', f'film.words_of: у «{target_id}» начало, speed и segments должны быть числами (не word:… и не event:…) — по ним и '
                                f'считается время слов', 'film.words_of')
            return words
        if not segs:
            return words
        cum = []
        acc = 0.0
        for a, b in segs:
            cum.append((a, b, acc))
            acc += (b - a)
        mapped = []
        for nw, ws, we, raw_w in words:
            mid = 0.5 * (ws + we)
            for a, b, before in cum:
                # Allow 40 ms tolerance at segment borders so words right on a cut edge aren't dropped
                if a - 0.04 <= mid <= b + 0.04:
                    ns = t_in + (before + max(0.0, min(b - a, ws - a))) / spd
                    ne = t_in + (before + max(0.01, min(b - a, we - a))) / spd
                    if ne > ns:
                        mapped.append((nw, round(ns, 4), round(ne, 4), raw_w))
                    break
        return mapped

    # ---------- words ----------
    def load_words(self, src):
        if not src:
            return []
        near = os.path.join(self.dir, os.path.expanduser(src))             # timings usually sit next to the document
        p = near if os.path.exists(near) and self.may_read(near) else self.resolve(src)
        if not os.path.exists(p):
            self.issue('error', f'нет файла таймингов слов {src}', 'film.words')
            return []
        d = json.load(open(p, encoding='utf-8'))
        d = d.get('words', d) if isinstance(d, dict) else d
        # Whisper's {word, start, end} or the reels' words.json {w, t, e}
        d = [{'word': w['w'], 'start': w['t'], 'end': w['e']} if 'w' in w else w for w in d]
        return [(norm_word(w['word']), float(w['start']), float(w['end']), w['word'].strip()) for w in d if norm_word(w['word'])]

    def word_near(self, t):
        """the voice-over word spoken at (or last before) t — context for reports"""
        best = None
        for w, s, e, raw in self.words:
            if s <= t + 1e-6:
                best = raw
        return best

    # ---------- time ----------
    TIME = re.compile(r'^word:(?P<w>[^#.+\-]+)(?:#(?P<n>\d+))?(?P<end>\.end)?(?P<off>[+\-]\d+(?:\.\d+)?)?$')
    EVENT_TIME = re.compile(r'^event:(?P<name>[^\s+\-]+)\s*(?:(?P<sign>[+\-])\s*(?P<val>\d+(?:\.\d+)?)(?P<unit>[fs])?)?$')

    def time(self, expr, where=''):
        if isinstance(expr, (int, float)):
            return float(expr)
        s = str(expr).strip()
        try:
            return float(s.rstrip('s'))
        except ValueError:
            pass
        me = self.EVENT_TIME.match(s)
        if me:
            ename = me['name']
            ev = self._find_event(ename)
            if ev is None and not hasattr(self, 'events'):     # film.duration and shots are read before the events
                self.issue('error', f'«{s}»: длительность фильма и shots считаются раньше событий — здесь нужны секунды или word:…', where)
                return 0.0
            if ev is None:
                self.issue('error', f'«{s}»: в film.events нет события «{ename}»', where, ename, self._known_events())
                return 0.0
            self._note_event_ref(ev, where)
            off = 0.0
            if me['val'] is not None:
                mag = float(me['val'])
                if me['unit'] == 'f':
                    mag /= self.fps
                off = mag if me['sign'] == '+' else -mag
            return float(ev['t']) + off
        mb = re.match(r'^beat:(?:(?P<src>[A-Za-z_][\w.-]*):)?(?P<n>\d+(?:\.\d+)?)(?P<off>[+-]\d*\.?\d+)?$', s)
        if mb:                                                 # on the music's beat: beat:5, beat:8.5, beat:5+0.1, beat:intro:3
            try:
                rows = _sound().beats_of(self, mb['src'])[1]
            except ValueError as e:
                self.issue('error', f'«{s}»: {e}', where)
                return 0.0
            n = float(mb['n'])
            if len(rows) < 2 or n < 1 or n > len(rows):
                self.issue('error', f'«{s}»: в музыке {len(rows)} битов' if len(rows) >= 2 else f'«{s}»: в музыке не слышно ровного бита', where)
                return 0.0
            return float(np_interp(n, rows)) + float(mb['off'] or 0)
        m = self.TIME.match(s)
        if not m:
            self.issue('error', f'не понимаю время «{s}»: нужно число секунд, event:имя[±сек|±N f] или word:слово[#n][.end][±сек]', where)
            return 0.0
        if not self.words:
            self.issue('error', f'«{s}»: у фильма нет film.words — словам не к чему привязаться', where)
            return 0.0
        w, n = norm_word(m['w']), int(m['n'] or 1)
        hits = [x for x in self.words if x[0] == w]
        if len(hits) < n:
            near = difflib.get_close_matches(w, sorted({x[0] for x in self.words}), n=3)
            have = f'есть {len(hits)} вхождений' if hits else 'такого слова нет в озвучке'
            self.issue('error', f'«{s}»: {have}' + (f'; похожие: {", ".join(near)}' if near and not hits else ''), where)
            return 0.0
        _, st, en, _ = hits[n - 1]
        return (en if m['end'] else st) + float(m['off'] or 0)

    # ---------- properties ----------
    def prop(self, v, where, dim=None):
        """constant or {time: value, ..., ease: kind}; a key's value may be {v: value, ease: kind} for its own segment"""
        def val(x):
            if isinstance(x, (list, tuple)):
                try:
                    x = tuple(float(c) for c in x)
                except (TypeError, ValueError):                # [{0: …, 2: …}, 5]: keys inside a list
                    self.issue('error', 'в списке должны быть числа; ключи пишутся на всё свойство целиком: {0: [x, y], 2: [x, y]}, а не внутри списка', where)
                    return tuple(0.0 for _ in x)
                if dim and len(x) != dim:
                    self.issue('error', f'нужно {dim} числа, а не {len(x)}', where)
                return x
            try:
                return float(x)
            except (TypeError, ValueError):
                self.issue('error', f'нужно число, а не «{x}»', where)
                return 0.0

        if isinstance(v, (list, tuple)) and any(isinstance(c, str) and c.startswith('=') for c in v):
            if dim and len(v) != dim:
                self.issue('error', f'нужно {dim} числа, а не {len(v)}', where)
            parts = [f'({c[1:]})' if isinstance(c, str) and c.startswith('=') else repr(float(c)) for c in v]
            v = '=[' + ', '.join(parts) + ']'
        if isinstance(v, str) and v.startswith('='):
            src = re.sub(r'wiggle\(([^)]*)\)', r'wiggle(\1, t=t)', v[1:])     # wiggle needs the frame's time
            try:
                p = Prop(expr=_safe.compile_formula(src, where))     # a formula only counts: kadr/safe.py
                heard = re.search(r'(?<![\w.])(amp|band|track)\(', src) is not None
                has_ev = re.search(r'(?<![\w.])(event|impulse)\(', src) is not None
                if 'layer(' in src or 'follow(' in src or 'var(' in src or 'pose(' in src or heard or has_ev:  # checked when every layer is known (check_links)
                    self._links.append((where, src))
                if has_ev:
                    for _, ename in re.findall(r'''(?<![\w.])(?:event|impulse)\(\s*(['"])(.+?)\1''', src):
                        ev = self._find_event(ename)
                        if ev is not None:
                            self._note_event_ref(ev, where)
                if heard:                                      # a layer that jumps with a sound or rides footage is meant to (kadr check: not a jerk)
                    self.__dict__.setdefault('sound_driven', set()).add(where.split('.')[0])
                return p
            except SyntaxError as e:
                self.issue('error', f'формула «{v}» не разбирается: {e.msg}', where)
            except _safe.Refused as e:
                self.issue('error', f'формула «{v}»: {e}', where)
                return Prop(value=0.0)
        if not isinstance(v, dict):
            return Prop(value=val(v))
        has_global_arc = 'arc' in v or 'bounces' in v
        default = v.get('ease', 'linear' if has_global_arc else 'inOut')
        if isinstance(default, list):
            default = tuple(map(float, default))
        elif default not in EASES and not EASE_POW.match(str(default)):
            self.issue('error', f'неизвестный ease «{default}»', where, default, EASES)
        g_arc = v.get('arc')
        g_bounces = int(v.get('bounces', 0) or 0)
        g_decay = float(v.get('bounce_decay', 0.45))
        keys = []
        for k, x in v.items():
            if k in ('ease', 'arc', 'bounces', 'bounce_decay'):
                continue
            e, s_arc, s_bnc, s_dec = default, g_arc, g_bounces, g_decay
            if isinstance(x, dict):
                has_s_arc = 'arc' in x or 'bounces' in x
                e = x.get('ease', 'linear' if (has_s_arc and 'ease' not in v) else default)
                if isinstance(e, list):
                    e = tuple(map(float, e))
                elif e not in EASES and not EASE_POW.match(str(e)):
                    self.issue('error', f'неизвестный ease «{e}» на ключе {k}', where, e, EASES)
                    e = default
                s_arc = x.get('arc', g_arc)
                s_bnc = int(x.get('bounces', g_bounces) or 0)
                s_dec = float(x.get('bounce_decay', g_decay))
                x = x.get('v')
            acfg = None
            if s_arc is not None or s_bnc > 0:
                if isinstance(s_arc, (list, tuple)):
                    aval = tuple(float(c) for c in s_arc)
                else:
                    aval = float(0.0 if s_arc is None else s_arc)
                acfg = (aval, s_bnc, s_dec)
            keys.append((self.time(k, where), val(x), e, acfg) if acfg is not None else (self.time(k, where), val(x), e))
        keys.sort(key=lambda k: k[0])
        btimes = []
        for a, b in zip(keys, keys[1:]):
            if abs(a[0] - b[0]) < 1e-9:
                self.issue('error', f'два ключа на одном времени {a[0]:.2f} с', where)
            if len(a) > 3 and a[3] is not None:
                aval, sbnc, sdec = a[3]
                has_arc = any(abs(c) > 1e-6 for c in aval) if isinstance(aval, tuple) else abs(aval) > 1e-6
                if has_arc:
                    btimes.extend((a[0], b[0]))
                if sbnc > 0:
                    btimes.extend(_bounce_impact_times(a[0], b[0], sbnc, sdec))
        return Prop(keys=keys, bounce_times=btimes) if keys else Prop(value=None)

    def parse_layer(self, lid, L):
        from . import plugins
        t = L.get('type')
        custom = plugins.LAYER_TYPES.get(t)
        if t == 'shader':                                      # a layer its own shader draws: src | code, params, size
            sh = self.shader_of(L, lid, lid, COMMON | {'size', 'id'})
            if sh is None:
                return dict(id=lid, type='solid')
            from . import shader as _sh
            custom = (_sh.layer_fn(sh), sh.defaults(), 'gpu')
        if custom and custom[2] == 'gpu':
            for k in custom[1]:
                if k in COMMON or k in ('size', 'src', 'code'):
                    self.issue('error', f'шейдер слоя: параметр «{k}» называется как свойство слоя — дайте другое имя', lid)
        if t not in TYPES and not custom:
            self.issue('error', f'неизвестный type «{t}»', lid, t, set(TYPES) | set(plugins.LAYER_TYPES) | {'shader'})
            return dict(id=lid, type='solid')
        allowed = TYPES[t] if not custom else COMMON | {'size'} | set(custom[1]) | ({'src', 'code'} if t == 'shader' else set())
        for k in L:
            if k not in allowed:
                self.issue('error', f'у слоя {t} нет свойства «{k}»', lid, k, allowed)
        out = dict(id=lid, type=t, raw=L, parent=self)
        out['in'] = self.time(L['in'], lid) if 'in' in L else 0.0
        if 'out' in L:
            out['out'] = self.time(L['out'], lid)
        elif t == 'video' and isinstance(L.get('segments'), (list, tuple)) and L['segments']:
            try:
                spd_ = max(1e-6, float(L.get('speed', 1.0)))
                sdur = sum(max(0.0, float(b) - float(a)) for a, b in L['segments']) / spd_
                out['out'] = out['in'] + sdur
            except Exception:
                out['out'] = math.inf if getattr(self, '_open_end', False) else self.duration
        else:
            out['out'] = math.inf if getattr(self, '_open_end', False) else self.duration
        ec = L.get('echo')                                     # After Effects' Echo: the layer as it was a moment ago, under itself
        out['echo'] = None
        if ec is not None:
            ec = {'count': ec} if not isinstance(ec, dict) else ec
            for k in ec:
                if k not in ('count', 'step', 'decay'):
                    self.issue('error', f'echo: нет поля «{k}»', lid, k, {'count', 'step', 'decay'})
            out['echo'] = {'count': self.prop(ec.get('count', 4), f'{lid}.echo.count'), 'step': self.prop(ec.get('step', 2 / self.fps), f'{lid}.echo.step'),
                           'decay': self.prop(ec.get('decay', 0.6), f'{lid}.echo.decay')}
        out['posterize'] = float(L['posterize']) if L.get('posterize') else None   # Posterize Time: the layer moves at this fps
        out['visible'] = bool(L.get('visible', True))        # false: not drawn itself (and nothing parented to it) — it
        out['blend'] = L.get('blend', 'normal')              # still works as a map, a matte or a parent
        if out['blend'] not in BLENDS:
            self.issue('error', f'blend «{out["blend"]}»', lid, out['blend'], BLENDS)
        out['fade_in'] = float(L.get('fade_in', 0))
        out['fade_out'] = float(L.get('fade_out', 0))
        for k in ('wipe_in', 'wipe_out'):
            w = L.get(k)
            if w is not None:
                w = w if isinstance(w, dict) else {'dur': w}
                side = w.get('from', 'left')
                if side not in SIDES:
                    self.issue('error', f'{k}.from «{side}»: нужно left, right, top или bottom', lid)
                w = dict(dur=float(w.get('dur', 0.5)), side=side)
            out[k] = w
        if t == 'camera':
            out['position'] = self.prop(L.get('position', [0, 0, 0]), f'{lid}.position', 3)
            out['target'], out['target_layer'], out['target_pin'], out['target_offset'] = None, None, None, (0.0, 0.0)
            if 'target' in L and L['target'] is not None:
                tg = L['target']
                if isinstance(tg, str) and not tg.startswith('='):
                    out['target_layer'] = tg.strip()
                elif isinstance(tg, dict) and 'layer' in tg:
                    for k_ in tg:
                        if k_ not in ('layer', 'pin', 'offset'):
                            self.issue('error', f'camera.target: неизвестное поле «{k_}»; есть layer, pin, offset', f'{lid}.target')
                    out['target_layer'] = str(tg['layer']).strip()
                    out['target_pin'] = str(tg['pin']).strip() if tg.get('pin') else None
                    if 'offset' in tg and isinstance(tg['offset'], (list, tuple)) and len(tg['offset']) == 2:
                        out['target_offset'] = (float(tg['offset'][0]), float(tg['offset'][1]))
                else:
                    out['target'] = self.prop(tg, f'{lid}.target')
            dz = L.get('deadzone', 0.0)
            if isinstance(dz, (list, tuple)) and len(dz) == 2:
                out['deadzone'] = (max(0.0, float(dz[0])), max(0.0, float(dz[1])))
            else:
                vdz = max(0.0, float(dz or 0.0))
                out['deadzone'] = (vdz, vdz)
            out['max_speed'] = max(1.0, float(L['max_speed'])) if L.get('max_speed') is not None else None
            out['max_accel'] = max(1.0, float(L['max_accel'])) if L.get('max_accel') is not None else None
            out['zoom'] = self.prop(L.get('zoom', 1000), f'{lid}.zoom')
            out['focus'] = self.prop(L['focus'], f'{lid}.focus') if 'focus' in L else None
            ft_raw = L.get('focus_target')
            out['focus_cues'] = None
            if ft_raw is not None:
                cues = []
                if isinstance(ft_raw, (str, int, float)):
                    cues.append((0.0, ft_raw if isinstance(ft_raw, (int, float)) else str(ft_raw).strip()))
                elif isinstance(ft_raw, dict):
                    for kt, vt in ft_raw.items():
                        cues.append((self.time(kt, f'{lid}.focus_target'), vt if isinstance(vt, (int, float)) else str(vt).strip()))
                    cues.sort(key=lambda x: x[0])
                else:
                    self.issue('error', 'camera.focus_target: имя слоя или словарь переключений {время: слой}', f'{lid}.focus_target')
                out['focus_cues'] = tuple(cues) if cues else None
            out['focus_lag'] = max(0.0, float(L.get('focus_lag', 0.25 if out['focus_cues'] and len(out['focus_cues']) > 1 else 0.0)))
            out['breathing'] = float(L.get('breathing', 0.0))
            out['aperture'] = self.prop(L.get('aperture', 0), f'{lid}.aperture')
            out['max_blur'] = float(L.get('max_blur', 48))
            bk = L.get('bokeh')
            if bk is True:
                out['bokeh'] = {'anamorphic': 1.33, 'highlights': 1.6, 'threshold': 0.68}
            elif isinstance(bk, dict):
                for k_ in bk:
                    if k_ not in ('anamorphic', 'highlights', 'threshold'):
                        self.issue('error', f'camera.bokeh.{k_}: есть anamorphic, highlights, threshold', f'{lid}.bokeh')
                out['bokeh'] = {
                    'anamorphic': max(0.5, float(bk.get('anamorphic', 1.33))),
                    'highlights': max(0.0, float(bk.get('highlights', 1.6))),
                    'threshold': min(0.99, max(0.0, float(bk.get('threshold', 0.68)))),
                }
            else:
                out['bokeh'] = None
            return self.stamp_in(out)
        out['clip_effects'] = bool(L.get('clip_effects', True))
        out['z'] = self.prop(L['z'], f'{lid}.z') if 'z' in L else None
        default_pos = [0, 0] if ('z' in L or t == 'shape') else ([self.W / 2, self.H * 0.9] if t == 'captions' else [self.W / 2, self.H / 2])
        if t == 'group':                                       # a group's children live in frame px; it turns around `anchor`
            out['pivot'] = self.prop(L.get('anchor', [self.W / 2, self.H / 2]), f'{lid}.anchor', 2)
            if not out['pivot'].animated and 'z' not in L:
                default_pos = list(out['pivot'].value)
            elif out['pivot'].animated and 'position' not in L:
                self.issue('error', 'у группы с анимированным anchor нужна position', lid)
            lay = L.get('layout')
            out['layout'] = None
            if lay is not None:
                lay = {'dir': str(lay)} if isinstance(lay, str) else lay
                if not isinstance(lay, dict) or any(k not in ('dir', 'gap', 'align') for k in lay):
                    self.issue('error', 'layout: {dir: column | row, gap: px, align: center | left | right | top | bottom}', lid)
                else:
                    d_ = lay.get('dir', 'column')
                    al_ = lay.get('align', 'center')
                    if d_ not in ('column', 'row'):
                        self.issue('error', f'layout.dir «{d_}»: column или row', lid)
                    if al_ not in ('center', 'left', 'right', 'top', 'bottom'):
                        self.issue('error', f'layout.align «{al_}»: center, left, right, top или bottom', lid)
                    out['layout'] = {'dir': d_, 'gap': float(lay.get('gap', 20)), 'align': al_}
        elif t != 'shape' and 'anchor' in L:                   # pivot of scale/rotation in content px (AE anchor point), animatable
            out['pivot'] = self.prop(L['anchor'], f'{lid}.anchor', 2)
        out['position'] = self.prop(L.get('position', default_pos), f'{lid}.position', 2)
        out['shift'] = self.prop(L['shift'], f'{lid}.shift', 2) if 'shift' in L else None
        out['scale'] = self.prop(L.get('scale', 1), f'{lid}.scale')       # a number or [sx, sy] (−1 mirrors)
        out['rotation'] = self.prop(L['rotation'], f'{lid}.rotation') if 'rotation' in L else None
        out['skew'] = self.prop(L['skew'], f'{lid}.skew') if 'skew' in L else None              # degrees, along x
        for k3 in ('rotation_x', 'rotation_y'):               # a 3D turn of the layer's plane (needs no camera)
            out[k3] = self.prop(L[k3], f'{lid}.{k3}') if k3 in L else None
        out['perspective'] = float(L.get('perspective', 2000))  # CSS perspective: eye distance in px
        # CSS perspective-origin: where the eye looks from, content px (default: the anchor the plane turns about)
        out['persp_origin'] = self.prop(L['perspective_origin'], f'{lid}.perspective_origin', 2) if 'perspective_origin' in L else None
        out['backface'] = L.get('backface', 'visible')
        if out['backface'] not in ('visible', 'hidden'):
            self.issue('error', 'backface: visible или hidden', lid)
        if 'parent' in L:
            out['parent_id'] = str(L['parent'])
            self._parents.append((lid, out['parent_id']))
        if 'corner_pin' in L:                                  # the content box's corners pinned to 4 points (parent space)
            out['corner_pin'] = self.prop(_flat_pts(L['corner_pin']), f'{lid}.corner_pin', 8)
        out['mask'] = self.prop(L['mask'], f'{lid}.mask', 4) if 'mask' in L else None   # [x0, y0, x1, y1] frame px, animatable
        out['blur'] = self.prop(L['blur'], f'{lid}.blur') if 'blur' in L else None
        out['blur_space'] = L.get('blur_space', 'frame')      # layer: the blur in the layer's own px, squashed and turned with it (CSS)
        if out['blur_space'] not in ('frame', 'layer'):
            self.issue('error', 'blur_space: frame (размытие в кадре) или layer (сплющивается и поворачивается со слоем, как в CSS)', lid)
        sh = L.get('shadow', t == 'captions')
        out['shadow'] = []                                    # one shadow or a list (CSS: several); blur, offset, opacity animate
        for one in (sh if isinstance(sh, list) else [sh] if sh else []):
            sd = dict(SHADOW, **(one if isinstance(one, dict) else {}))
            if sd.get('space', 'frame') not in ('frame', 'layer'):
                self.issue('error', 'shadow.space: frame (сдвиг в кадре) или layer (сдвиг и размытие поворачиваются и сплющиваются со слоем, как в CSS и AE)', lid)
            out['shadow'].append({'color': color(sd['color']), 'outside': bool(sd.get('outside', False)), 'space': sd.get('space', 'frame'),
                                  'blur': self.prop(sd['blur'], f'{lid}.shadow.blur'), 'opacity': self.prop(sd['opacity'], f'{lid}.shadow.opacity'),
                                  'spread': self.prop(sd.get('spread', 0), f'{lid}.shadow.spread'),   # CSS box-shadow spread: px, < 0 shrinks
                                  'offset': self.prop(list(sd['offset']) if isinstance(sd['offset'], tuple) else sd['offset'], f'{lid}.shadow.offset', 2)})
        out['shadow'] = out['shadow'] or None
        flt = L.get('filter') or {}                            # CSS-like filter on the layer's own picture, animatable
        out['filter'] = [(k, self.prop(v, f'{lid}.filter.{k}')) for k, v in flt.items() if k in GRADE and k != 'balance'] or None
        for k in flt:
            if k not in GRADE or k == 'balance':
                self.issue('error', f'filter.{k}: есть brightness, contrast, saturation, sepia, gamma', lid, k, GRADE)
        out['opacity'] = self.prop(L.get('opacity', 1), f'{lid}.opacity')
        out['pop'] = L.get('pop')                              # «ok»: showing up in one frame is by design (a flash, logo letters): kadr check does not report it
        mt_raw = L.get('matte')                                # track matte (one or a composable stack: cutout + mask + matte)
        mattes = []
        if mt_raw is not None:
            for item in (mt_raw if isinstance(mt_raw, (list, tuple)) else [mt_raw]):
                one = {'src': str(item)} if not isinstance(item, dict) else {'src': str(item.get('src', item.get('layer', ''))), 'mode': item.get('mode', 'alpha')}
                one.setdefault('mode', 'alpha')
                if one['mode'] not in MATTES:
                    self.issue('error', f'matte.mode «{one["mode"]}»', lid, one['mode'], MATTES)
                self._mattes.append((lid, one['src']))
                mattes.append(one)
        pop_raw = L.get('popout')
        out['popout'] = None
        if pop_raw is not None:
            pw = f'{lid}.popout'
            if isinstance(pop_raw, str):
                pop_d = {'frame': pop_raw.strip()}
            elif isinstance(pop_raw, dict):
                pop_d = pop_raw
            else:
                self.issue('error', 'popout: укажите id слоя-рамки или словарь {frame, side, split, feather}', pw)
                pop_d = None
            if pop_d is not None:
                for k in pop_d:
                    if k not in ('frame', 'side', 'split', 'feather'):
                        self.issue('error', f'неизвестное поле «{k}» в popout; есть frame, side, split, feather', pw, k, {'frame', 'side', 'split', 'feather'})
                pfrm = str(pop_d.get('frame', '')).strip()
                pside = str(pop_d.get('side', 'top'))
                if pside not in SIDES:
                    self.issue('error', f'popout.side «{pside}»: нужно top, bottom, left или right', pw, pside, SIDES)
                    pside = 'top'
                psplit = self.prop(pop_d.get('split', 0.45), f'{pw}.split')
                pfth = max(0.0, float(pop_d.get('feather', 4.0)))
                p_entry = {'src': pfrm, 'mode': 'popout', 'side': pside, 'split': psplit, 'feather': pfth}
                out['popout'] = p_entry
                self._mattes.append((lid, pfrm))
                mattes.append(p_entry)
        out['mattes'] = mattes
        out['matte'] = mattes[0] if mattes else None
        shat_raw = L.get('shatter')
        out['shatter'] = None
        if shat_raw is not None and shat_raw is not False:
            sw = f'{lid}.shatter'
            if not isinstance(shat_raw, dict):
                self.issue('error', 'shatter: нужен словарь {at: время | "event:имя", point, space, pieces, impulse, gravity, spin, tumble, depth, side_color, fade, seed}', sw)
            else:
                allowed_sh = {'at', 'point', 'space', 'pieces', 'impulse', 'gravity', 'spin', 'tumble', 'depth', 'side_color', 'fade', 'seed'}
                for k_ in shat_raw:
                    if k_ not in allowed_sh:
                        self.issue('error', f'неизвестное поле «{k_}» в shatter', sw, k_, allowed_sh)
                t_at = self.time(shat_raw.get('at', out['in']), f'{sw}.at')
                pt_raw = shat_raw.get('point')
                pt_layer, pt_prop = None, None
                if isinstance(pt_raw, str) and not pt_raw.startswith('='):
                    pt_layer = pt_raw.strip()
                elif pt_raw is not None:
                    pt_prop = self.prop(pt_raw, f'{sw}.point', 2)
                sp_sh = str(shat_raw.get('space', 'auto')).strip()
                if sp_sh not in ('auto', 'uv', 'layer', 'world'):
                    self.issue('error', f'shatter.space «{sp_sh}»: нужно auto, uv, layer или world', sw)
                    sp_sh = 'auto'
                g_sh = shat_raw.get('gravity', [0.0, 1450.0])
                scol_raw = shat_raw.get('side_color')
                scol = None if scol_raw in (None, 'auto') else color(scol_raw)
                out['shatter'] = {
                    'at': float(t_at),
                    'point': pt_prop,
                    'point_layer': pt_layer,
                    'space': sp_sh,
                    'pieces': max(4, min(160, int(shat_raw.get('pieces', 24)))),
                    'impulse': float(shat_raw.get('impulse', 650.0)),
                    'gravity': (float(g_sh[0]), float(g_sh[1])) if isinstance(g_sh, (list, tuple)) and len(g_sh) >= 2 else (0.0, 1450.0),
                    'spin': float(shat_raw.get('spin', 240.0)),
                    'tumble': float(shat_raw.get('tumble', 3.0)),
                    'depth': max(0.0, float(shat_raw.get('depth', 6.0))),
                    'side_color': scol,
                    'fade': max(0.0, float(shat_raw.get('fade', 0.0))),
                    'seed': int(shat_raw.get('seed', 7)),
                }
        out['effects'] = []
        for n, fx in enumerate(L.get('effects') or []):
            name = fx.get('type') if isinstance(fx, dict) else fx
            got = fx if isinstance(fx, dict) else {}
            d = self.own_shader(got, f'{lid}.effects[{n}]', lid) if name == 'shader' else plugins.EFFECTS.get(name)
            if d is None:
                if name != 'shader':
                    self.issue('error', f'effects[{n}]: нет эффекта «{name}»', lid, name, set(plugins.EFFECTS) | {'shader'})
                continue
            gpu = getattr(d[0], 'kadr_gpu', False)             # a shader (kadr/shader.py): may take `map: <layer id>`
            for k in got:
                if k != 'type' and k not in d[1] and not (gpu and k in ('map', 'src', 'code')):
                    self.issue('error', f'effects[{n}] {name}: нет параметра «{k}»', lid, k, d[1])
            e = {'def': d, 'name': name, 'p': {k: self.param(got.get(k, v), f'{lid}.effects.{name}.{k}') for k, v in d[1].items()}}
            if gpu and isinstance(e['p'].get('file'), str):    # a table the effect reads (a LUT): a file of the film
                if not e['p']['file'] or not os.path.exists(self.resolve(e['p']['file'])):
                    self.issue('error', f'effects[{n}] {name}: нет файла «{e["p"]["file"]}»', lid)
                else:
                    e['p']['file'] = self.resolve(e['p']['file'])
            if gpu and got.get('map') is not None:
                if not getattr(d[0], 'takes_map', False):
                    self.issue('error', f'effects[{n}] {name}: этот шейдер не берёт вторую картинку (map)', lid)
                else:
                    mname = str(got['map'])
                    e['map'] = 'backdrop' if mname in ('backdrop', 'canvas') else mname
                    if e['map'] != 'backdrop':
                        self._maps.append((lid, e['map']))
            out['effects'].append(e)
        out['effects'] = out['effects'] or None
        # `filter` is the layer's own picture, graded before any effect sees it: a green screen that saturation has
        # turned grey is no longer green, and the key takes nothing out — the layer just comes out grey, no error
        if out['effects'] and out['filter'] and any(e['name'] == 'chroma_key' for e in out['effects']):
            off = [k for k, _ in out['filter'] if k in ('saturation', 'sepia')]
            if off:
                self.issue('warn', f'filter.{off[0]} действует раньше эффектов: к ключу (chroma_key) цвет экрана придёт уже изменённым, и ключ его не уберёт. '
                                   f'Уберите {off[0]} из filter и сделайте то же после ключа — эффектом в effects за chroma_key '
                                   f'(tint: {{black: "#000000", white: "#ffffff"}} — чёрно-белое)', lid)
        if custom:
            out['plugin'] = (custom[0], custom[2])
            out['size'] = self.prop(L.get('size', [200, 200]), f'{lid}.size', 2)
            out['params'] = {k: self.param(L.get(k, v), f'{lid}.{k}') for k, v in custom[1].items()}
            return self.stamp_in(out)
        if t == 'solid':
            out['color'] = color(L.get('color', '#ffffff'))
            out['size'] = self.prop(L.get('size', [self.W, self.H]), f'{lid}.size', 2)
        elif t in ('image', 'video'):
            out['src'] = self.resolve(L['src'])
            if t == 'image' and '%' in str(L['src']):         # an image sequence: person/%d.png — frame = round(t·fps) + seq_offset
                out['seq'], out['seq_offset'] = out['src'], int(L.get('seq_offset', 0))
                out['src'] = out['seq'] % (int(round(out['in'] * self.fps)) + out['seq_offset'])
            if not os.path.exists(out['src']):
                self.issue('error', f'нет файла {L["src"]}', lid)
            out['fit'] = L.get('size', 'native' if t == 'image' else 'cover')
            out['crop'] = tuple(map(float, L['crop'])) if 'crop' in L else None
            g = L.get('grade') or {}
            for k in g:
                if k not in GRADE:
                    self.issue('error', f'grade.{k}: есть только {", ".join(GRADE)}', lid, k, GRADE)
            out['grade'] = tuple((k, (tuple(tuple(map(float, g[k].get(z, [0, 0, 0]))) for z in ('shadows', 'mids', 'highlights'))
                                      if k == 'balance' else float(g[k]))) for k in GRADE if k in g) or None
            out['flip'] = bool(L.get('flip', False))
            if t == 'image' and L.get('tile') is not None:     # the picture repeated over the whole box (an endless floor)
                if L['tile'] not in ('repeat', 'mirror'):
                    self.issue('error', f'tile «{L["tile"]}»: repeat или mirror', lid)
                if not isinstance(L.get('size'), (list, tuple)):
                    self.issue('error', 'tile: нужен size [w, h] — поле, которое плитка покрывает', lid)
                out['tile'] = L['tile']
                out['tile_scale'] = float(L.get('tile_scale', 1.0))
                out['tile_offset'] = tuple(map(float, L.get('tile_offset', [0, 0])))
            if t == 'video':
                rf = L.get('reframe')                           # the person kept in a narrower frame (kadr reframe)
                out['reframe'] = None
                if rf:
                    rf = {} if rf is True else rf
                    if not isinstance(rf, dict) or any(k not in ('smooth',) for k in rf):
                        self.issue('error', 'reframe: true или {smooth: секунды}', lid)
                        rf = {}
                    out['reframe'] = dict(smooth=float(rf.get('smooth', .6)))
                    out['reframe_src'] = self.resolve(L['reframe_of']) if L.get('reframe_of') else out['src']   # a cut-out's matte follows the footage's own person
                    if not os.path.exists(_track().sidecar(out['reframe_src'], 'frame')):
                        self.issue('error', f'неизвестно, где в клипе человек: сначала kadr reframe {L.get("reframe_of") or L["src"]}', lid)
                        out['reframe'] = None
                st = L.get('stabilize')                         # the camera's shake taken out (kadr stabilize, kadr/track.py)
                out['stab'] = None
                if st:
                    st = {} if st is True else st
                    if not isinstance(st, dict) or any(k not in ('smooth', 'lock', 'zoom') for k in st):
                        self.issue('error', 'stabilize: true или {smooth: секунды, lock: true | false, zoom: auto | число}', lid)
                        st = {}
                    zoom = st.get('zoom', 'auto')
                    out['stab'] = dict(smooth=float(st.get('smooth', 1.0)), lock=bool(st.get('lock', False)), zoom=zoom if zoom == 'auto' else float(zoom))
                    out['stab_src'] = self.resolve(L['stab_of']) if L.get('stab_of') else out['src']
                    if not os.path.exists(_track().sidecar(out['stab_src'], 'stab')):
                        self.issue('error', f'у клипа нет пути камеры: сначала kadr stabilize {L.get("stab_of") or L["src"]}', lid)
                        out['stab'] = None
                out['from'] = self.time(L.get('from', 0), lid)
                out['speed'] = float(L.get('speed', 1))
                if out['speed'] <= 0:
                    self.issue('error', 'speed должен быть > 0', lid)
                    out['speed'] = 1.0
                out['segments'] = self._parse_segments(L['segments'], f'{lid}.segments') if L.get('segments') is not None else None
                out['crossfade'] = max(0.0, float(L.get('crossfade', 0.012)))
                out['role'] = L.get('role', 'fx')
                if out['role'] not in ('voice', 'fx', 'music'):
                    self.issue('error', f'role «{out["role"]}»: нужно voice, fx или music', lid)
                    out['role'] = 'fx'
                tm = L.get('tonemap', False)          # HDR footage (iPhone HLG) is taken as it is, unless asked
                if tm not in ('auto', True, False):
                    self.issue('error', f'tonemap «{tm}»: нужно auto, true или false', lid)
                    tm = False
                from .media import can_tonemap, probe
                if tm is True or tm == 'auto' and os.path.exists(out.get('src') or '') and probe(out['src'])['hdr']:
                    if not can_tonemap():
                        self.issue('error', 'tonemap: этот ffmpeg собран без zscale — перевести HDR в SDR нечем, кадры вышли бы как есть; '
                                            'переведите клип заранее (на Mac: avconvert) или поставьте ffmpeg с zscale', lid)
                        tm = False
                out['tonemap'] = tm
                # Time Remap: the source second shown at each film time — keys ({0: 0, 1: 0.2, 2: 3}: slow, then fast),
                # a formula, a hold (ease: hold), backwards. Then `from` / `speed` are not used and the clip is silent
                out['remap'] = self.prop(L['time'], f'{lid}.time') if 'time' in L else None
                out['frame_blend'] = bool(L.get('frame_blend', False))   # between two source frames: their mix, not the earlier
                out['volume'] = float(L.get('volume', 0)) if L.get('volume') is not None else None
                out['loudness'] = float(L['loudness']) if 'loudness' in L else None      # LUFS of the footage sound; turns it on
                out['max_gain'] = float(L.get('max_gain', 99))
                out['loop'] = bool(L.get('loop', False))
                out['until'] = self.time(L['until'], lid) if 'until' in L else None
                out['delogo'] = tuple(map(int, L['delogo'])) if 'delogo' in L else None
                out['sound_to'] = self.time(L['sound_to'], lid) if 'sound_to' in L else None   # source time where its sound stops
                out['audio_filter'] = self.audio_filter(L.get('audio_filter'), lid)
                out['duck_music'] = self._parse_duck_music(L.get('duck_music'), lid)
        elif t == 'shape':
            out.update(self.outline(L, lid, lid))
            if 'paths' in L:                                   # Merge Paths: outlines joined, cut, crossed one after another
                out['paths'] = []
                for n, it in enumerate(L['paths'] if isinstance(L['paths'], list) else []):
                    if not isinstance(it, dict):
                        self.issue('error', f'paths[{n}]: нужен словарь — d, points или shape + size, at, op', lid)
                        continue
                    for k in it:
                        if k not in PATH_ITEM:
                            self.issue('error', f'paths[{n}]: нет поля «{k}»', lid, k, PATH_ITEM)
                    one = self.outline(it, f'{lid}.paths[{n}]', lid)
                    one['op'] = it.get('op', 'union')
                    if one['op'] not in ('union', 'subtract', 'intersect', 'xor'):
                        self.issue('error', f'paths[{n}].op «{one["op"]}»: union, subtract, intersect или xor', lid)
                    one['at'] = self.prop(it.get('at', [0, 0]), f'{lid}.paths[{n}].at', 2)
                    out['paths'].append(one)
                if not out['paths']:
                    self.issue('error', 'paths: пустой список', lid)
            out['round_corners'] = self.prop(L['round_corners'], f'{lid}.round_corners') if 'round_corners' in L else None
            wp = L.get('wiggle_paths')
            out['wiggle_paths'] = None
            if wp is not None:
                wp = {'size': wp} if not isinstance(wp, dict) else wp
                for k in wp:
                    if k not in ('size', 'detail', 'speed', 'seed'):
                        self.issue('error', f'wiggle_paths: нет поля «{k}»', lid, k, {'size', 'detail', 'speed', 'seed'})
                out['wiggle_paths'] = {
                    'size': self.prop(wp.get('size', 6), f'{lid}.wiggle_paths.size'),
                    'detail': self.prop(wp.get('detail', 24), f'{lid}.wiggle_paths.detail'),
                    'speed': float(wp.get('speed', 0)),
                    'seed': int(wp.get('seed', 1)),
                }
            out['offset'] = self.prop(L['offset'], f'{lid}.offset') if 'offset' in L else None   # Offset Paths, px
            # a shape's `position` is where its own (0, 0) goes — a rect's top left corner — while a picture, a text and
            # a video are placed by their middle. `anchor: center` puts a rect / ellipse by its middle too
            an = L.get('anchor', [0, 0])
            out['anchor_center'] = False
            if isinstance(an, str) and not an.startswith('='):
                if an != 'center' or out['shape'] not in ('rect', 'ellipse', 'star'):
                    self.issue('error', f'anchor: «{an}» — у фигуры это [x, y] в её собственных пикселях или слово center '
                                        f'(только rect, ellipse и star: точка опоры в середине, position ставит середину)', lid)
                    an = [0, 0]
                elif out['size'].keys or out['size'].expr is not None:
                    out['anchor_center'] = True
                    an = [0, 0]
                else:
                    an = [out['size'].value[0] / 2, out['size'].value[1] / 2]
            L_rep_an = an
            if isinstance(an, (dict, str)) or (isinstance(an, (list, tuple)) and any(isinstance(c, str) and c.startswith('=') for c in an)):
                an_val = self.prop(an, f'{lid}.anchor', 2)
            else:
                an_val = tuple(map(float, an))
            rp = L.get('repeat')
            out['repeat'] = None
            if rp is not None:                                 # Repeater
                rp = {'count': rp} if not isinstance(rp, dict) else rp
                for k in rp:
                    if k not in ('count', 'offset', 'rotation', 'scale', 'anchor', 'opacity'):
                        self.issue('error', f'repeat: нет поля «{k}»', lid, k, {'count', 'offset', 'rotation', 'scale', 'anchor', 'opacity'})
                out['repeat'] = {'count': self.prop(rp.get('count', 3), f'{lid}.repeat.count'),
                                 'offset': self.prop(rp.get('offset', [0, 0]), f'{lid}.repeat.offset', 2),
                                 'rotation': self.prop(rp.get('rotation', 0), f'{lid}.repeat.rotation'),
                                 'scale': self.prop(rp.get('scale', 1), f'{lid}.repeat.scale'),
                                 'anchor': self.prop(rp.get('anchor', L_rep_an), f'{lid}.repeat.anchor', 2),
                                 'opacity': self.prop(rp.get('opacity', [1, 1]), f'{lid}.repeat.opacity', 2)}
            out['fill'] = self.paint(L['fill'], f'{lid}.fill') if L.get('fill') else None
            st = L.get('stroke')
            if st:
                for k_ in st:
                    if k_ not in ('color', 'width', 'cap', 'join', 'dash', 'dash_offset', 'taper', 'align'):
                        self.issue('error', f'stroke: нет поля «{k_}»', lid, k_, {'color', 'width', 'cap', 'join', 'dash', 'dash_offset', 'taper', 'align'})
                al_st = st.get('align', 'center')
                if al_st not in ('center', 'inside', 'outside'):
                    self.issue('error', f'stroke.align «{al_st}»: center, inside или outside', lid)
                    al_st = 'center'
                tp = st.get('taper')
                tp_s, tp_e, tp_m = 0, 0, 0
                if tp is not None:
                    if isinstance(tp, dict):
                        for k_ in tp:
                            if k_ not in ('start', 'end', 'min_width'):
                                self.issue('error', f'stroke.taper: нет поля «{k_}»', lid, k_, {'start', 'end', 'min_width'})
                        tp_s, tp_e, tp_m = tp.get('start', 0.4), tp.get('end', 0.4), tp.get('min_width', 0.0)
                    elif isinstance(tp, (list, tuple)) and len(tp) == 2:
                        tp_s, tp_e = tp[0], tp[1]
                    else:
                        tp_s, tp_e = tp, tp
                out['stroke'] = dict(color=self.paint(st.get('color', '#ffffff'), f'{lid}.stroke.color'), width=float(st.get('width', 2)),
                                     cap=st.get('cap', 'round'), join=st.get('join', 'round'), align=al_st,
                                     dash=tuple(map(float, st['dash'])) if st.get('dash') else None,
                                     dash_offset=self.prop(st.get('dash_offset', 0), f'{lid}.stroke.dash_offset'),
                                     taper_start=self.prop(tp_s, f'{lid}.stroke.taper.start'),
                                     taper_end=self.prop(tp_e, f'{lid}.stroke.taper.end'),
                                     taper_min=self.prop(tp_m, f'{lid}.stroke.taper.min_width'))
            else:
                out['stroke'] = None
            out['trim'] = self.prop(L.get('trim', [0, 1]), f'{lid}.trim', 2)          # draw-on: [start, end] of the outline, 0..1
            out['arrow'] = L.get('arrow')                                              # 'end' | 'start' | 'both'
            out['anchor'] = an_val                                                     # the shape's point that sits at `position` (and the pivot of scale / rotation), shape px
            out['fill_rule'] = L.get('fill_rule', 'nonzero')                          # evenodd: overlaps cut holes (SVG)
            if out['fill_rule'] not in ('nonzero', 'evenodd'):
                self.issue('error', 'fill_rule: nonzero или evenodd', lid)
        elif t == 'comp':
            sub = {'film': {'size': L.get('size', [self.W, self.H]), 'background': L.get('background')}, 'layers': L.get('layers') or []}
            if L.get('src'):
                sub = yaml.safe_load(open(self.resolve(L['src']), encoding='utf-8'))
            out['film'] = Film(data=sub, parent=self)
            self.issues += [Issue(x.level, x.msg, f'{lid} → {x.where}') for x in out['film'].issues]
            out['time'] = self.prop(L.get('time', 0), f'{lid}.time')   # comp time at its in-point; keys / a formula: Time Remap
            out['speed'] = float(L.get('speed', 1))
            if not out['time'].animated and out['speed']:      # the comp's second → the film's (sound read inside a comp)
                out['film']._to_parent = lambda tc, a=out['in'], t0=out['time'].value, sp=out['speed']: a + (tc - t0) / sp
        elif t == 'gradient':
            out['kind'] = L.get('kind', 'linear')
            if out['kind'] not in ('linear', 'radial', 'conic'):
                self.issue('error', f'kind «{out["kind"]}»: нужно linear, radial или conic', lid)
            out['stops'] = tuple((float(st[0]), color(st[1]), float(st[2]) if len(st) > 2 else 1.0) for st in L.get('stops', []))
            if len(out['stops']) < 2:
                self.issue('error', 'нужно хотя бы две точки stops: [позиция 0..1, цвет, прозрачность]', lid)
            out['angle'] = float(L.get('angle', 180))
            out['center'] = self.prop(L.get('center', [0.5, 0.5]), f'{lid}.center', 2)
            out['radius'] = tuple(map(float, L.get('radius', [0.5, 0.5])))
            if out['kind'] == 'radial':                        # written in px, it is one flat colour — no error, nothing to see
                vals = [out['center'].value] if not (out['center'].keys or out['center'].expr) else [k[1] for k in out['center'].keys or []]
                far = [v for v in vals if isinstance(v, tuple) and any(abs(c) > 3 for c in v)]
                if far or any(r_ > 3 for r_ in out['radius']):
                    which = 'center' if far else 'radius'
                    got = list(far[0]) if far else list(out['radius'])
                    self.issue('warn', f'{which}: {got} — у градиента center и radius задаются долями рамки (0…1: center [0.5, 0.5] — середина, '
                                       f'radius [0.5, 0.5] — до краёв), а не в пикселях; так выйдет ровная заливка одним цветом. '
                                       f'Рамка — весь кадр или size слоя', lid)
            out['box'] = self.prop(L['size'], f'{lid}.size', 2) if 'size' in L else None   # a gradient in its own box (else the whole frame)
            out['premul'] = self.interp_mode(L, lid)
        elif t == 'particles':                                 # a picture breaking into grains (or gathered from them)
            out['src'] = self.resolve(L['src'])
            if not os.path.exists(out['src']):
                self.issue('error', f'нет файла {L["src"]}', lid)
            if not isinstance(L.get('size'), (list, tuple)):
                self.issue('error', 'particles: нужен size [w, h]', lid)
            out['psize'] = tuple(map(float, L.get('size', [100, 100])))
            out['crop'] = tuple(map(float, L['crop'])) if 'crop' in L else None
            out['grade'] = None
            out['mode'] = L.get('mode', 'blow')
            if out['mode'] not in ('blow', 'gather'):
                self.issue('error', f'particles.mode «{out["mode"]}»: blow или gather', lid)
            out['start'] = self.time(L['start'], lid) if 'start' in L else out['in']
            for k_, d in (('cell', 4.0), ('sweep', 0.6), ('direction', 0.0), ('spread', 250.0), ('turbulence', 300.0), ('gravity', 0.0),
                          ('life', 1.2), ('jitter', 0.15), ('shrink', 0.3)):
                out[k_] = float(L.get(k_, d))
            out['wind'] = tuple(map(float, L.get('wind', [900, -200])))
            out['seed'] = int(L.get('seed', 1))
        elif t == 'scene3d':                                   # a 3D scene: kadr/scene3d.py
            sz = L.get('size', [self.W, self.H])
            out['psize'] = (float(sz[0]), float(sz[1]))
            out['cell'] = 16.0
            out['samples'] = int(L['samples']) if 'samples' in L else None
            out['look'] = dict(L['look']) if isinstance(L.get('look'), dict) else None
            out['time'] = self.prop(L['time'], f'{lid}.time') if 'time' in L else None   # the scene's own time (default: the film's)
            out['made'], out['src'], out['clip'] = None, None, None
            own = str(L.get('src', '')).lower().endswith(('.yaml', '.yml'))      # a scene in Kadr's own words, kept in a file of its own
            if 'scene' in L or own:
                from . import scene3d
                d, base = L.get('scene'), None
                if 'scene' not in L:
                    sp = self.resolve(L['src'])
                    d, base = {}, os.path.dirname(os.path.abspath(sp))
                    self.__dict__.setdefault('sources', set()).add(os.path.abspath(sp))      # the server re-reads the film when it changes
                    if not os.path.exists(sp):
                        self.issue('error', f'нет файла {L["src"]}', lid)
                    else:
                        try:
                            d = yaml.safe_load(open(sp, encoding='utf-8')) or {}
                            d = d.get('scene', d) if isinstance(d, dict) else d
                        except yaml.YAMLError as e:
                            self.issue('error', f'{L["src"]}: не читается как сцена ({str(e).splitlines()[0]})', lid)
                out['made'] = scene3d.parse(self, d, lid, base)
                for group in ('props', 'lprops'):
                    for item in out['made'][group]:
                        item[2].film, item[2].t_in = self, 0.0
                for v in out['made']['cam'].values():
                    if v is not None:
                        v.film, v.t_in = self, 0.0
            elif 'src' in L:
                out['src'] = self.resolve(L['src'])
                if not os.path.exists(out['src']):
                    self.issue('error', f'нет файла {L["src"]}', lid)
                if 'clip' in L:
                    out['clip'] = self.resolve(L['clip'])
                    if not os.path.exists(out['clip']):
                        self.issue('error', f'нет файла {L["clip"]}', lid)
            else:
                self.issue('error', 'scene3d: нужен scene: {nodes, lights, camera} или src: файл сцены', lid)
            if out['made'] is not None or out['src']:
                # a scene from a file directed here: its named nodes moved by keys and formulas (a puppet), its camera
                # set here, the moments the camera jumps. `rig: file.yaml` — a file with `nodes` (and `camera`) to start from
                over, cam, lit, mts = {}, {}, {}, {}
                for fig in (out['made'] or {}).get('figures') or ():      # the scene's block figures bring their own strings
                    from . import figure
                    over.update(figure.wire(self, fig, lid))
                if L.get('rig'):
                    rp = self.resolve(str(L['rig']))
                    self.__dict__.setdefault('sources', set()).add(os.path.abspath(rp))
                    if not os.path.exists(rp):
                        self.issue('error', f'нет файла {L["rig"]}', lid)
                    else:
                        rig = yaml.safe_load(open(rp, encoding='utf-8')) or {}
                        over.update(rig.get('nodes') or {})
                        cam = dict(rig.get('camera') or {})
                        lit, mts = dict(rig.get('lights') or {}), dict(rig.get('materials') or {})
                        for k, v in (rig.get('vars') or {}).items():      # what the rig's formulas share (the film's own win)
                            if str(k) not in self.vars:
                                self.vars[str(k)] = self.param(v, f'vars.{k}')
                                if isinstance(self.vars[str(k)], Prop):
                                    self.vars[str(k)].film = self
                over.update(L.get('nodes') or {})
                cam.update(L.get('camera') or {})
                lit.update(L.get('lights') or {})
                mts.update(L.get('materials') or {})
                names, lnames, mnames = set(), set(), set()
                if out['made'] is not None:
                    Js = out['made']['J']
                    names = {n.get('name') for n in Js['nodes'] if n.get('name')}
                    lnames = {n.get('name') for n in Js['lights'] if n.get('name')}
                    mnames = {n.get('name') for n in Js['mats'] if n.get('name')}
                elif os.path.exists(out['src']):
                    try:
                        Js = json.load(open(out['src'], encoding='utf-8'))
                        for q in [t_.get('path') for t_ in Js.get('texs', [])] + [(Js.get('env') or {}).get('src')]:     # files the scene names itself
                            if q and q not in ('studio', 'room') and not self.may_read(q if os.path.isabs(str(q)) else os.path.join(os.path.dirname(out['src']), str(q))):
                                self.issue('error', f'{L["src"]}: сцена ссылается на файл вне папки фильма ({q})', lid)
                        names = {n.get('name') for n in Js.get('nodes', []) if n.get('name')}
                        lnames = {n.get('name') for n in Js.get('lights', []) if n.get('name')}
                        mnames = {n.get('name') for n in Js.get('mats', []) if n.get('name')}
                    except (ValueError, OSError):
                        self.issue('error', f'{L["src"]}: не читается как сцена', lid)
                # its named lamps and materials turned from the document: how bright a lamp is; how see-through a material,
                # how much it glows, how dark its colour (shade: 1 — as it is)
                out['lit'], out['mts'] = [], []
                for group, known, allowed, dest in ((lit, lnames, ('intensity',), out['lit']), (mts, mnames, ('opacity', 'glow', 'shade'), out['mts'])):
                    what = 'lights' if dest is out['lit'] else 'materials'
                    for name, body in group.items():
                        if name not in known:
                            self.issue('error', f'{what}: в сцене нет «{name}»', lid, name, known)
                            continue
                        for key, val in (body or {}).items():
                            if key not in allowed:
                                self.issue('error', f'{what}.{name}: нет свойства «{key}» ({", ".join(allowed)})', lid, key, set(allowed))
                                continue
                            dest.append((str(name), key, self.prop(val, f'{lid}.{what}.{name}.{key}')))
                out['over'] = []
                for name, body in over.items():
                    if name not in names:
                        self.issue('error', f'nodes: в сцене нет узла «{name}»', lid, name, names)
                        continue
                    for key, val in (body or {}).items():
                        if key not in ('position', 'rotation', 'scale', 'visible'):
                            self.issue('error', f'nodes.{name}: нет свойства «{key}» (position, rotation, scale, visible)', lid, key, {'position', 'rotation', 'scale', 'visible'})
                            continue
                        pr = self.prop(float(val) if isinstance(val, bool) else val, f'{lid}.nodes.{name}.{key}', 3 if key in ('position', 'rotation') else None)
                        out['over'].append((str(name), key, pr))
                out['cam_over'] = None
                if cam:
                    for k in cam:
                        if k not in ('position', 'look_at', 'fov', 'lens', 'focus'):
                            self.issue('error', f'camera: нет поля «{k}»', lid, k, {'position', 'look_at', 'fov', 'lens', 'focus'})
                    if 'position' not in cam or 'look_at' not in cam:
                        self.issue('error', 'camera: нужны position и look_at', lid)
                    else:
                        out['cam_over'] = {k: self.prop(cam[k], f'{lid}.camera.{k}', 3 if k in ('position', 'look_at') else None) if k in cam else None
                                           for k in ('position', 'look_at', 'fov', 'lens', 'focus')}
                out['cuts'] = sorted(self.time(c, f'{lid}.cuts') for c in (L.get('cuts') or []))
                ufl = L.get('use_film_lights', False)
                if isinstance(ufl, (list, tuple)):
                    out['use_film_lights'] = tuple(str(x).strip() for x in ufl)
                else:
                    out['use_film_lights'] = bool(ufl)
                occ_raw = L.get('occlude_by')
                out['occlude_by'] = None
                if occ_raw is not None:
                    if isinstance(occ_raw, str):
                        out['occlude_by'] = {'layer': occ_raw.strip(), 'depth': 0.0}
                    elif isinstance(occ_raw, dict) and 'layer' in occ_raw:
                        for k_ in occ_raw:
                            if k_ not in ('layer', 'depth'):
                                self.issue('error', f'scene3d.occlude_by.{k_}: есть layer, depth', f'{lid}.occlude_by')
                        out['occlude_by'] = {'layer': str(occ_raw['layer']).strip(), 'depth': float(occ_raw.get('depth', 0.0))}
                    else:
                        self.issue('error', 'scene3d.occlude_by: укажите id 2D-слоя или {layer: id, depth: смещение}', f'{lid}.occlude_by')
                for pr in [x[2] for x in out['over'] + out['lit'] + out['mts']] + [v for v in (out['cam_over'] or {}).values() if v is not None]:
                    pr.film, pr.t_in = self, 0.0
        elif t == 'svg':                                       # a vector picture from a file: kadr/svg.py
            from . import svg
            svg.parse(self, L, lid, out)
        elif t == 'puppet':                                    # a picture bent by pins: kadr/puppet.py
            from . import puppet
            puppet.parse(self, L, lid, out)
        elif t == 'chart':                                     # bars, a line, a pie from numbers: kadr/chart.py
            from . import chart
            chart.parse(self, L, lid, out)
        elif t in ('spectrum', 'wave'):                        # sound as a picture: kadr/sound.py
            (_sound().parse_spectrum if t == 'spectrum' else _sound().parse_wave)(self, L, lid, out)
        elif t in ('emitter', 'plexus'):                       # particle systems: kadr/psys.py
            from . import psys
            (psys.parse_emitter if t == 'emitter' else psys.parse_plexus)(self, L, lid, out)
        elif t == 'dust':
            out['count'] = int(L.get('count', 46))
            out['seed'] = int(L.get('seed', 1))
            out['color'] = color(L.get('color', '#c4e2f2'))
            out['drift'] = tuple(map(float, L.get('drift', [0.15, 0.5, -0.08, -0.33])))   # px/frame: x from..to, y from..to
            out['sizes'] = tuple(map(float, L.get('sizes', [1.2, 3.4, 6, 16])))           # small from..to, big from..to (px)
            out['alphas'] = tuple(map(float, L.get('alphas', [0.14, 0.44, 0.05])))         # small from..to, big
            for key, n_, what in (('drift', 4, 'x от, x до, y от, y до (px за кадр)'), ('sizes', 4, 'мелкие от, до, крупные от, до (px)'),
                                  ('alphas', 3, 'мелкие от, до, крупные')):
                if len(out[key]) != n_:                     # the renderer unpacks exactly these counts
                    self.issue('error', f'{key}: нужно {n_} числа — {what}', lid, key)
                    out[key] = tuple(map(float, {'drift': [0.15, 0.5, -0.08, -0.33], 'sizes': [1.2, 3.4, 6, 16],
                                                 'alphas': [0.14, 0.44, 0.05]}[key]))
        elif t == 'noise':
            fq = L.get('frequency', 0.85)
            out['frequency'] = tuple(map(float, fq)) if isinstance(fq, (list, tuple)) else (float(fq), float(fq))
            out['octaves'] = int(L.get('octaves', 2))
            out['seed'] = int(L.get('seed', 1))
            out['color'] = color(L['color']) if 'color' in L else None      # none: grey noise; a colour: that colour, alpha from noise
            out['levels'] = tuple(map(float, L.get('levels', [1, 0])))       # alpha = a·n + b (like an SVG colour matrix row)
        elif t in ('text', 'captions'):
            out['text'] = str(L.get('text', ''))
            if t == 'text' and out['text'].startswith('\\='):       # «\=…»: the sign itself, not a formula
                out['text'] = out['text'][1:]
            elif t == 'text' and out['text'].startswith('=') and out['text'].strip('= '):   # a counter: the text is a formula of t («=» alone is a text)
                out['text_expr'] = self.prop(out['text'], f'{lid}.text')
                out['text'] = ''                                    # drawn from text_expr at each frame
            if t == 'text' and L.get('animate'):
                out['animate'] = self.animator(L['animate'], lid)
            out['font'] = self.resolve_fonts(L.get('font', 'Arial'), L.get('weight'), lid)
            ft_ = L.get('features') or []                     # OpenType: [tnum, lnum, smcp] or {liga: false, tnum: true}
            ft_ = [f"{'' if on else '-'}{k}" for k, on in ft_.items()] if isinstance(ft_, dict) else [str(x) for x in (ft_ if isinstance(ft_, list) else [ft_])]
            for x in ft_:
                if not re.fullmatch(r'[-+]?[a-z0-9]{4}', x):
                    self.issue('error', f'features: «{x}» — нужен четырёхбуквенный тег OpenType (tnum, lnum, smcp, liga…)', lid)
            out['features'] = ','.join(ft_)
            self.glyphs(out['font'], out['text'] if t == 'text' else ' '.join(w_[3] for w_ in self.words), lid)
            out['size'] = float(L.get('size', 48 if t == 'text' else 44))
            out['color'] = color(L.get('color', '#ffffff'))
            out['align'] = L.get('align', 'center')
            out['line_height'] = self.line_height(L.get('line_height', 1.2), out['size'], lid)
            out['tracking'] = float(L.get('tracking', 0))
            if t == 'text':
                out['max_width'] = float(L['max_width']) if L.get('max_width') else None
                out['fit_width'] = bool(L.get('fit_width', False))
                self.paragraph(L, out, lid)
                if out['max_width'] and out['box']:
                    self.issue('error', 'box и max_width вместе: перенос по ширине задаёт что-то одно (box — рамка абзаца, max_width — титр без висячих предлогов)', lid)
                    out['max_width'] = None
            st = L.get('stroke')
            out['stroke'] = dict(width=float(st if not isinstance(st, dict) else st.get('width', 2))) if st else None
            if t == 'captions':
                if not self.words:
                    self.issue('error', 'подписям нужны слова: укажите film.words', lid)
                out['highlight'] = color(L['highlight']) if 'highlight' in L else None
                out['max_chars'] = int(L.get('max_chars', 42))
                out['lines'] = int(L.get('lines', 2))
                from .captions import phrases
                out['phrases'] = phrases(self.words, out['max_chars'], out['lines'], out['in'], out['out'])
        return self.stamp_in(out)

    def line_height(self, v, size, lid):
        """line height as a share of the size (1.2), or as Figma's panel writes it: «43px» (px; 43 / size) or «90%»"""
        m = re.fullmatch(r'\s*([0-9]*\.?[0-9]+)\s*(px|%)?\s*', str(v)) if not isinstance(v, bool) else None
        if not m or float(m.group(1)) <= 0:
            self.issue('error', f'line_height «{v}»: доля размера шрифта (1.2), пиксели строкой «43px» или проценты «90%», как в Figma', lid)
            return 1.2
        x = float(m.group(1))
        return x / size if m.group(2) == 'px' and size > 0 else x / 100 if m.group(2) == '%' else x

    def paragraph(self, L, out, lid):
        """a text's paragraph box (`box: [w, h]`, `valign`) and its styled parts (`spans`)"""
        out['box'] = None
        bx = L.get('box')
        if bx is not None:
            ok = isinstance(bx, (list, tuple)) and len(bx) == 2 and isinstance(bx[0], (int, float)) and not isinstance(bx[0], bool) and bx[0] > 0 \
                and (bx[1] in (None, 'auto') or isinstance(bx[1], (int, float)) and not isinstance(bx[1], bool) and bx[1] > 0)
            if ok:
                out['box'] = (float(bx[0]), None if bx[1] in (None, 'auto') else float(bx[1]))
            else:
                self.issue('error', f'box {bx}: нужна рамка абзаца [ширина, высота] в пикселях, как W и H текстового слоя в Figma '
                                    f'(высота auto — по строкам). Строки переносятся по ширине, блок встаёт в рамку по valign', lid)
        out['valign'] = L.get('valign', 'top')
        if out['valign'] not in ('top', 'middle', 'bottom'):
            self.issue('error', f'valign «{out["valign"]}»: top, middle или bottom — где стоят строки в рамке box (как вертикальное выравнивание в Figma)', lid)
            out['valign'] = 'top'
        elif 'valign' in L and out['box'] is None:
            self.issue('warn', 'valign действует только с рамкой box: [ширина, высота] — без неё рамка текста и есть его строки', lid)
        if out['align'] not in ('left', 'center', 'right'):
            self.issue('error', f'align «{out["align"]}»: left, center или right', lid)
            out['align'] = 'center'
        out['spans'] = []
        sp = L.get('spans')
        if sp is None:
            return
        if not isinstance(sp, list):
            self.issue('error', 'spans: список частей текста, например [{match: "слово", underline: true}]', lid)
            return
        text = out['text']
        for n, S in enumerate(sp):
            where = f'{lid}.spans[{n}]'
            if not isinstance(S, dict) or not isinstance(S.get('match'), str) or not S.get('match'):
                self.issue('error', f'{where}: нужна часть текста — match: "слово" (и, если оно встречается не раз, nth: 2)', lid)
                continue
            for k in S:
                if k not in SPAN_KEYS:
                    self.issue('error', f'{where}: нет поля «{k}»', lid, k, SPAN_KEYS)
            if 'font' in S or 'size' in S:                     # the data model has the place; the layout does not mix fonts in a line yet
                self.issue('error', f'{where}: свой шрифт и размер у части текста движок пока не умеет (font, size) — '
                                    f'сделайте эту часть отдельным слоем text; у части есть underline и color', lid)
            nth = S.get('nth', 1)
            if not isinstance(nth, int) or isinstance(nth, bool) or nth < 1:
                self.issue('error', f'{where}: nth — какое по счёту вхождение (1, 2, …), а не «{nth}»', lid)
                nth = 1
            if 'text_expr' not in out and text.count(S['match']) < nth:
                self.issue('error', f'{where}: «{S["match"]}»' + (f' встречается в тексте {text.count(S["match"])} раз, а nth: {nth}' if S['match'] in text
                                                                 else ' нет в тексте слоя (буква в букву, с регистром)'), lid)
            one = {'match': S['match'], 'nth': nth, 'color': None, 'underline': None}
            if S.get('color') is not None:
                try:
                    one['color'] = color(S['color'])
                except ValueError as e:
                    self.issue('error', f'{where}: {e}', lid)
            ul = S.get('underline')
            if ul not in (None, False):
                ul = {} if ul is True else ul
                if not isinstance(ul, dict):
                    self.issue('error', f'{where}: underline — true или {{thickness, offset, skip_ink, snap, color}}', lid)
                    ul = {}
                for k in ul:
                    if k not in UNDERLINE_KEYS:
                        self.issue('error', f'{where}.underline: нет поля «{k}»', lid, k, UNDERLINE_KEYS)
                u = {'thickness': None, 'offset': None, 'skip_ink': True, 'snap': True, 'color': None}
                for k in ('thickness', 'offset'):
                    if ul.get(k) is not None:
                        if isinstance(ul[k], (int, float)) and not isinstance(ul[k], bool) and (k == 'offset' or ul[k] > 0):
                            u[k] = float(ul[k])
                        else:
                            self.issue('error', f'{where}.underline.{k}: число пикселей' + (' больше нуля' if k == 'thickness' else ''), lid)
                si = ul.get('skip_ink', True)                 # true: the font's own clearance; a number: that clearance in px
                if isinstance(si, bool) or isinstance(si, (int, float)) and si >= 0:
                    u['skip_ink'] = si if isinstance(si, bool) else float(si)
                else:
                    self.issue('error', f'{where}.underline.skip_ink: true, false или зазор в пикселях', lid)
                if not isinstance(ul.get('snap', True), bool):
                    self.issue('error', f'{where}.underline.snap: true или false', lid)
                u['snap'] = bool(ul.get('snap', True))
                if ul.get('color') is not None:
                    try:
                        u['color'] = color(ul['color'])
                    except ValueError as e:
                        self.issue('error', f'{where}.underline: {e}', lid)
                one['underline'] = u
            out['spans'].append(one)

    def glyphs(self, font, text, lid):
        """a character none of the layer's fonts has is drawn as an empty box, and nothing said so (an arrow and a
        rouble sign in a Cyrillic cut of a font, 16.11.2026): the report names them and the way out"""
        from .render import missing_glyphs
        try:
            miss = missing_glyphs(font, text)
        except (OSError, ValueError):                          # no such font: said where the font is read
            return
        if miss:
            names = ', '.join(f'«{c}» (U+{ord(c):04X})' for c in miss[:8]) + (f' и ещё {len(miss) - 8}' if len(miss) > 8 else '')
            first = font.split('|')[0].split('#')[0]
            spare = 'Inter-Regular' if 'inter' not in first.lower() and not missing_glyphs('Inter-Regular', ''.join(miss)) else None
            self.issue('warn', f'в шрифте {font.split("#")[0]} нет знаков {names} — на их месте будет пустой прямоугольник. Дайте запасной шрифт списком: '
                               + (f'font: [{first}, {spare}] — в {spare} (идёт с Kadr) они есть' if spare else f'font: [{first}, <шрифт, где эти знаки есть>]')
                               + ' (знак берётся из первого шрифта списка, где он есть) или замените знак', lid)

    def stamp_in(self, out):
        extra = [v for s_ in (out.get('shadow') or []) for v in s_.values()] + [v for _, v in (out.get('filter') or [])]
        extra += [v for fx in (out.get('effects') or []) for v in fx['p'].values()] + list((out.get('params') or {}).values())
        st_d = out.get('stroke') or {}
        extra += [st_d.get('dash_offset'), st_d.get('taper_start'), st_d.get('taper_end'), st_d.get('taper_min')]
        extra += list((out.get('repeat') or {}).values()) + list((out.get('wiggle_paths') or {}).values())
        extra += [v for it in (out.get('paths') or []) for v in it.values()]
        if out.get('popout') is not None:
            extra.append(out['popout']['split'])
        if out.get('shatter') is not None and out['shatter'].get('point') is not None:
            extra.append(out['shatter']['point'])
        for v in list(out.values()) + extra:                   # formulas know when their layer began (lt)
            if isinstance(v, Prop):
                v.t_in = out['in']

        def link(v, depth=0):                                  # …and their film: layer("id"), var("name")
            if isinstance(v, Prop):
                v.film = self
            elif isinstance(v, dict) and depth < 6:
                for k, x in v.items():
                    if k not in ('raw', 'parent', 'parent_layer', 'film', 'def'):
                        link(x, depth + 1)
            elif isinstance(v, (list, tuple)) and depth < 6:
                for x in v:
                    link(x, depth + 1)
        link({k: v for k, v in out.items()})
        return out

    ANIM_PROPS = {'x': 0.0, 'y': 0.0, 'scale': 1.0, 'rotation': 0.0, 'skew': 0.0, 'tracking': 0.0, 'opacity': 1.0, 'blur': 0.0}

    def animator(self, a, lid):
        """a text animator (AE: an animator with a range selector): units (letters, words or lines) come in one after another,
        each from its own `from` state to rest. from: {y: 22, opacity: 0, blur: 9, scale: 1.1, rotation: 4, tracking: 12, skew: -8}
        or per property {v: 22, dur: 0.33, ease: outExpo}; clip_lines: true clips each line to its own horizontal slot."""
        where = f'{lid}.animate'
        allowed = {'by', 'at', 'stagger', 'dur', 'ease', 'from', 'origin', 'clip_lines'}
        for k in a:
            if k not in allowed:
                self.issue('error', f'нет поля «{k}»', where, k, allowed)
        by = a.get('by', 'letters')
        if by not in ('letters', 'words', 'lines'):
            self.issue('error', 'by: letters, words или lines', where)
        dur, e = float(a.get('dur', 0.33)), a.get('ease', 'outExpo')
        props = {}
        for k, v in (a.get('from') or {}).items():
            if k not in self.ANIM_PROPS:
                self.issue('error', f'from.{k}: есть x, y, scale, rotation, skew, tracking, opacity, blur', where, k, self.ANIM_PROPS)
                continue
            d = v if isinstance(v, dict) else {'v': v}
            props[k] = (float(d.get('v', 0)), float(d.get('dur', dur)), d.get('ease', e))
        return dict(by=by, at=self.time(a.get('at', 0), where), stagger=float(a.get('stagger', 1 / self.fps)), props=props,
                    origin=a.get('origin', 'bottom'), clip_lines=bool(a.get('clip_lines', False)))

    def layer_ref(self, lid, t):
        L = self._by_id.get(lid)
        if L is None:
            raise ValueError(f'формула ссылается на слой «{lid}», которого нет в этой композиции')
        return LayerRef(self, L, t)

    def parse_poses(self, d):
        """film.poses — a puppet directed the way one tells an actor: «by this moment, over this long, be like this».
            poses:
              hero:
                defaults: {smile: .3, lean: .08, look_up: 0}
                keys:
                  - [0, 0, {smile: .5}]                         # [when, over how many seconds, what becomes what]
                  - ["word:золотая", .25, {smile: .9, look_up: 1}]
        A formula reads a value with pose("hero", "smile"). Each key eases every value it names from wherever it is at
        that moment towards the key's own, over the key's seconds (a smooth step); keys are applied in the order they are
        written, so a later one may catch a value still on its way"""
        out = {}
        if not isinstance(d, dict):
            self.issue('error', 'film.poses: {имя: {defaults: {…}, keys: [[когда, за сколько секунд, {…}], …]}}', 'film.poses')
            return out
        for name, body in d.items():
            where = f'film.poses.{name}'
            if not isinstance(body, dict) or any(k not in ('defaults', 'keys', 'from') for k in body):
                self.issue('error', 'нужно {defaults: {…} или from: файл рига, keys: [[когда, за сколько секунд, {…}], …]}', where)
                continue
            base = {}
            if body.get('from') == 'figure':                   # a block figure of a scene (kadr/figure.py): its values are the kit's
                from . import figure
                base = dict(figure.DEFAULTS)
            elif body.get('from'):                             # the values and what they are at rest come with the puppet's rig
                rp = self.resolve(str(body['from']))
                if not os.path.exists(rp):
                    self.issue('error', f"нет файла {body['from']}", where)
                else:
                    base = (yaml.safe_load(open(rp, encoding='utf-8')) or {}).get('defaults') or {}
            try:
                dflt = {str(k): float(v) for k, v in {**base, **(body.get('defaults') or {})}.items()}
            except (TypeError, ValueError):
                self.issue('error', 'defaults: каждому имени — число', where)
                dflt = {}
            tracks = {k: [] for k in dflt}                     # for each value: [(when, over, target)] in the order written
            for n, key in enumerate(body.get('keys') or []):
                if not (isinstance(key, (list, tuple)) and len(key) == 3 and isinstance(key[2], dict)):
                    self.issue('error', f'keys[{n}]: [когда, за сколько секунд, {{что: чему равно}}]', where)
                    continue
                try:
                    t0, over = self.time(key[0], f'{where}.keys[{n}]'), float(key[1])
                except (TypeError, ValueError):
                    self.issue('error', f'keys[{n}]: время и длительность — числа (время можно словом: word:…)', where)
                    continue
                for what, target in key[2].items():
                    if str(what) not in dflt:
                        self.issue('error', f'keys[{n}]: «{what}» нет в defaults', where, what, set(dflt))
                        continue
                    try:
                        tracks[str(what)].append((t0, over, float(target)))
                    except (TypeError, ValueError):
                        self.issue('error', f'keys[{n}].{what}: нужно число', where)
            out[str(name)] = dict(defaults=dflt, tracks=tracks, given=set(body.get('defaults') or {}) if isinstance(body.get('defaults'), dict) else set())
        return out

    def pose(self, name, what, t):
        f = self
        while f is not None:                                   # a comp reads its own poses, then its parent film's
            P = f.poses.get(name)
            if P is not None:
                if what not in P['defaults']:
                    raise ValueError(f'у позы «{name}» нет значения «{what}»')
                v = P['defaults'][what]
                for t0, over, target in P['tracks'][what]:
                    if t < t0:
                        continue
                    a = min(1.0, (t - t0) / over) if over > 0 else 1.0
                    v += (target - v) * (a * a * (3 - 2 * a))
                return v
            f = f._parent_film
        raise ValueError(f'формула читает pose("{name}", …), а в film.poses такой нет')

    def var(self, name, t):
        f = self
        while f is not None:                                   # a comp reads its own vars, then its parent film's
            if name in f.vars:
                v = f.vars[name]
                return v.at(t) if isinstance(v, Prop) else v
            f = f._parent_film
        raise ValueError(f'формула читает var("{name}"), а в film.vars такой нет')

    def check_links(self):
        """formulas that name a layer or a film variable: both must exist (and the layer's property too)"""
        names, f = set(), self
        while f is not None:
            names |= set(f.vars)
            f = f._parent_film
        for where, src in self._links:
            for q, lid, prop in re.findall(r'''layer\(\s*(['"])(.+?)\1\s*\)(?:\.at\([^)]*\))?(?:\.(\w+))?''', src):
                L = self._by_id.get(lid)
                if L is None:
                    self.issue('error', f'формула ссылается на слой «{lid}», которого нет в этой композиции', where, lid, set(self._by_id))
                elif prop and prop not in LAYER_REF_PROPS and prop not in L:
                    self.issue('error', f'формула: у слоя «{lid}» нет свойства «{prop}»', where, prop,
                               {k for k, v in L.items() if isinstance(v, Prop)} | LAYER_REF_PROPS)
            for q, lid in re.findall(r'''(?<![\w.])follow\(\s*(['"])(.+?)\1''', src):
                if lid not in self._by_id:
                    self.issue('error', f'формула follow() ссылается на слой «{lid}», которого нет в этой композиции', where, lid, set(self._by_id))
            for q, name in re.findall(r'''var\(\s*(['"])(.+?)\1\s*\)''', src):
                if name not in names:
                    self.issue('error', f'формула читает var("{name}"), а в film.vars такой нет', where, name, names)
            for q, name, q2, what in re.findall(r'''(?<![\w.])pose\(\s*(['"])(.+?)\1\s*,\s*(['"])(.+?)\3\s*\)''', src):
                f, P = self, None
                while f is not None and P is None:
                    P, f = f.poses.get(name), f._parent_film
                if P is None:
                    self.issue('error', f'формула читает pose("{name}", …), а в film.poses такой нет', where, name, set(self.poses))
                elif what not in P['defaults']:
                    self.issue('error', f'у позы «{name}» нет значения «{what}»', where, what, set(P['defaults']))
                else:
                    lid_ref = where.split('.')[0]
                    if lid_ref in self._by_id:
                        fc = self
                        while fc is not None:
                            for ev in getattr(fc, 'events', {}).values():
                                if name in ev['poses']:
                                    ev['auto_layers'].add(lid_ref)
                            fc = fc._parent_film
            for q, ename in re.findall(r'''(?<![\w.])(?:event|impulse)\(\s*(['"])(.+?)\1''', src):
                ev = self._find_event(ename)
                if ev is None:
                    self.issue('error', f'формула ссылается на событие «{ename}», которого нет в film.events', where, ename, self._known_events())
                else:
                    self._note_event_ref(ev, where)
            if re.search(r'(?<![\w.])(amp|band)\(', src):   # a sound named in a formula must be there
                _sound().check_formula(self, src, where)
            for m in re.finditer(r'''(?<![\w.])track\(\s*(['"])(.+?)\1\s*(?:,\s*(['"])(.+?)\3\s*)?\)(?:\.at\([^)]*\))?(?:\.(\w+))?''', src):
                try:                                           # a track named in a formula: the video layer, its file, the name
                    _track().find(self, m.group(2), m.group(4))
                except ValueError as e:
                    self.issue('error', str(e), where)
                if m.group(5) and m.group(5) not in _track().PROPS:
                    self.issue('error', f'у трека нет свойства «{m.group(5)}»', where, m.group(5), set(_track().PROPS))
        for where, lid, tlid in getattr(self, '_ik_targets', ()):
            if tlid not in self._by_id:
                self.issue('error', f'цель IK ссылается на слой «{tlid}», которого нет в этой композиции', where, tlid, set(self._by_id))
            elif tlid == lid:
                self.issue('error', 'цепочка IK не может целиться в свой собственный слой', where)
        for ename, ev in getattr(self, 'events', {}).items():
            for elid in ev['layers']:
                if elid not in self._by_id:
                    self.issue('error', f'layers события «{ename}»: нет слоя «{elid}» в этой композиции', ev['where'], elid, set(self._by_id))
        for lname, lt in getattr(self, 'lights', {}).items():
            if lt['layer'] is not None and lt['layer'] not in self._by_id:
                self.issue('error', f'источник света «{lname}» ссылается на слой «{lt["layer"]}», которого нет в этой композиции', lt['where'], lt['layer'], set(self._by_id))
        known_lights = set(self.all_light_names())
        for L in self.layers:
            for fx in L.get('effects') or ():
                if fx['name'] in ('relight', 'crystal_glass'):
                    ln = str(fx['p'].get('light') or '').strip()
                    if ln and ln not in known_lights:
                        self.issue('error', f'{fx["name"]}.light: в film.lights нет источника «{ln}»', L['id'], ln, known_lights)
            if L.get('occlude_by') is not None:
                olid = L['occlude_by']['layer']
                if olid not in self._by_id:
                    self.issue('error', f'occlude_by: нет слоя «{olid}» в этой композиции', L['id'], olid, set(self._by_id))
                elif olid == L['id']:
                    self.issue('error', 'occlude_by: слой не может перекрывать сам себя', L['id'])
            if L.get('shatter') is not None and L['shatter'].get('point_layer'):
                plid = L['shatter']['point_layer']
                if plid not in self._by_id:
                    self.issue('error', f'shatter.point: нет слоя «{plid}» в этой композиции', L['id'], plid, set(self._by_id))
            ufl = L.get('use_film_lights')
            if isinstance(ufl, tuple):
                for ln in ufl:
                    if ln not in known_lights:
                        self.issue('error', f'use_film_lights: в film.lights нет источника «{ln}»', L['id'], ln, known_lights)
        for a_tr in getattr(self, 'audio', ()):
            if a_tr.get('pan_to') and a_tr['pan_to'] not in self._by_id:
                self.issue('error', f'pan_to: нет слоя «{a_tr["pan_to"]}» в этой композиции', a_tr['where'], a_tr['pan_to'], set(self._by_id))

    def cutout(self, lid, L):
        """`cutout: true | {invert, feather}` on a video or image layer → the layer with a matte, and the hidden layer
        that is it: the file's matte (shot.matte.mp4 / photo.matte.png, made by `kadr matte`) in the same place, at the
        same time, steadied the same way"""
        from . import matte as mt
        spec = {} if L['cutout'] is True else L['cutout']
        out = {k: v for k, v in L.items() if k != 'cutout'}
        if L.get('type') not in ('video', 'image') or not isinstance(spec, dict) or any(k not in ('invert', 'feather') for k in spec):
            self.issue('error', 'cutout: true или {invert: true, feather: px} — у слоя video или image', lid)
            return out, None, None
        src = mt.out_path(str(L.get('src', '')))
        if not os.path.exists(self.resolve(src)):
            self.issue('error', f'у файла нет вырезки: сначала kadr matte {L.get("src")}', lid)
            return out, None, None
        same = ('type', 'position', 'shift', 'z', 'scale', 'rotation', 'anchor', 'skew', 'rotation_x', 'rotation_y', 'perspective', 'perspective_origin', 'corner_pin',
                'parent', 'in', 'out', 'size', 'crop', 'flip', 'from', 'speed', 'segments', 'loop', 'until', 'time', 'frame_blend', 'stabilize', 'seq_offset')
        hidden = {k: L[k] for k in same if k in L}
        hidden.update(id=f'{lid}.cutout', src=src)
        if L.get('stabilize'):
            hidden['stab_of'] = L['src']                       # its frames are moved by the footage's own camera path
        if L.get('reframe') and L.get('type') == 'video':
            hidden['reframe'], hidden['reframe_of'] = L['reframe'], L['src']   # …and slid with the footage's own person
        if spec.get('feather'):
            hidden['blur'] = float(spec['feather']) / 2
        return out, hidden, {'src': hidden['id'], 'mode': 'luma_inverted' if spec.get('invert') else 'luma'}

    def curve_mask(self, lid, L):
        """`mask: {d | points | shape… | paths, feather, invert, space}` → the layer without `mask`, the hidden shape
        layer that draws it, and its matte descriptor (composes cleanly with cutout and matte)"""
        m = dict(L['mask'])
        feather, invert, space = m.pop('feather', 0), bool(m.pop('invert', False)), m.pop('space', 'frame')
        if space not in ('frame', 'layer'):
            self.issue('error', 'mask.space: frame (координаты кадра) или layer (координаты слоя, маска едет с ним)', lid)
        shape = {'id': f'{lid}.mask', 'type': 'shape', 'fill': '#ffffff', 'position': [0, 0], **m}
        if feather:                                            # the blur whose soft edge is about `feather` px wide
            half = (lambda v: v / 2 if isinstance(v, (int, float)) else v)
            shape['blur'] = {k: (half(v) if k != 'ease' else v) for k, v in feather.items()} if isinstance(feather, dict) else \
                (f'=({feather[1:]}) / 2' if isinstance(feather, str) and feather.startswith('=') else half(feather))
        for k in ('in', 'out'):
            if k in L:
                shape[k] = L[k]
        if space == 'layer':
            shape['parent'], shape['blur_space'] = lid, 'layer'
        out = {k: v for k, v in L.items() if k != 'mask'}
        return out, shape, {'src': shape['id'], 'mode': 'alpha_inverted' if invert else 'alpha'}

    def outline(self, S, where, lid):
        """the fields of one outline — a shape layer's own, or an item of its `paths` (kadr/paths.py): shape, size,
        radius, points / d (plain, or keys {time: value} that morph), a text's font and run along a curve"""
        o = {}
        o['shape'] = S.get('shape', 'text' if 'text' in S else 'path' if 'd' in S else 'polyline' if 'points' in S else 'rect')
        if o['shape'] not in ('rect', 'ellipse', 'star', 'line', 'polyline', 'polygon', 'path', 'text'):
            self.issue('error', f'{where}: shape «{o["shape"]}»: rect, ellipse, star, line, polyline, polygon, path или text', lid)
        o['size'] = self.prop(S.get('size', [100, 100]), f'{where}.size', 2)
        if o['shape'] == 'star':                               # Figma's Star tool: points and the inner radius's share
            n = S.get('count', 5)
            if not isinstance(n, int) or isinstance(n, bool) or not 3 <= n <= 200:
                self.issue('error', f'{where}: count «{n}» — число лучей звезды, целое от 3 (как Count у звезды в Figma)', lid)
                n = 5
            o['count'] = n
            o['ratio'] = self.prop(S.get('ratio', 0.382), f'{where}.ratio')      # Figma's default Ratio: 38.2 %
            r = o['ratio']
            if not r.keys and r.expr is None and not 0 < r.value <= 1:
                self.issue('error', f'{where}: ratio {r.value:g} — доля внутреннего радиуса звезды от 0 до 1 (Ratio в Figma: 38.2 % → 0.382)', lid)
        elif 'count' in S or 'ratio' in S:
            self.issue('error', f'{where}: count и ratio — у звезды (shape: star)', lid)
        o['radius'] = self.prop(S.get('radius', 0), f'{where}.radius')    # corner radius; animates (a bar → a pill)
        o['closed'] = bool(S.get('closed', o['shape'] == 'polygon'))
        o['keys'], o['key_kind'] = None, None
        d, pts = S.get('d'), S.get('points', [])
        as_pts = lambda v: tuple(tuple(map(float, q)) for q in v)
        if isinstance(d, dict) or isinstance(pts, dict):       # a morph: {time: outline, …, ease}
            kd = d if isinstance(d, dict) else pts
            default = kd.get('ease', 'inOut')
            keys = []
            for k, v in kd.items():
                if k == 'ease':
                    continue
                e = default
                if isinstance(v, dict):
                    e, v = v.get('ease', default), v.get('v')
                keys.append((self.time(k, where), str(v) if isinstance(d, dict) else as_pts(v), e))
            keys.sort(key=lambda k: k[0])
            if not keys:
                self.issue('error', f'{where}: у морфинга нет ни одного ключа', lid)
                keys = [(0.0, '' if isinstance(d, dict) else (), default)]
            o['keys'], o['key_kind'] = keys, 'd' if isinstance(d, dict) else 'points'
            d, pts = (keys[0][1], []) if isinstance(d, dict) else (None, keys[0][1])
        o['points'] = [tuple(map(float, q)) for q in pts]
        o['d'] = d
        if o['shape'] == 'text':                               # a text's outlines: «Create Shapes from Text»
            o['text'] = str(S.get('text', ''))
            o['font'] = self.resolve_fonts(S.get('font', 'Arial'), S.get('weight'), lid)
            self.glyphs(o['font'], o['text'], lid)
            ft_ = S.get('features') or []
            ft_ = [f"{'' if on else '-'}{k}" for k, on in ft_.items()] if isinstance(ft_, dict) else [str(x) for x in (ft_ if isinstance(ft_, list) else [ft_])]
            o['features'] = ','.join(ft_)
            o['font_size'] = self.prop(S.get('font_size', 48), f'{where}.font_size')
            o['tracking'], o['line_height'] = float(S.get('tracking', 0)), float(S.get('line_height', 1.2))
            o['align'] = S.get('align', 'left')
            o['along'] = str(S['along']) if S.get('along') else None            # Path Text: the curve the glyphs ride
            o['along_offset'] = self.prop(S.get('along_offset', 0), f'{where}.along_offset')
        return o

    def own_shader(self, got, where, lid):
        """`{type: shader, src: file.wgsl | code: "…", …params}` → the effect's (fn, params, grow), None with an issue"""
        from . import shader
        sh = self.shader_of(got, where, lid, shader.RESERVED)
        return shader.effect_def(sh) if sh is not None else None

    def shader_of(self, got, where, lid, not_params):
        """the film's own shader of an effect entry or a shader layer: a file's `//!` header names its params; for
        inline code the entry's own keys (all but `not_params`) are the params. None with an issue"""
        from . import shader
        try:
            if got.get('src'):
                path = self.resolve(got['src'])
                if not os.path.exists(path):
                    self.issue('error', f'{where}: нет файла шейдера {got["src"]}', lid)
                    return None
                return shader.load(path)
            if got.get('code'):
                extra = {}
                for k, v in got.items():
                    if k in not_params or k in shader.RESERVED:
                        continue
                    pv = self.param(v, f'{where}.{k}')
                    extra[k] = v if isinstance(v, str) and v.startswith('#') else (pv.at(0.0) if isinstance(pv, Prop) else pv)
                return shader.parse(str(got['code']), 'inline', extra_params=extra)
            self.issue('error', f'{where}: шейдеру нужен src (файл .wgsl) или code (текст)', lid)
        except shader.ShaderError as e:
            self.issue('error', f'{where}: {e}', lid)
        return None

    def param(self, v, where):
        """a plugin's parameter: numbers, number lists, keyframes and formulas animate; a #colour becomes (r, g, b);
        anything else is passed as it is"""
        if isinstance(v, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', v):
            return color(v)
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, (int, float)) or (isinstance(v, str) and v.startswith('=')) or \
                (isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)) or \
                (isinstance(v, dict) and v and all(k == 'ease' or not isinstance(k, str) or k.startswith(('word:', 'beat:', 'event:', '=')) for k in v)):
            return self.prop(v, where)
        return v

    def interp_mode(self, v, where):
        """how a gradient mixes its stops: premultiplied (default — as CSS: red → transparent fades red, not through
        black) or straight (colour and alpha apart — what Kadr did before 16.11.2026)"""
        m = v.get('interpolate', 'premultiplied')
        if m not in ('premultiplied', 'straight'):
            self.issue('error', f'interpolate «{m}»: premultiplied или straight', where)
        return m != 'straight'

    def paint(self, v, where):
        """a colour or {gradient: linear | radial, stops: [[pos, colour, alpha], …], from, to | center, radius}"""
        if not isinstance(v, dict):
            hx = str(v).lstrip('#')
            return color(v) + ((int(hx[6:8], 16) / 255,) if isinstance(v, str) and len(hx) == 8 else ())   # #rrggbbaa
        kind = v.get('gradient', 'linear')
        if kind not in ('linear', 'radial', 'conic'):
            self.issue('error', f'gradient «{kind}»: linear, radial или conic', where)
        def alpha(st):                                         # [pos, colour, alpha] or the colour's own #rrggbbaa
            if len(st) > 2:
                return float(st[2])
            hx = str(st[1]).strip().lstrip('#')
            return int(hx[6:8], 16) / 255 if isinstance(st[1], str) and len(hx) == 8 else 1.0
        stops = tuple((float(st[0]), color(st[1]), alpha(st)) for st in v.get('stops', []))
        if len(stops) < 2:
            self.issue('error', 'нужно хотя бы две точки stops: [позиция 0..1, цвет, прозрачность]', where)
        for k in v:
            if k not in ('gradient', 'stops', 'from', 'to', 'center', 'radius', 'angle', 'interpolate'):
                self.issue('error', f'у градиента нет поля «{k}»', where, k, {'gradient', 'stops', 'from', 'to', 'center', 'radius', 'angle', 'interpolate'})
        return {'kind': kind, 'stops': stops, 'premul': self.interp_mode(v, where),
                **{k: (tuple(map(float, v[k])) if k not in ('radius', 'angle') else float(v[k])) for k in ('from', 'to', 'center', 'radius', 'angle') if k in v}}

    def _apply_group_layouts(self):
        """auto-stack direct children of any `group` with `layout: {dir: column | row, gap, align}` around the group's pivot"""
        from .render import content_size, anchor, text_ink_y, text_of, text_size_of, layout_args
        for G in self.layers:
            if G['type'] != 'group' or not G.get('layout'):
                continue
            kids = [C for C in self.layers if C.get('parent_layer') is G and not C.get('mask_of') and 'position' not in C['raw']]
            if not kids:
                continue
            lay = G['layout']
            d_, gap, al_ = lay['dir'], lay['gap'], lay['align']
            gx, gy = G['pivot'].at(G['in'])
            metrics = []
            for C in kids:
                if C['type'] == 'text' and d_ == 'column' and al_ in ('left', 'right', 'center') and 'align' not in C['raw']:
                    C['align'] = al_
                tc = max(G['in'], C['in'])
                bw, bh = content_size(self, C, tc)
                sc = C['scale'].at(tc) if isinstance(C.get('scale'), Prop) else 1.0
                sx, sy = (abs(sc[0]), abs(sc[1])) if isinstance(sc, tuple) else (abs(sc), abs(sc))
                if C['type'] == 'shape':
                    from .render import shape_path, shape_anchor
                    sb = shape_path(C, tc).computeTightBounds()
                    ax_px, ay_px = shape_anchor(C, tc)
                    # visual bounds relative to C's position: [(sb.left - ax)*sx .. (sb.right - ax)*sx]
                    x_lo, x_hi = (sb.left() - ax_px) * sx, (sb.right() - ax_px) * sx
                    y_lo, y_hi = (sb.top() - ay_px) * sy, (sb.bottom() - ay_px) * sy
                else:
                    ax, ay = anchor(C, (bw, bh), tc)
                    iy = (0.0, 1.0)
                    if C['type'] == 'text':
                        txt = text_of(C, tc)
                        iy = text_ink_y(C['font'], text_size_of(C, txt), txt, *layout_args(C)) or (0.0, 1.0)
                    x_lo, x_hi = -bw * ax * sx, bw * (1.0 - ax) * sx
                    y_lo, y_hi = (iy[0] - ay) * bh * sy, (iy[1] - ay) * bh * sy
                metrics.append((C, x_lo, x_hi, y_lo, y_hi, max(0.0, x_hi - x_lo), max(0.0, y_hi - y_lo)))
            if d_ == 'column':
                total = sum(m[6] for m in metrics) + gap * (len(metrics) - 1)
                cur = gy - total * 0.5
                max_w = max((m[5] for m in metrics), default=0.0)
                for C, x_lo, x_hi, y_lo, y_hi, vw, vh in metrics:
                    py = cur - y_lo
                    if al_ == 'left':
                        px = (gx - max_w * 0.5) - x_lo
                    elif al_ == 'right':
                        px = (gx + max_w * 0.5) - x_hi
                    else:
                        px = gx - 0.5 * (x_lo + x_hi)
                    C['position'] = Prop(value=(float(px), float(py)))
                    cur += vh + gap
            else:
                total = sum(m[5] for m in metrics) + gap * (len(metrics) - 1)
                cur = gx - total * 0.5
                max_h = max((m[6] for m in metrics), default=0.0)
                for C, x_lo, x_hi, y_lo, y_hi, vw, vh in metrics:
                    px = cur - x_lo
                    if al_ == 'top':
                        py = (gy - max_h * 0.5) - y_lo
                    elif al_ == 'bottom':
                        py = (gy + max_h * 0.5) - y_hi
                    else:
                        py = gy - 0.5 * (y_lo + y_hi)
                    C['position'] = Prop(value=(float(px), float(py)))
                    cur += vw + gap

    def key_times(self, layer):
        ts = set()
        for k in ('position', 'shift', 'scale', 'z', 'zoom'):
            p = layer.get(k)
            if isinstance(p, Prop):
                ts.update(p.times())
        return sorted(ts)
