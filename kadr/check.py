"""kadr check — the agent's eyes, as text. Every finding names the time, the voice-over word there and the layer."""
import math, os
import numpy as np
from .doc import Issue
from .media import probe
from .render import bbox, place, content_size, shape_path, text_ink_y, text_of, text_size_of, phrase_at, layout_args

SAFE = 0.05            # title-safe margin, share of the frame
READ_SPEED = 20.0      # px per frame above which moving text is hard to read
CPS = 20.0             # caption characters per second above which they can't be read
JERK = 1.5             # px per frame: sudden change of velocity


def ranges(frames):
    """consecutive frame numbers → [(first, last)]"""
    out = []
    for i in frames:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def event_jerk_frames(film, L):
    """Frame indices where a sudden velocity change on layer `L` is an expected impact from `film.events`
    (only inside each event's narrow window; random jerks elsewhere on the same layer are still reported)."""
    from .render import effective_z
    fps = film.fps
    chain_ids = set()
    exempt = set()
    q = L
    while q is not None:
        chain_ids.add(q['id'])
        for pkey in ('position', 'shift'):
            pr = q.get(pkey)
            for tb in getattr(pr, 'bounce_times', ()):
                ib = int(round(tb * fps))
                for fi in range(ib - 2, ib + 3):
                    exempt.add(fi)
        q = q.get('parent_layer')
    cam_id = film.camera['id'] if getattr(film, 'camera', None) is not None else None
    uses_cam = cam_id is not None and effective_z(L, L['in']) is not None
    f = film
    while f is not None:
        for ev in (getattr(f, 'events', None) or {}).values():
            who = (ev['layers'] | ev['collide_pair']) if ev.get('explicit_layers') else (ev['auto_layers'] | ev['collide_pair'])
            if (chain_ids & who) or (uses_cam and cam_id in who):
                i_ev = int(round(ev['t'] * fps))
                w_f = ev['window_frames']
                if w_f is None:
                    pre_f, post_f = max(2, int(round(0.07 * fps))), max(4, int(round(0.20 * fps)))
                else:
                    pre_f, post_f = w_f, w_f + 1
                for fi in range(i_ev - pre_f, i_ev + post_f + 1):
                    exempt.add(fi)
        f = getattr(f, '_parent_film', None)
    return exempt


def top_edge(film, L, t, p):
    """the layer's top side on screen as a vector (from its left corner to its right one), px — how large the layer
    is and which way it is turned, in two numbers that change smoothly when it turns, grows or flips over in 3D.
    (The width of its upright box, measured before, has a kink each time a turning layer's angle passes zero —
    w·|cos| + h·|sin| — and every steadily turning gear, wheel and clock hand was reported as jerking.)"""
    if L['type'] == 'shape':
        b = shape_path(L, t).computeTightBounds()
        x0, x1, y0 = b.left(), b.right(), b.top()
    else:
        x0, x1, y0 = 0.0, content_size(film, L, t)[0], 0.0
    if p.mat is not None:
        a, b_ = p.mat @ np.array([x0, y0, 1.0]), p.mat @ np.array([x1, y0, 1.0])
        return np.array([b_[0] / b_[2] - a[0] / a[2], b_[1] / b_[2] - a[1] / a[2]])
    th = math.radians(p.rot if p.rot is not None else (L['rotation'].at(t) if L.get('rotation') else 0.0))
    return p[2] * (x1 - x0) * np.array([math.cos(th), math.sin(th)])


FIRST = ('обрезан текст',)      # what must not be missed stands right after the errors


def report(issues):
    """the findings as text: errors first, then what is cut by the frame, then the rest in the film's order; the last
    line counts them by kind — sixty lines are read when their first ones are the ones that matter"""
    rank = lambda x: 0 if x.level == 'error' else 1 if getattr(x, 'kind', '') in FIRST else 2
    rows = sorted(issues, key=rank)                            # stable: the film's order within a rank
    if not rows:
        return '— замечаний нет'
    kinds = {}
    for x in rows:
        k = 'ошибки' if x.level == 'error' else (getattr(x, 'kind', '') or 'прочее')
        kinds[k] = kinds.get(k, 0) + 1
    tail = f'— {len(rows)} замечаний' + (': ' + ', '.join(f'{k} {n}' for k, n in kinds.items()) if len(kinds) > 1 or 'прочее' not in kinds else '')
    return '\n'.join([str(x) for x in rows] + [tail])


def _safe_margins(film, safe_spec):
    """→ (left, top, right, bottom, right_panel_or_None) in frame px"""
    W, H = film.W, film.H
    if safe_spec in ('reels', 'shorts', 'tiktok'):
        ml = W * (54.0 / 1080.0)
        mr = W * (54.0 / 1080.0)
        mt = H * (220.0 / 1920.0)
        mb = H * ((480.0 if safe_spec == 'tiktok' else 450.0) / 1920.0)
        rp = (W * (960.0 / 1080.0), H * (1150.0 / 1920.0)) if H > W else None
        return ml, mt, mr, mb, rp
    if isinstance(safe_spec, dict):
        rp = tuple(map(float, safe_spec['right_panel'])) if 'right_panel' in safe_spec else None
        return (float(safe_spec.get('left', W * SAFE)), float(safe_spec.get('top', H * SAFE)),
                float(safe_spec.get('right', W * SAFE)), float(safe_spec.get('bottom', H * SAFE)), rp)
    return W * SAFE, H * SAFE, W * SAFE, H * SAFE, None


def _rel_luma(rgb255):
    c = np.clip(np.asarray(rgb255, np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def _detect_faces_cached(src, is_video=True):
    """→ dict(w, h, fps, step, faces=[[fx, fy, fw, fh], ...]) in source px (cached in ~/.kadr/cache or read from .frame.json)"""
    import hashlib, json, subprocess
    from .track import sidecar
    if is_video:
        sc = sidecar(src, 'frame')
        if os.path.exists(sc):
            try:
                d = json.load(open(sc, encoding='utf-8'))
                rows = d.get('rows') or []
                return dict(w=d['clip']['w'], h=d['clip']['h'], fps=d['clip']['fps'], step=d['step'],
                            faces=[[r[7], r[8], r[9], r[10]] for r in rows])
            except Exception:
                pass
    st = os.stat(src)
    key = hashlib.sha1(f'{os.path.abspath(src)}|{st.st_mtime_ns}|{st.st_size}'.encode()).hexdigest()[:16]
    cdir = os.path.expanduser('~/.kadr/cache')
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, f'faces_{key}.json')
    if os.path.exists(cpath):
        try:
            return json.load(open(cpath, encoding='utf-8'))
        except Exception:
            pass
    from .matte import tool
    try:
        exe = tool()
    except Exception:
        return None
    if is_video:
        p = probe(src)
        sw, sh, fps = p['w'], p['h'], max(1.0, p.get('fps', 25.0))
        step = max(1, int(round(fps / 5.0)))
    else:
        from .render import image_size
        sw, sh = image_size(src, None)
        fps, step = 1.0, 1
    k = min(1.0, 480.0 / max(sw, sh, 1))
    w = max(16, int(round(sw * k / 2)) * 2)
    h = max(16, int(round(sh * k / 2)) * 2)
    vf = f"select='not(mod(n\\,{step}))',scale={w}:{h}:flags=area" if is_video else f'scale={w}:{h}:flags=area'
    cmd = ['ffmpeg', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-i', src, '-an', '-vf', vf]
    if is_video:
        cmd += ['-fps_mode', 'passthrough']
    else:
        cmd += ['-frames:v', '1']
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'bgra', '-']
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    r = subprocess.run(exe + [str(w), str(h), 'faces'], stdin=dec.stdout, capture_output=True)
    dec.stdout.close()
    dec.wait()
    if r.returncode != 0:
        return None
    kx, ky = sw / w, sh / h
    faces = []
    for ln in r.stdout.decode('utf-8', 'replace').splitlines():
        vals = [float(v) for v in ln.split()]
        if len(vals) == 4:
            faces.append([round(vals[0] * kx, 1), round(vals[1] * ky, 1), round(vals[2] * kx, 1), round(vals[3] * ky, 1)]
                         if vals[0] >= 0 and vals[2] > 0 else [-1.0, -1.0, -1.0, -1.0])
    res = dict(w=sw, h=sh, fps=fps, step=step, faces=faces)
    try:
        json.dump(res, open(cpath, 'w', encoding='utf-8'))
    except OSError:
        pass
    return res


def _screen_face_box(film, V, vbox, t, fdata):
    """Map source face [fx, fy, fw, fh] at film time `t` onto screen px (inner 80% core facial features), or None"""
    if vbox is None or not fdata or not fdata.get('faces'):
        return None
    faces = fdata['faces']
    if V['type'] == 'video':
        from .render import video_time
        vt = max(0.0, video_time(V, t))
        idx = min(len(faces) - 1, max(0, int(round(vt * fdata['fps'] / max(1, fdata['step'])))))
    else:
        idx = 0
    fx, fy, fw, fh = faces[idx]
    if fx < 0 or fw <= 0 or fh <= 0:
        return None
    cx0, cy0, cw, ch = V['crop'] if V.get('crop') else (0.0, 0.0, float(fdata['w']), float(fdata['h']))
    if cw <= 0 or ch <= 0:
        return None
    ux0, uy0 = (fx - cx0) / cw, (fy - cy0) / ch
    ux1, uy1 = (fx + fw - cx0) / cw, (fy + fh - cy0) / ch
    if V.get('flip'):
        ux0, ux1 = 1.0 - ux1, 1.0 - ux0
    if ux1 <= 0.0 or uy1 <= 0.0 or ux0 >= 1.0 or uy0 >= 1.0:
        return None
    bx0, by0, bx1, by1 = vbox
    bw, bh = bx1 - bx0, by1 - by0
    sx0, sy0 = bx0 + ux0 * bw, by0 + uy0 * bh
    sx1, sy1 = bx0 + ux1 * bw, by0 + uy1 * bh
    # Core facial zone (eyes, nose, mouth — inner 80%) so hair fringe doesn't false-trigger
    mx, my = (sx1 - sx0) * 0.10, (sy1 - sy0) * 0.10
    return (sx0 + mx, sy0 + my, sx1 - mx, sy1 - my)


def run(film, strict=False, safe=None, contrast=False, avoid_faces=False, pacing=False):
    """strict=False: layers a channel style drew are its design — their motion curves and edge positions were matched to
    the channel's films once (kadr check --strict on the style's examples), so only what the document decides is judged"""
    fps, N = film.fps, film.frames
    safe_spec = safe if safe is not None else getattr(film, 'safe', None)
    do_contrast = bool(contrast) or safe_spec in ('reels', 'shorts', 'tiktok')
    do_faces = bool(avoid_faces) or bool(getattr(film, 'avoid_faces', False))
    do_pacing = bool(pacing) or bool(getattr(film, 'pacing', False)) or safe_spec in ('reels', 'shorts', 'tiktok')
    styled = set() if strict else getattr(film, 'by_style', set())
    issues = list(film.issues)
    seen = set()
    for L in film.layers:                                      # a shader that does not compile: the compiler's own words
        for fx in L.get('effects') or []:
            sh = getattr(fx['def'][0], 'shader', None)
            if sh is not None and sh.key not in seen:
                seen.add(sh.key)
                err = sh.compile_error()
                if err:
                    issues.append(Issue('error', f'шейдер {sh.name} не собирается:\n{err}', L['id']))

    for L in film.layers:                                      # a counter's text is a formula: its characters are known only by asking
        if L['type'] == 'text' and L.get('text_expr') is not None:
            from .render import missing_glyphs
            a_, b_ = L['in'], min(L['out'], film.duration)
            seen_txt = ''
            for j in range(9):
                try:
                    seen_txt += str(L['text_expr'].at(a_ + (b_ - a_) * j / 8))
                except Exception:                              # a formula that fails is reported where formulas are
                    break
            try:
                miss = missing_glyphs(L['font'], seen_txt)
            except (OSError, ValueError):
                miss = []
            if miss:
                issues.append(Issue('warn', 'в шрифте ' + L['font'].split('#')[0] + ' нет знаков ' + ', '.join(f'«{c}» (U+{ord(c):04X})' for c in miss[:8])
                                    + ' — на их месте будет пустой прямоугольник. Дайте запасной шрифт списком (font: [свой, Inter-Regular]) или замените знак', L['id']))

    def paragraph_overflow(L):                                 # a paragraph box lower than its lines: the lines below its bottom are not drawn
        pb = L.get('box') if L['type'] == 'text' else None
        if pb is None or pb[1] is None or L.get('text_expr') is not None or not isinstance(L.get('text'), str):
            return
        from .render import text_lines
        try:
            _, rows, _ = text_lines(L['font'], L['size'], L['text'], *layout_args(L))
        except (OSError, ValueError):
            return
        step = L['line_height'] * L['size']
        need = step * len(rows)
        if need > pb[1] + 0.5:
            issues.append(Issue('error', f'текст не влез в рамку box {pb[0]:g}×{pb[1]:g}: {len(rows)} строк по {step:g} px = {need:g} px, '
                                         f'видно {int((pb[1] + 0.5) // step)} — нижние строки срезаны (в Figma они вылезли бы за рамку). Увеличьте высоту box (или auto), ширину, или сократите текст', L['id']))
    for L_ in film.layers:
        paragraph_overflow(L_)

    PART = {'label': 'подпись', 'src': 'источник', 'spname': 'имя в плашке', 'spsub': 'подпись в плашке', 'spbar': 'полоса плашки',
            'st1': 'штамп', 'st2': 'штамп, вторая строка', 'stline': 'штамп, линия', 'paper': 'бумага', 'ghost': 'номер главы',
            'kicker': 'надзаголовок', 'title': 'заголовок'}

    OVERLAYS = {'label', 'src', 'spname', 'spsub', 'st1', 'st2'}     # parts any shot may carry; the rest is the element's own layout

    def owner(lid):
        sid = max((s for s in getattr(film, 'shot_kinds', {}) if lid == s or lid.startswith(s + '_')), key=len, default=None)
        return sid, (lid[len(sid) + 1:] if sid else lid)

    def named(lid):
        """a layer made from a shot is reported as that shot and its part: «кадр genda (print) → подпись»"""
        names = []
        for part in lid.split(' × '):
            sid = max((s for s in getattr(film, 'shot_kinds', {}) if part == s or part.startswith(s + '_')), key=len, default=None)
            if sid is None:
                names.append(part)
                continue
            rest = part[len(sid) + 1:]
            names.append(f'кадр {sid} ({film.shot_kinds[sid]})' + (f' → {PART.get(rest, rest)}' if rest else ''))
        return ' × '.join(names)

    def at(i0, i1, lid, msg, level='warn', kind=''):
        lid = named(lid)
        t0, t1 = i0 / fps, i1 / fps
        w = film.word_near(t0)
        span = f'{t0:.2f} с' if i0 == i1 else f'{t0:.2f}–{t1:.2f} с'
        x = Issue(level, msg, f'{span}{f" («{w}»)" if w else ""} {lid}')
        x.kind = kind
        issues.append(x)

    if any(L['z'] is not None for L in film.layers if L['type'] != 'camera') and film.camera is None:
        issues.append(Issue('warn', 'у слоёв есть z, но нет камеры — z игнорируется'))

    # Service map layers (*.depth.png / *.matte.*) accidentally left visible on screen instead of visible: false
    stencils = {m['src'] for L in film.layers for m in (L.get('mattes') or ([L['matte']] if L.get('matte') else []))
                if m.get('mode') != 'popout'}
    map_ids = {fx['map'] for L in film.layers for fx in (L.get('effects') or []) if fx.get('map') and fx['map'] != 'backdrop'}
    for L in film.layers:
        if L['id'] in stencils or not L.get('visible', True) or L['type'] not in ('image', 'video'):
            continue
        low_src = os.path.basename(str(L.get('src', ''))).lower()
        if '.depth.' in low_src or '.matte.' in low_src or (L['id'] in map_ids and low_src.startswith(('depth', 'disp', 'map_'))):
            issues.append(Issue('warn', f'слой-карта «{L["id"]}» ({os.path.basename(L["src"])}) оставлен видимым и нарисуется поверх кадра — добавьте visible: false', L['id']))

    for L in film.layers:
        span = L['out'] - L['in'] if L['type'] != 'camera' else 0
        if L['type'] != 'camera' and L['fade_in'] + L['fade_out'] > span + 1e-6:
            at(int(L['in'] * fps), int(L['in'] * fps), L['id'], f'fade_in + fade_out = {L["fade_in"] + L["fade_out"]:.2f} с длиннее самого слоя ({span:.2f} с)')
        if L['type'] == 'video' and L.get('remap') is not None:
            p = probe(L['src'])
            late = [f_ for f_ in range(int(L['in'] * fps), int(L['out'] * fps)) if not (-1e-3 <= L['remap'].at(f_ / fps) <= p['duration'] + 1e-3)]
            for a_, b_ in ranges(late):
                at(a_, b_, L['id'], f'time уводит за пределы исходника (длина {p["duration"]:.2f} с) — там стоит крайний кадр')
            if L.get('volume') is not None or L.get('loudness') is not None:
                from .audio import remap_audio_segments
                if not remap_audio_segments(L, p['duration']):
                    issues.append(Issue('warn', 'у клипа с нелинейным time (Time Remap) звука нет: звук играет только на линейных участках скорости 0.25×…4×', L['id']))
        elif L['type'] == 'video' and L.get('segments'):
            p = probe(L['src'])
            for si, (s0, s1) in enumerate(L['segments']):
                if s1 > p['duration'] + 1e-3:
                    at(int(L['in'] * fps), int(L['out'] * fps) - 1, L['id'],
                       f'segments[{si}] = [{s0:.2f}, {s1:.2f}] выходит за длину исходника ({p["duration"]:.2f} с)', 'error')
            if (L.get('volume') is not None or L.get('loudness') is not None) and not p['audio']:
                issues.append(Issue('warn', 'volume/loudness задан, но в исходнике нет звука', L['id']))
        elif L['type'] == 'video':
            p = probe(L['src'])
            need = L['from'] + span * L['speed']
            if not L['loop'] and need > p['duration'] + 1e-3:
                t_end = L['in'] + (p['duration'] - L['from']) / L['speed']
                at(int(t_end * fps), int(L['out'] * fps) - 1, L['id'],
                   f'съёмка кончается на {p["duration"]:.2f} с исходника, а нужна до {need:.2f} с — дальше стоит последний кадр')
            if L['from'] < 0 or L['from'] >= p['duration']:
                at(int(L['in'] * fps), int(L['in'] * fps), L['id'], f'from = {L["from"]:.2f} с вне исходника (длина {p["duration"]:.2f} с)', 'error')
            if L.get('volume') is not None and not p['audio']:
                issues.append(Issue('warn', 'volume задан, но в исходнике нет звука', L['id']))
        if L['type'] == 'captions':
            for ph in L['phrases']:
                chars = len(ph['text'].replace('\n', ' '))
                cps = chars / max(0.01, ph['end'] - ph['start'])
                if cps > CPS:
                    at(int(ph['start'] * fps), int(ph['end'] * fps), L['id'], f'подпись «{ph["text"][:40]}…» читать {cps:.0f} знаков/с (порог {CPS:.0f})')

    # ---- what is said, and what is not (17.11.2026: five reels gave 590 findings, and the true ones — headlines cut
    # by the frame's edge — were lost among them). A finding is about what is seen and stays:
    #   · the layer as it is shown: its own opacity times every group's it hangs on (a text in a hidden group is not seen);
    #   · a text's letters, not its line box (the box is taller than the ink by the line spacing: two tight lines
    #     «overlapped», a big digit «left the safe zone» by its empty top);
    #   · not its way in or out: outside the frame, past the safe zone or fast only while it arrives or leaves;
    #   · one move of a group is one finding, not one for every layer on it
    def shown(L, t):
        o, q = 1.0, L
        while q is not None and o > 0:
            o *= q['opacity'].at(t)
            q = q.get('parent_layer')
        return o

    def ink(L, t, b):
        """a text's box on screen narrowed to its letters (upright text; a turned one keeps its box)"""
        if b is None or L['type'] not in ('text', 'captions') or L.get('rotation') is not None and (L['rotation'].animated or L['rotation'].value):
            return b
        try:
            if L['type'] == 'text':
                txt = text_of(L, t)
                y = text_ink_y(L['font'], text_size_of(L, txt), txt, *layout_args(L)) if txt.strip() else None
            else:
                ph = phrase_at(L, t)
                y = text_ink_y(L['font'], L['size'], ph['text'], 'center', L['line_height']) if ph else None
        except Exception:                                      # a font that cannot be read is said elsewhere
            return b
        if y is None:
            return b
        return b[0], b[1] + (b[3] - b[1]) * y[0], b[2], b[1] + (b[3] - b[1]) * y[1]

    TRANSIT = 6.0        # px per frame: a text moving faster is on its way, not standing to be read
    SETTLE = 0.4         # s: shorter than this is a pop's overshoot or the way in / out
    ml, mt, mr, mb, right_panel = _safe_margins(film, safe_spec)
    avoid_boxes = list(getattr(film, 'avoid', ()) or ())
    settled_mid = {}
    boxes, jerk_runs = {}, []
    for L in film.layers:
        if L['type'] in ('camera', 'group', 'adjustment'):     # draws nothing of its own bounds
            continue
        i0, i1 = max(0, int(math.floor(L['in'] * fps))), min(N, int(math.ceil(L['out'] * fps)) + 1)
        bs = [None] * N                                        # only the frames the layer is on: long films stay fast
        op = [0.0] * N
        for i in range(i0, i1):
            bs[i] = bbox(film, L, i / fps)
            if bs[i] is not None:
                op[i] = shown(L, i / fps)
                bs[i] = ink(L, i / fps, bs[i])
        boxes[L['id']] = bs
        inside = lambda b: not (b[2] <= 0 or b[3] <= 0 or b[0] >= film.W or b[1] >= film.H)
        on = [bs[i] is not None and op[i] >= 0.2 and inside(bs[i]) for i in range(N)]      # seen on screen at this frame
        drawn = [i for i in range(i0, i1) if bs[i] is not None and op[i] > 0]
        # outside the frame while it arrives, after it has left, or between two visits — nothing on screen is wrong;
        # never once inside it — the layer is not in the film at all (a wrong position, most likely)
        if drawn and not any(inside(bs[i]) for i in drawn) and L['id'] not in styled:
            at(drawn[0], drawn[-1], L['id'], 'слой ни разу не попадает в кадр: всё время, что он показан, он целиком за краем', kind='за кадром')
        moved = [0.0] * N                                      # how far its box went since the frame before
        for i in range(i0 + 1, i1):
            if bs[i] is not None and bs[i - 1] is not None:
                moved[i] = max(abs(u - v) for u, v in zip(bs[i], bs[i - 1]))
        if L['type'] in ('text', 'captions') and L['id'] not in styled:
            unsafe, rp_hits, av_hits, calm_frames = {}, [], [], []
            margins = {'слева': ml, 'сверху': mt, 'справа': mr, 'снизу': mb}
            for i in range(i0, i1):
                if not on[i] or moved[i] > TRANSIT or (i + 1 < N and moved[i + 1] > TRANSIT):
                    continue
                calm_frames.append(i)
                x0, y0, x1, y1 = bs[i]
                for side, d in (('слева', ml - x0), ('сверху', mt - y0), ('справа', x1 - (film.W - mr)), ('снизу', y1 - (film.H - mb))):
                    if d > 0.5:
                        unsafe.setdefault(side, []).append((i, d))
                if right_panel is not None and x1 > right_panel[0] + 0.5 and y1 > right_panel[1] + 0.5 and y1 <= film.H - mb + 0.5:
                    rp_hits.append((i, x1 - right_panel[0]))
                for ax0, ay0, ax1, ay1 in avoid_boxes:
                    if x0 < ax1 and ax0 < x1 and y0 < ay1 and ay0 < y1:
                        av_hits.append(i)
                        break
            if len(calm_frames) >= max(1, int(SETTLE * fps)):
                settled_mid[L['id']] = calm_frames[len(calm_frames) // 2]
            found = {}                                         # (first, last, cut by the edge?) → [(side, by how much)]
            for side, hits in unsafe.items():
                depth, margin = dict(hits), margins[side]
                for a, b in ranges([i for i, _ in hits]):
                    if (b - a + 1) / fps < SETTLE:
                        continue
                    worst = max(depth[i] for i in range(a, b + 1))
                    cut = worst - margin > 1.0
                    found.setdefault((a, b, cut), []).append((side, worst - margin if cut else worst))
            for (a, b, cut), sides in found.items():
                where_ = ' и '.join(sd for sd, _ in sides)
                by = max(v for _, v in sides)
                if cut:
                    at(a, b, L['id'], f'текст обрезан краем кадра {where_}: до {by:.0f} px букв за краем — уменьшите size, задайте max_width или подвиньте', kind='обрезан текст')
                else:
                    at(a, b, L['id'], f'текст выходит из безопасной зоны {where_} на {by:.0f} px', kind='безопасная зона')
            if rp_hits:
                rpd = dict(rp_hits)
                for a, b in ranges([i for i, _ in rp_hits]):
                    if (b - a + 1) / fps >= SETTLE:
                        at(a, b, L['id'], f'текст заходит под правую колонку кнопок интерфейса на {max(rpd[i] for i in range(a, b + 1)):.0f} px — сдвиньте левее {right_panel[0]:.0f} px', kind='безопасная зона')
            for a, b in ranges(av_hits):
                if (b - a + 1) / fps >= 0.2:
                    at(a, b, L['id'], 'текст перекрывает защищённую зону film.avoid (вшитые субтитры / лицо)', kind='защищённая зона')
        if L['type'] == 'image' and L['fit'] == 'cover':
            gaps = {}
            for i, b in enumerate(bs):
                if b is not None:
                    for side, d in (('слева', b[0]), ('сверху', b[1]), ('справа', film.W - b[2]), ('снизу', film.H - b[3])):
                        if d > 0.01:
                            gaps.setdefault(side, []).append((i, d))
            for side, hits in gaps.items():
                depth = dict(hits)
                for a, b in ranges([i for i, _ in hits]):
                    at(a, b, L['id'], f'фон не закрывает кадр {side}: дыра до {max(depth[i] for i in range(a, b + 1)):.0f} px', kind='дыра в фоне')

        # motion: velocity of the layer centre and of its size on screen
        if L['type'] == 'captions':                          # captions don't move; a new phrase is not a jerk
            continue
        tr, wd = [None] * N, [None] * N
        for i in range(max(0, i0 - 1), min(N, i1 + 1)):
            tr[i] = place(film, L, i / fps)
            # a counter (a text that is a formula) changes width whenever a digit does: that is its text, not a move
            wd[i] = top_edge(film, L, i / fps, tr[i]) if tr[i] is not None and L['type'] != 'group' and L.get('text_expr') is None else np.zeros(2)
        dvs_all, fast = {}, []
        for i in range(max(1, i0), min(N - 1, i1)):
            if tr[i - 1] is None or tr[i] is None or tr[i + 1] is None:
                continue
            v0 = np.array([tr[i][0] - tr[i - 1][0], tr[i][1] - tr[i - 1][1], *(wd[i] - wd[i - 1])])
            v1 = np.array([tr[i + 1][0] - tr[i][0], tr[i + 1][1] - tr[i][1], *(wd[i + 1] - wd[i])])
            dvs_all[i] = np.linalg.norm(v1 - v0)
            if L['type'] in ('text', 'captions') and on[i] and np.linalg.norm(v1[:2]) > READ_SPEED:
                fast.append(i)
        # a jerk is a velocity change concentrated in one frame (a kink between keys, a start/stop without ease);
        # a smooth ease changes velocity over several frames, so its neighbours two frames away change almost as much
        # (a reframed clip is slid frame of footage by frame of footage: 24 fps footage in a 25 fps film repeats a frame a second, and the layer with it)
        ev_exempt = event_jerk_frames(film, L)
        jerks = [] if L['id'] in styled or L['id'] in getattr(film, 'sound_driven', ()) or L.get('reframe') else [(i, d) for i, d in dvs_all.items()                # both neighbours must exist: a layer just appearing has no «before»
                 if i not in ev_exempt and i - 2 in dvs_all and i + 2 in dvs_all and d > JERK and d > 2.5 * max(dvs_all[i - 2], dvs_all[i + 2])
                 and on[i - 1] and on[i] and on[i + 1]]        # a start or a stop outside the frame, or while it is not shown (a loop's restart), is not seen
        dvs = dict(jerks)
        for a, b in ranges([i for i, _ in jerks]):
            jerk_runs.append((a, b, L, max(dvs[i] for i in range(a, b + 1))))
        for a, b in ranges(fast if L['id'] not in styled else ()):
            # fast on its way in or out (it was not on screen just before, or is not just after) — that is the move, nobody reads it then
            arriving = any(not on[i] for i in range(max(0, a - 3), a)) or a - 3 < i0
            leaving = any(not on[i] for i in range(b + 1, min(N, b + 4))) or b + 3 >= i1
            if (arriving or leaving) and (b - a + 1) / fps <= 0.8:
                continue
            at(a, b, L['id'], f'текст движется быстрее {READ_SPEED:.0f} px/кадр — его не успеют прочитать', kind='быстрый текст')

    # one move is one finding: layers hanging on one group that jerk at the same frames are that group's jerk; a layer
    # that jerks again and again (a shake, a step of a walk — or a formula with a kink in it) is one line with a count
    def root(L):
        q = L
        while q.get('parent_layer') is not None:
            q = q['parent_layer']
        return q['id']
    together = {}
    for a, b, L, d in jerk_runs:
        together.setdefault((a, b, root(L)), []).append((L, d))
    per = {}
    for (a, b, rt), who in together.items():
        name = who[0][0]['id'] if len(who) == 1 else f'{who[0][0]["id"]} и ещё {len(who) - 1} на группе {rt}'
        per.setdefault(name, []).append((a, b, max(d for _, d in who)))
    for name, runs in per.items():
        if len(runs) <= 2:
            for a, b, d in runs:
                at(a, b, name, f'рывок: скорость меняется скачком на {d:.1f} px/кадр — нужен ease или ключ без излома', kind='рывок')
        else:
            a, b, d = max(runs, key=lambda r_: r_[2])
            at(runs[0][0], runs[-1][1], name, f'рывки: {len(runs)} раз скорость меняется скачком, сильнее всего на {d:.1f} px/кадр в {a / fps:.2f} с — '
                                              f'если это не задуманная тряска или шаг, нужен ease или формула без излома', kind='рывок')

    texts = sorted((L for L in film.layers if L['type'] in ('text', 'captions')), key=lambda L: L['in'])
    for ai, La in enumerate(texts):
        for Lb in texts[ai + 1:]:
            if Lb['in'] >= La['out']:                          # sorted by start: nothing later overlaps La in time
                break
            a, b = La['id'], Lb['id']
            (sa, ra), (sb, rb) = owner(a), owner(b)
            if (sa and sa == sb and ra not in OVERLAYS and rb not in OVERLAYS) or (a in styled and b in styled):
                continue                                       # letters and lines of one element: the style placed them so
            # the same words in the same place twice — an outline under a fill, a dim copy under a bright one — are one text
            twin = La['type'] == 'text' and Lb['type'] == 'text' and La.get('text') == Lb.get('text') and La.get('font') == Lb.get('font') and La.get('size') == Lb.get('size')
            hit = []
            lo, hi = max(La['in'], Lb['in']), min(La['out'], Lb['out'])
            if hi <= lo:
                continue
            for i in range(max(0, int(lo * fps)), min(N, int(math.ceil(hi * fps)) + 1)):
                p, q = boxes[a][i], boxes[b][i]
                if min(shown(La, i / fps), shown(Lb, i / fps)) < 0.2:
                    continue
                tails = getattr(film, 'tr_tails', {})                # one of them is dissolving out under a transition
                if any(x in tails and tails[x][0] <= i / fps < tails[x][1] for x in (a, b)):
                    continue
                if La.get('mask'):
                    m = La['mask'].at(i / fps)
                    p = p and (max(p[0], m[0]), max(p[1], m[1]), min(p[2], m[2]), min(p[3], m[3]))
                if Lb.get('mask'):
                    m = Lb['mask'].at(i / fps)
                    q = q and (max(q[0], m[0]), max(q[1], m[1]), min(q[2], m[2]), min(q[3], m[3]))
                if twin and p and q and max(abs(u - v) for u, v in zip(p, q)) < 1.5:
                    continue
                if p and q and p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]:
                    hit.append(i)
            for x, y in ranges(hit):
                if (y - x + 1) / fps < 0.2:                    # letters crossing for a frame or two as one text leaves and the next arrives
                    continue
                at(x, y, f'{a} × {b}', 'текстовые слои перекрываются', kind='наложение надписей')
    from . import popcheck                                     # an element that shows up in one frame before it moves, one that jumps (kadr/popcheck.py)
    popcheck.run(film, at, shown, bbox, styled)
    # ---- nested comp local-time trap: comp starts at in > 0 (time: 0), but inner layers/keys were written in film seconds
    from .doc import Prop
    for L in film.layers:
        if L['type'] == 'comp' and L['in'] > 0.5 and not L['time'].animated and abs(L['time'].value) < 1e-6:
            c_span = (L['out'] - L['in']) * max(abs(L.get('speed', 1.0)), 1e-6)
            cf = L['film']
            for C in cf.layers:
                if C['type'] == 'camera':
                    continue
                if C['in'] >= max(L['in'] - 1e-3, c_span + 1e-3):
                    issues.append(Issue('warn', f'внутри comp «{L["id"]}» (in: {L["in"]:.2f} с) время начинается с 0, а у слоя «{C["id"]}» in = {C["in"]:.2f} с — '
                                                f'он не успеет появиться за {c_span:.2f} с показа вставки (сдвиньте времена к 0 или задайте вставке time: "=t")', L['id']))
                    continue
                kts = list(cf.key_times(C))
                for pk in ('opacity', 'blur', 'rotation', 'rotation_x', 'rotation_y'):
                    if isinstance(C.get(pk), Prop):
                        kts += C[pk].times()
                if kts and min(kts) >= max(L['in'] - 1e-3, c_span + 0.05):
                    issues.append(Issue('warn', f'внутри comp «{L["id"]}» (in: {L["in"]:.2f} с) время начинается с 0, а все ключи слоя «{C["id"]}» стоят с {min(kts):.2f} с — '
                                                f'анимация не сработает во время показа вставки (сдвиньте ключи к 0 или задайте time: "=t")', L['id']))

    # ---- parasitic flash-frame gap (1..6 frames) between consecutive full-frame inserts over a base layer
    full_inserts = []
    has_base = any(L['in'] <= 0.05 and L['out'] >= film.duration - 0.05 and L.get('visible', True) and L['type'] in ('video', 'image', 'solid', 'gradient')
                   for L in film.layers)
    if has_base:
        for L in film.layers:
            if L['type'] not in ('solid', 'comp', 'image', 'video', 'scene3d') or not L.get('visible', True) or L['z'] is not None:
                continue
            if L.get('matte') or L.get('mask') or (L['in'] <= 0.05 and L['out'] >= film.duration - 0.05):
                continue
            mid_i = min(N - 1, max(0, int(((L['in'] + min(L['out'], film.duration)) * 0.5) * fps)))
            b = boxes.get(L['id'], [None] * N)[mid_i]
            if b is not None and b[0] <= film.W * 0.04 and b[1] <= film.H * 0.04 and b[2] >= film.W * 0.96 and b[3] >= film.H * 0.96 and shown(L, mid_i / fps) >= 0.95:
                full_inserts.append(L)
        full_inserts.sort(key=lambda x: x['in'])
        for La, Lb in zip(full_inserts, full_inserts[1:]):
            gap_s = Lb['in'] - La['out']
            gap_f = int(round(gap_s * fps))
            if 1 <= gap_f <= 6:
                at(int(round(La['out'] * fps)), int(round(Lb['in'] * fps)), f'{La["id"]} × {Lb["id"]}',
                   f'щель {gap_f} кадр. ({gap_s:.2f} с) между полноэкранными сценами — нижний план мелькнёт на стыке (сомкните out/in или соедините переездом)',
                   kind='мелькание на стыке')

    # ---- real pixel contrast check of settled text against the rendered background behind it
    if do_contrast and settled_mid:
        from .render import Renderer
        for L in film.layers:
            if L['type'] != 'text' or L['id'] not in settled_mid or L['id'] in styled:
                continue
            # strong opaque drop-shadow or outline already separates letters from background
            has_strong_rescue = bool(L.get('stroke')) or any(sh['opacity'].at(settled_mid[L['id']] / fps) >= 0.65 and sh['blur'].at(settled_mid[L['id']] / fps) >= 4.0
                                                             for sh in (L.get('shadow') or []))
            if has_strong_rescue:
                continue
            fi = settled_mid[L['id']]
            bx = boxes[L['id']][fi]
            if bx is None or shown(L, fi / fps) < 0.7:
                continue
            sc_k = 0.25 if min(film.W, film.H) >= 480 else 0.5
            old_vis = L.get('visible', True)
            L['visible'] = False
            try:
                bg = Renderer(film, k=sc_k).frame(fi / fps)
            finally:
                L['visible'] = old_vis
            x0, y0 = max(0, int(bx[0] * sc_k)), max(0, int(bx[1] * sc_k))
            x1, y1 = min(bg.shape[1], int(math.ceil(bx[2] * sc_k))), min(bg.shape[0], int(math.ceil(bx[3] * sc_k)))
            if x1 <= x0 or y1 <= y0:
                continue
            bg_lum = float(np.median(_rel_luma(bg[y0:y1, x0:x1])))
            cols = [L['color']] + [sp['color'] for sp in (L.get('spans') or [])]
            worst_cr = min((max(tl, bg_lum) + 0.05) / (min(tl, bg_lum) + 0.05) for tl in (float(_rel_luma(c)) for c in cols))
            if worst_cr < 2.6:
                at(fi, fi, L['id'], f'низкий контраст текста с фоном ({worst_cr:.1f}:1, нужно ≥ 3.0:1) — притемните/размойте фон под текстом (adjustment) или смените цвет',
                   kind='низкий контраст')

    # ---- dynamic speaker face overlap protection (--avoid-faces / film.avoid_faces: true)
    if do_faces:
        face_sources = []
        for idx_l, V in enumerate(film.layers):
            if V['id'] in stencils or not V.get('visible', True) or V['type'] not in ('video', 'image'):
                continue
            low_s = os.path.basename(str(V.get('src', ''))).lower()
            if '.depth.' in low_s or '.matte.' in low_s or not os.path.exists(V.get('src', '')):
                continue
            fd = _detect_faces_cached(V['src'], is_video=(V['type'] == 'video'))
            if fd and any(r[0] >= 0 for r in fd.get('faces', ())):
                face_sources.append((idx_l, V, fd))
        for idx_v, V, fd in face_sources:
            vi0, vi1 = max(0, int(math.floor(V['in'] * fps))), min(N, int(math.ceil(V['out'] * fps)) + 1)
            fboxes = {}
            for i in range(vi0, vi1):
                if shown(V, i / fps) < 0.4:
                    continue
                fb = _screen_face_box(film, V, boxes.get(V['id'], [None] * N)[i], i / fps, fd)
                if fb is None:
                    continue
                # If a full-frame cutaway layer above V covers >= 90% of the screen opaquely, V's face is hidden anyway
                covered = False
                for U in film.layers[idx_v + 1:]:
                    if U['id'] in stencils or not U.get('visible', True) or U['type'] in ('camera', 'group', 'adjustment', 'captions', 'dust', 'noise'):
                        continue
                    if U.get('matte') or U.get('mattes') or U.get('mask') or str(U.get('blend', 'normal')) != 'normal':
                        continue
                    ub = boxes.get(U['id'], [None] * N)[i]
                    if ub is not None and ub[0] <= film.W * 0.05 and ub[1] <= film.H * 0.05 and ub[2] >= film.W * 0.95 and ub[3] >= film.H * 0.95 and shown(U, i / fps) >= 0.92:
                        covered = True
                        break
                if not covered:
                    fboxes[i] = fb
            if not fboxes:
                continue
            for O in film.layers[idx_v + 1:]:
                if O['id'] in stencils or O['id'] in styled or not O.get('visible', True):
                    continue
                if O['type'] in ('camera', 'group', 'adjustment', 'captions', 'dust', 'noise') or str(O.get('blend', '')).startswith(('stencil', 'silhouette')):
                    continue
                if O.get('mask_of') == V['id']:
                    continue
                hits_f = []
                obs = boxes.get(O['id'], [None] * N)
                for i, fb in fboxes.items():
                    ob = obs[i]
                    if ob is None or shown(O, i / fps) < 0.3:
                        continue
                    # Skip full-screen overlays / transitions (>= 80% of frame area)
                    if (ob[2] - ob[0]) * (ob[3] - ob[1]) >= 0.80 * film.W * film.H:
                        continue
                    if ob[0] < fb[2] and fb[0] < ob[2] and ob[1] < fb[3] and fb[1] < ob[3]:
                        hits_f.append(i)
                for a_, b_ in ranges(hits_f):
                    if (b_ - a_ + 1) / fps >= 0.25:
                        at(a_, b_, O['id'], f'перекрывает лицо в слое «{V["id"]}» — сдвиньте элемент выше/ниже головы или уведите сцену на полный экран',
                           kind='перекрыто лицо')

    # ---- pacing, micro-text (< 24 px @ 1080p) and simultaneous text clutter sensors (--pacing / --safe reels)
    if do_pacing and N > 0:
        min_px = max(12.0, max(film.W, film.H) * 0.0125)       # 24 px on 1080×1920, 15 px on 720×1280
        active_texts_per_frame = [0] * N
        seen_signatures = [set() for _ in range(N)]
        for L in film.layers:
            if L['type'] != 'text' or L['id'] in styled or L['id'] in stencils or not L.get('visible', True):
                continue
            fi = settled_mid.get(L['id'])
            if fi is not None:
                p_mid = place(film, L, fi / fps)
                txt_mid = text_of(L, fi / fps)
                if p_mid is not None and txt_mid.strip() and shown(L, fi / fps) >= 0.25:
                    eff_sz = text_size_of(L, txt_mid) * p_mid[2]
                    if eff_sz < min_px - 0.2:
                        at(fi, fi, L['id'], f'мелкий текст ({eff_sz:.0f} px на экране, порог читаемости с телефона {min_px:.0f} px) — укрупните или уберите лишнюю подпись',
                           kind='мелкий текст')
            bs_l = boxes.get(L['id'])
            if not bs_l:
                continue
            i0_t, i1_t = max(0, int(math.floor(L['in'] * fps))), min(N, int(math.ceil(L['out'] * fps)))
            for i in range(i0_t, i1_t):
                b = bs_l[i]
                if b is not None and shown(L, i / fps) >= 0.35:
                    sig = (L.get('text', ''), round(b[0] / 4), round(b[1] / 4))
                    if sig not in seen_signatures[i]:
                        seen_signatures[i].add(sig)
                        active_texts_per_frame[i] += 1

        clutter_frames = [i for i, cnt in enumerate(active_texts_per_frame) if cnt >= 5]
        for a_, b_ in ranges(clutter_frames):
            if (b_ - a_ + 1) / fps >= 0.6:
                mx_c = max(active_texts_per_frame[a_:b_ + 1])
                at(a_, b_, 'film', f'перегруз кадра: одновременно {mx_c} разных текстовых слоёв — зритель не успеет считать, разнесите по времени',
                   kind='перегруз текста')

        if film.duration >= 8.0:
            from .render import segment_cut_times
            visual_active = [False] * N
            for L in film.layers:
                if L['id'] in stencils or not L.get('visible', True) or L['type'] in ('captions', 'dust', 'noise'):
                    continue
                if L['type'] == 'camera':
                    prev_c = None
                    for i in range(N):
                        c_now = (L['position'].at(i / fps), L['zoom'].at(i / fps))
                        if prev_c is not None:
                            dp = math.hypot(c_now[0][0] - prev_c[0][0], c_now[0][1] - prev_c[0][1], c_now[0][2] - prev_c[0][2])
                            dz = abs(c_now[1] - prev_c[1]) / max(prev_c[1], 1.0)
                            if dp > 1.2 or dz > 0.0006:
                                visual_active[i] = True
                        prev_c = c_now
                    continue
                if 0.05 < L['in'] < film.duration - 0.05:
                    fi_in = min(N - 1, max(0, int(round(L['in'] * fps))))
                    visual_active[fi_in] = True
                if 0.05 < L['out'] < film.duration - 0.05:
                    fi_out = min(N - 1, max(0, int(round(L['out'] * fps))))
                    visual_active[fi_out] = True
                if L['type'] == 'video' and L.get('segments'):
                    for tc in segment_cut_times(L):
                        fi_c = min(N - 1, max(0, int(round(tc * fps))))
                        visual_active[fi_c] = True
                if L['type'] in ('group', 'adjustment'):
                    continue
                bs_l = boxes.get(L['id'])
                if not bs_l:
                    continue
                i0_l, i1_l = max(1, int(math.floor(L['in'] * fps))), min(N, int(math.ceil(L['out'] * fps)))
                for i in range(i0_l, i1_l):
                    b0, b1 = bs_l[i - 1], bs_l[i]
                    if b0 is None or b1 is None or shown(L, i / fps) < 0.25:
                        continue
                    mv = max(abs(u - v) for u, v in zip(b0, b1))
                    w0, w1 = max(1.0, b0[2] - b0[0]), max(1.0, b1[2] - b1[0])
                    ds = abs(w1 - w0) / w0
                    if mv > 1.5 or ds > 0.00065:
                        visual_active[i] = True

            dead_frames = [i for i, act in enumerate(visual_active) if not act]
            for a_, b_ in ranges(dead_frames):
                span_s = (b_ - a_ + 1) / fps
                if span_s >= 6.5:
                    at(a_, b_, 'film', f'{span_s:.1f} с без смены плана, крупности или визуального акцента — добавьте динамику камеры/масштаба, склейку или сцену',
                       kind='статика')

    for L in film.layers:                                      # a picture bent by pins: folds, thinning, jumps (kadr/puppet.py)
        if L['type'] == 'puppet':
            from . import puppet
            for x, y, msg in puppet.audit(film, L):
                at(x, y, L['id'], msg)
    # a 3D scene written in the document or in Kadr's words: bodies of different things through each other, a body never
    # seen, a body in the air, sheets that will flicker (kadr/scenecheck.py) — as it stands when the film begins
    for L in film.layers:
        if L.get('type') == 'scene3d' and L.get('made') is not None:
            from . import scenecheck, scene3d
            sc = scene3d.layer_scene(L)
            world, seen_ = scenecheck.pose(sc, L, 0.0, fps)
            issues += [Issue('warn', 'сцена: ' + words, L['id']) for _, _, words in scenecheck.audit(sc, world, seen_)]
    return issues
