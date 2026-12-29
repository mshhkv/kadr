"""A layer that shows up in one frame and only then moves; a layer that vanishes and reappears elsewhere.

The check reads the document the way kadr check does: where each layer stands on screen in every frame. What is seen
of a layer is its box clipped by the frame, its mask and the alpha mattes of it and its parents, times its opacity
through every parent.

Findings:
  · «появление скачком» — on the first frame a layer is seen, it already shows a large share of what it shows
    LOOK seconds later (a person entering from below starts half a frame above the edge), or it enters from an edge
    without speeding up: the first frame already shows a wide strip (an out-ease from off screen moves most in frame one);
  · «телепортация» — a layer goes out and is back somewhere else within TELEPORT_GAP, or jumps tens of pixels in a frame.

Not a pop: the film's first frame; a swap in place (in the frame before, another layer stood there and left: a cut of
the footage, frames of a flag, a picture changed); a layer hidden at that moment under an opaque one above; a flash
(peaks at once and fades); a line drawn by trim; a text's own entrance (a word that stands up at once is by design —
but a text that jumps is still a teleport); a layer marked pop: ok in the document (a flash, logo letters by design).
"""
import math
import os

POP_SHARE = 0.35      # the first frame shows at least this share of what is seen LOOK s later → a pop
EDGE_SHARE = 0.10     # an entrance whose first frame already shows this share of the area, opaque → no ease-in
EDGE_MIN = 0.015      # share of the frame: a thinner first strip is not seen
LOOK = 0.4            # s: what the first frame is compared with
MIN_AREA = 0.012      # share of the frame: smaller is not seen popping
FLASH = 0.2           # s: a layer shorter than this is a flash
JUMP_PX = 40.0        # px per frame: a seen layer moved more while standing before and after — a jump
TELEPORT_GAP = 0.5    # s: out and back elsewhere within this — a teleport


def _inter(a, b):
    if a is None or b is None:
        return None
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _area(b):
    return 0.0 if b is None else (b[2] - b[0]) * (b[3] - b[1])


def run(film, at, shown, bbox, styled=()):
    fps, N, W, H = film.fps, film.frames, film.W, film.H
    frame = (0.0, 0.0, float(W), float(H))
    by_id = {L['id']: L for L in film.layers}
    stencils = {m['src'] for L in film.layers for m in L.get('mattes') or ()}
    order = {L['id']: k for k, L in enumerate(film.layers)}
    cache = {}

    def box(L, i):
        key = (L['id'], i)
        if key not in cache:
            try:
                cache[key] = bbox(film, L, i / fps)
            except Exception:
                cache[key] = None
        return cache[key]

    def seen_box(L, i):
        """what is seen of the layer at frame i: its box ∩ the frame ∩ mask ∩ alpha mattes (its own and its parents')"""
        b = _inter(box(L, i), frame)
        q = L
        while q is not None and b is not None:
            if q.get('mask') is not None:
                try:
                    m = q['mask'].at(i / fps)
                    b = _inter(b, (m[0], m[1], m[2], m[3]))
                except Exception:
                    pass
            for mt in q.get('mattes') or ():
                if mt.get('mode') in ('alpha', 'luma') and mt['src'] in by_id:
                    b = _inter(b, box(by_id[mt['src']], i))
            q = q.get('parent_layer')
        return b

    def presence(L, i):
        b = seen_box(L, i)
        if b is None:
            return 0.0, None
        return _area(b) * shown(L, i / fps), b

    def covered(L, i, b):
        """the layer is under an opaque picture drawn above it: it is uncovered by that one's move"""
        need = 0.9 * _area(b)
        for U in film.layers:
            if order[U['id']] <= order[L['id']] or U['type'] not in ('image', 'video', 'shape', 'solid') or U['id'] in stencils:
                continue
            if not (U['in'] <= i / fps < U['out']) or shown(U, i / fps) < 0.95:
                continue
            if _area(_inter(seen_box(U, i), b)) >= need:
                return True
        return False

    def replaced(L, i, b):
        """in the frame before, another layer stood in the same place and left now: a swap, not an entrance"""
        for U in film.layers:
            if U is L or U['type'] in ('camera', 'group', 'text', 'captions'):
                continue
            if not (U['in'] <= (i - 1) / fps < U['out']):
                continue
            p, ub = presence(U, i - 1)
            if ub is None or p <= 0:
                continue
            p_now, _ = presence(U, i) if U['in'] <= i / fps < U['out'] else (0.0, None)
            same_src = L.get('src') and U.get('src') and os.path.splitext(os.path.basename(str(U['src'])))[0].split('_')[0] == os.path.splitext(os.path.basename(str(L['src'])))[0].split('_')[0]
            if p_now > 0.5 * p and not same_src:               # that layer stays: not a swap, the new one lies on top
                continue                                       # (the same footage over itself — a cut-out of the person — is no entrance)
            common = _area(_inter(ub, b))
            if common >= 0.6 * _area(b) and common >= 0.6 * _area(ub):
                return True
        return False

    look = max(1, round(LOOK * fps))
    for L in film.layers:
        if L['type'] in ('camera', 'group', 'captions', 'audio') or L['id'] in stencils or L['id'] in styled or L.get('pop') == 'ok':
            continue
        is_text = L['type'] == 'text'                          # a word stands up at once by design; jumping about is still wrong
        if L.get('visible', True) is False:
            continue
        i0, i1 = max(0, int(math.floor(L['in'] * fps))), min(N, int(math.ceil(L['out'] * fps)))
        if i1 - i0 < 2:
            continue
        pres, bxs = [0.0] * (i1 - i0), [None] * (i1 - i0)
        for i in range(i0, i1):
            pres[i - i0], bxs[i - i0] = presence(L, i)

        # --- a pop: each time the layer goes from unseen to seen
        for k in range(len(pres)):
            if is_text or pres[k] <= 0 or (k > 0 and pres[k - 1] > 0):
                continue
            i = i0 + k
            ahead = pres[k:k + look + 1]
            if i == 0 or len(ahead) < 2:
                continue
            visible_for = 0
            for v in pres[k:]:
                if v <= 0:
                    break
                visible_for += 1
            if visible_for / fps < FLASH:
                continue
            peak = max(ahead)
            late = pres[k + round(0.35 * fps)] if k + round(0.35 * fps) < len(pres) else 0.0
            if late < 0.5 * peak and max(pres[k:k + round(0.15 * fps) + 1]) >= 0.9 * peak:
                continue                                       # a flash: up at once and fading, by design
            if L['type'] == 'shape' and L.get('trim') is not None and getattr(L['trim'], 'animated', False):
                continue                                       # a line being drawn (trim): its share is seen, not its box
            area_k = _area(bxs[k])
            area_peak = max(_area(x) for x in bxs[k:k + look + 1])
            op_k = shown(L, i / fps)
            jump_in = pres[k] >= POP_SHARE * peak
            hard_start = area_k >= EDGE_SHARE * area_peak and area_k >= EDGE_MIN * W * H and op_k >= 0.5
            if peak < MIN_AREA * W * H or not (jump_in or hard_start):
                continue
            b = bxs[k]
            if covered(L, i, b) or replaced(L, i, b):
                continue
            share = 100 * pres[k] / peak
            how = (f'в первом же кадре видно {share:.0f} % слоя ({_area(b) / (W * H) * 100:.0f} % кадра)' if jump_in else
                   f'въезд без разгона: в первом же кадре сразу полоса {area_k / (W * H) * 100:.1f} % кадра ({100 * area_k / area_peak:.0f} % слоя)')
            at(i, i, L['id'], f'появление скачком: {how} — '
                              f'он должен входить из-за края целиком (сдвиг ≥ его размера), выходить из-под маски или проявляться ≥ 0,25 с; '
                              f'у входа из-за края — ease без резкого старта (inOut, а не out)', kind='появление скачком')

        # --- a teleport: out and straight back elsewhere; or a seen layer jumping in one frame
        def centre(b):
            return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        k = 0
        while k < len(pres):
            if pres[k] > 0 and k + 1 < len(pres) and pres[k + 1] <= 0:
                gap_end = k + 1
                while gap_end < len(pres) and pres[gap_end] <= 0:
                    gap_end += 1
                if gap_end < len(pres) and (gap_end - k) / fps <= TELEPORT_GAP and bxs[k] and bxs[gap_end]:
                    (ax, ay), (bx, by) = centre(bxs[k]), centre(bxs[gap_end])
                    d = math.hypot(bx - ax, by - ay)
                    if d > JUMP_PX:
                        at(i0 + k, i0 + gap_end, L['id'], f'телепортация: слой погас и через {(gap_end - k) / fps:.2f} с появился на {d:.0f} px в стороне — '
                                                          f'пусть переезжает движением или стоит на месте', kind='телепортация')
                k = gap_end
                continue
            k += 1
        for k in range(2, len(pres) - 2):
            if not (pres[k - 2] > 0 and pres[k - 1] > 0 and pres[k] > 0 and pres[k + 1] > 0):
                continue
            if shown(L, (i0 + k) / fps) < 0.5:
                continue
            raw = [box(L, i0 + j) for j in (k - 2, k - 1, k, k + 1)]
            if any(r is None for r in raw):
                continue
            c = [centre(r) for r in raw]
            jump = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
            before = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
            after = math.hypot(c[3][0] - c[2][0], c[3][1] - c[2][1])
            if jump > JUMP_PX and jump > 4 * max(before, after, 1.0):
                at(i0 + k, i0 + k, L['id'], f'телепортация: за один кадр слой прыгнул на {jump:.0f} px, а до и после стоял — нужен переезд', kind='телепортация')
