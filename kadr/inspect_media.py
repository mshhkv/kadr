"""kadr inspect — sensor & measurement passport of raw footage or photographs for an AI agent before authoring YAML:
  - exact dimensions, fps, duration, colour transfer/space (SDR bt709 vs iPhone HDR HLG/PQ warning), audio LUFS & peak
  - real scene colour palette (5 dominant colours + richest accent in #rrggbb with WCAG contrast to white & black)
  - person & face geometry in source px (face_box, head_top_y, eyes_y, chin_y, shoulders_y, free background margins)
  - exact quiet pause windows (5 ms RMS energy + optional Whisper words.json with consonant safety margins)
"""
import json, math, os, subprocess
import numpy as np
from PIL import Image


IMAGES = ('.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.heic', '.bmp')


def _wcag_cr(rgb255, ref_luma):
    c = np.clip(np.asarray(rgb255, np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = float(lin[0] * 0.2126 + lin[1] * 0.7152 + lin[2] * 0.0722)
    return round((max(lum, ref_luma) + 0.05) / (min(lum, ref_luma) + 0.05), 2)


def _hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(int(round(rgb[0])), int(round(rgb[1])), int(round(rgb[2])))


def extract_palette(frames_rgb, k=5):
    """Deterministic numpy k-means over sampled frames → list of {hex, rgb, share, contrast_white, contrast_black}
    plus best saturated accent colour from the real scene."""
    pts = np.concatenate([f.reshape(-1, 3) for f in frames_rgb], axis=0).astype(np.float32)
    if len(pts) > 24000:
        step = max(1, len(pts) // 24000)
        pts = pts[::step]
    if not len(pts):
        return [], None
    # Deterministic quantile initialization along luminance so every run returns identical palette
    lum = pts[:, 0] * 0.2126 + pts[:, 1] * 0.7152 + pts[:, 2] * 0.0722
    order = np.argsort(lum)
    k = min(k, len(pts))
    centers = np.array([pts[order[int((i + 0.5) * len(pts) / k)]] for i in range(k)], np.float32)
    labels = np.zeros(len(pts), np.int32)
    for _ in range(12):
        dists = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1)
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = pts[m].mean(axis=0)
    counts = np.bincount(labels, minlength=k)
    tot = max(1, int(counts.sum()))
    rows = []
    for j in np.argsort(-counts):
        if counts[j] == 0:
            continue
        c = np.clip(np.round(centers[j]), 0, 255)
        rows.append({
            'hex': _hex(c),
            'rgb': [int(c[0]), int(c[1]), int(c[2])],
            'share': round(float(counts[j]) / tot, 3),
            'contrast_white': _wcag_cr(c, 1.0),
            'contrast_black': _wcag_cr(c, 0.0),
        })
    # Richest natural accent colour in the scene (highest chroma with reasonable mid-luminance)
    mx, mn = pts.max(axis=1), pts.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    mid_mask = (lum >= 35.0) & (lum <= 230.0) & (sat >= 0.22)
    accent = None
    if int(mid_mask.sum()) >= max(20, len(pts) // 200):
        cand = pts[mid_mask]
        csat = sat[mid_mask]
        top_q = cand[csat >= np.percentile(csat, 85)]
        ac = np.clip(np.round(np.median(top_q, axis=0)), 0, 255)
        accent = {
            'hex': _hex(ac),
            'rgb': [int(ac[0]), int(ac[1]), int(ac[2])],
            'contrast_white': _wcag_cr(ac, 1.0),
            'contrast_black': _wcag_cr(ac, 0.0),
        }
    elif rows:
        accent = dict(rows[0])
        accent.pop('share', None)
    return rows, accent


def _probe_color_meta(src):
    r = subprocess.run([
        'ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-select_streams', 'v:0',
        '-show_entries', 'stream=color_space,color_transfer,color_primaries,pix_fmt',
        '-of', 'json', src
    ], capture_output=True, text=True)
    try:
        st = (json.loads(r.stdout).get('streams') or [{}])[0]
    except Exception:
        st = {}
    tr = (st.get('color_transfer') or '').lower()
    hdr = tr in ('arib-std-b67', 'smpte2084', 'smpte428')
    return {
        'pix_fmt': st.get('pix_fmt') or 'unknown',
        'color_space': st.get('color_space') or 'bt709',
        'color_transfer': st.get('color_transfer') or 'bt709',
        'hdr': hdr,
    }


def _sample_frames(src, is_video, dur=0.0, count=5):
    if not is_video:
        im = Image.open(src).convert('RGB')
        w, h = im.size
        sc = min(1.0, 320.0 / max(w, h, 1))
        small = im.resize((max(2, int(round(w * sc))), max(2, int(round(h * sc)))), Image.BILINEAR)
        return (w, h), [np.asarray(small, np.uint8)]
    from .media import probe, VideoReader
    p = probe(src)
    w, h = p['w'], p['h']
    sc = min(1.0, 320.0 / max(w, h, 1))
    sw, sh = max(16, int(round(w * sc / 2)) * 2), max(16, int(round(h * sc / 2)) * 2)
    times = np.linspace(min(0.15, dur * 0.1), max(0.15, dur * 0.9), max(1, count)) if dur > 0.3 else [0.0]
    vr = VideoReader(src)
    frames = []
    try:
        for t in times:
            fr = vr.at(float(min(max(0.0, t), max(0.0, dur - 0.04))))
            frames.append(np.asarray(Image.fromarray(fr).resize((sw, sh), Image.BILINEAR), np.uint8))
    finally:
        vr.close()
    return (w, h), frames


def _detect_subject_geometry(frames_rgb, orig_size):
    """Run matte.tool() `pose` + `faces` on sampled frames (cross-platform: macOS Vision matte.swift & Windows/Linux matte_tool.py)"""
    from .matte import tool
    try:
        exe = tool()
    except Exception:
        return None
    if not frames_rgb:
        return None
    sh, sw = frames_rgb[0].shape[:2]
    W, H = orig_size
    kx, ky = W / sw, H / sh
    bgra_chunks = []
    for rgb in frames_rgb:
        bgr = rgb[..., ::-1]
        a = np.full((sh, sw, 1), 255, np.uint8)
        bgra_chunks.append(np.concatenate([bgr, a], axis=-1).tobytes())
    payload = b''.join(bgra_chunks)

    # 1. Faces
    rf = subprocess.run(exe + [str(sw), str(sh), 'faces'], input=payload, capture_output=True)
    fboxes = []
    if rf.returncode == 0:
        for ln in rf.stdout.decode('utf-8', 'replace').splitlines():
            vs = [float(v) for v in ln.split()]
            if len(vs) == 4 and vs[0] >= 0 and vs[2] > 0:
                fboxes.append([vs[0] * kx, vs[1] * ky, (vs[0] + vs[2]) * kx, (vs[1] + vs[3]) * ky])

    # 2. Pose landmarks (shoulders, eyes, crown, chin)
    rp = subprocess.run(exe + [str(sw), str(sh), 'pose'], input=payload, capture_output=True)
    joints = {}
    if rp.returncode == 0:
        for ln in rp.stdout.decode('utf-8', 'replace').splitlines():
            tks = ln.split()
            if len(tks) == 4 and tks[0] != 'end':
                name, jx, jy, jc = tks[0], float(tks[1]) * kx, float(tks[2]) * ky, float(tks[3])
                if jc >= 0.25:
                    joints.setdefault(name, []).append((jx, jy))

    if not fboxes and not joints:
        return None
    out = {}
    if fboxes:
        med = np.median(np.array(fboxes, float), axis=0)
        fx0, fy0, fx1, fy1 = [round(float(v), 1) for v in med]
        fh = fy1 - fy0
        out['face_box'] = [fx0, fy0, fx1, fy1]
        out['head_top_y'] = round(max(0.0, fy0 - fh * 0.22), 1)
        out['eyes_y'] = round(fy0 + fh * 0.38, 1)
        out['chin_y'] = round(fy1, 1)
        out['free_top_px'] = round(out['head_top_y'], 1)
        out['free_left_px'] = round(fx0, 1)
        out['free_right_px'] = round(max(0.0, W - fx1), 1)
    if 'eye_a' in joints or 'eye_b' in joints:
        eys = [p[1] for k in ('eye_a', 'eye_b') for p in joints.get(k, ())]
        if eys:
            out['eyes_y'] = round(float(np.median(eys)), 1)
    if 'crown' in joints:
        out['head_top_y'] = round(max(0.0, float(np.median([p[1] for p in joints['crown']]))), 1)
        out['free_top_px'] = out['head_top_y']
    if 'chin' in joints:
        out['chin_y'] = round(float(np.median([p[1] for p in joints['chin']])), 1)
    sh_pts = [p for k in ('shoulder_a', 'shoulder_b') for p in joints.get(k, ())]
    if sh_pts:
        out['shoulders_y'] = round(float(np.median([p[1] for p in sh_pts])), 1)
    return out


def find_speech_pauses(src, words_path=None, min_pause=0.18):
    """5 ms RMS energy + optional Whisper words.json → exact safe silence windows [{start, end, dur, after, before}]"""
    from . import sound
    st = os.stat(src)
    tr = sound.Track(os.path.abspath(src), st)
    if tr.n < 4:
        return []
    # Mean square per 5 ms hop from cumulative sum
    msq = np.diff(tr.cum)
    # Smooth over 25 ms (5 hops) so single zero-crossings don't look like silence
    ker = np.ones(5, np.float64) / 5.0
    sm = np.convolve(msq, ker, mode='same')
    db = 10.0 * np.log10(np.maximum(sm, 1e-12))
    act = db[db > -55.0]
    voice_ref = float(np.percentile(act, 70)) if len(act) >= 10 else float(db.max())
    thr = max(-52.0, min(-30.0, voice_ref - 18.0))
    quiet = db < thr

    raw_wins = []
    i = 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        t0, t1 = i / sound.RATE, j / sound.RATE
        if t1 - t0 >= min_pause:
            raw_wins.append((t0, t1))
        i = j

    words = []
    if words_path and os.path.exists(words_path):
        d = json.load(open(words_path, encoding='utf-8'))
        d = d.get('words', d) if isinstance(d, dict) else d
        for w in d:
            txt = (w.get('w') if 'w' in w else w.get('word', '')).strip()
            s_ = float(w['t'] if 'w' in w else w['start'])
            e_ = float(w['e'] if 'w' in w else w['end'])
            if txt:
                words.append((s_, e_, txt))

    if not words:
        return [{'start': round(a + 0.02, 3), 'end': round(b - 0.02, 3), 'dur': round(b - a - 0.04, 3)}
                for a, b in raw_wins if (b - a) >= min_pause + 0.04]

    # Intersect RMS silence with inter-word gaps, protecting trailing consonants (+35 ms) & leading attacks (-25 ms)
    pauses = []
    for idx in range(len(words) + 1):
        g0 = 0.0 if idx == 0 else words[idx - 1][1] + 0.035
        g1 = (tr.n / sound.RATE) if idx == len(words) else words[idx][0] - 0.025
        if g1 - g0 < min_pause:
            continue
        after_w = '' if idx == 0 else words[idx - 1][2]
        before_w = '' if idx == len(words) else words[idx][2]
        for q0, q1 in raw_wins:
            a, b = max(g0, q0), min(g1, q1)
            if b - a >= min_pause:
                pauses.append({
                    'start': round(a, 3),
                    'end': round(b, 3),
                    'dur': round(b - a, 3),
                    'after': after_w,
                    'before': before_w,
                })
    return pauses


def inspect_file(src, words_path=None, min_pause=0.18):
    src = os.path.abspath(os.path.expanduser(src))
    if not os.path.exists(src):
        raise FileNotFoundError(f'нет файла {src}')
    ext = os.path.splitext(src)[1].lower()
    is_video = ext not in IMAGES
    info = {'file': os.path.basename(src), 'path': src, 'kind': 'video' if is_video else 'image'}

    if is_video:
        from .media import probe
        p = probe(src)
        cmeta = _probe_color_meta(src)
        info.update(width=p['w'], height=p['h'], fps=round(p['fps'], 3), duration=round(p['duration'], 3),
                    has_audio=bool(p['audio']), **cmeta)
        (w, h), frames = _sample_frames(src, True, p['duration'], count=5)
        if p['audio']:
            from . import audio
            pcm = audio.decode(src)
            lu = audio.clip_lufs(src, 0.0, None, pcm)
            pk = 20.0 * math.log10(max(float(np.abs(pcm).max()), 1e-9)) if len(pcm) else -99.0
            info['audio'] = {'lufs': round(lu, 2) if lu is not None else None, 'peak_db': round(pk, 2)}
            info['pauses'] = find_speech_pauses(src, words_path, min_pause=min_pause)
        else:
            info['audio'], info['pauses'] = None, []
    else:
        (w, h), frames = _sample_frames(src, False)
        info.update(width=w, height=h)

    pal, accent = extract_palette(frames)
    info['palette'] = pal
    info['accent'] = accent
    info['person'] = _detect_subject_geometry(frames, (info['width'], info['height']))
    return info


def format_report(d):
    lines = [f"== {d['file']} ({d['width']}×{d['height']}" + (f", {d['fps']:g} fps, {d['duration']:.2f} с" if d['kind'] == 'video' else '') + ")"]
    if d.get('hdr'):
        lines.append(f"  цвет: HDR ({d.get('color_transfer')} / {d.get('color_space')}) — в кадр пойдёт как есть; перевести в SDR: tonemap: true у слоя (нужен ffmpeg с zscale) или заранее")
    elif d['kind'] == 'video':
        lines.append(f"  цвет: {d.get('color_space', 'bt709')} / {d.get('color_transfer', 'bt709')} ({d.get('pix_fmt', '')})")
    if d.get('audio'):
        au = d['audio']
        lines.append(f"  звук: громкость {au['lufs']} LUFS, пик {au['peak_db']} dBFS")
    if d.get('palette'):
        sw = ', '.join(f"{c['hex']} ({int(round(c['share'] * 100))}%, к белому {c['contrast_white']}:1)" for c in d['palette'])
        lines.append(f"  палитра кадра: {sw}")
    if d.get('accent'):
        ac = d['accent']
        lines.append(f"  живой акцент из кадра: {ac['hex']} (контраст к белому {ac['contrast_white']}:1, к чёрному {ac['contrast_black']}:1)")
    if d.get('person'):
        pr = d['person']
        parts = []
        if 'face_box' in pr:
            fb = pr['face_box']
            parts.append(f"лицо [{fb[0]:.0f}, {fb[1]:.0f}, {fb[2]:.0f}, {fb[3]:.0f}]")
        if 'head_top_y' in pr:
            parts.append(f"макушка y={pr['head_top_y']:.0f}")
        if 'eyes_y' in pr:
            parts.append(f"глаза y={pr['eyes_y']:.0f}")
        if 'shoulders_y' in pr:
            parts.append(f"плечи y={pr['shoulders_y']:.0f}")
        if 'free_top_px' in pr:
            parts.append(f"свободно над головой {pr['free_top_px']:.0f} px")
        lines.append('  человек в кадре: ' + ', '.join(parts))
    if d.get('pauses'):
        ps = d['pauses']
        lines.append(f"  чистые паузы тишины ({len(ps)} шт.):")
        for p in ps[:18]:
            ctx = f" («{p.get('after', '')}» → «{p.get('before', '')}»)" if (p.get('after') or p.get('before')) else ''
            lines.append(f"    {p['start']:6.3f}–{p['end']:6.3f} с ({p['dur']:.2f} с){ctx}")
        if len(ps) > 18:
            lines.append(f"    …и ещё {len(ps) - 18} (полный список: --json)")
    return '\n'.join(lines)
