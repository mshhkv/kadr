"""kadr render film.yaml --patch old.mp4 -o new.mp4 [--from A --to B] [--was old.yaml] [--remix]

A finished film corrected in place: only the frames that changed are drawn again, and they are put into the old file
instead of rendering the whole film (one picture in one scene: seconds, not the minutes of a whole render).

Why it is exact. `kadr render` draws a film in blocks of BLOCK frames; each block is its own H.264 piece that begins
on a key frame, and the pieces are joined without re-encoding. So a finished file is a row of independent pieces, and
any of them can be swapped for the same block drawn again: the blocks the change touches are rendered with the
settings of the first render, the old file is cut on the block boundaries without decoding (stream copy), the new
blocks go in between. Outside those blocks the file is the old one byte for byte; inside it they are what a whole
new render would have made (the same frames, the same encoder from the same key frame). The sound is the old file's,
as it is (a loudness pass made after the render stays), or the film's own mix again with --remix.

Which frames. Every render writes a small manifest into the file's `comment` tag: per layer a fingerprint of what
the document says about it and of the files it draws from (a picture swapped under the same name counts), its time
on screen, and the layers it depends on. --patch compares it with the document as it is now: the changed layers,
everything parented to them, matted by them or reading them in a formula, each on its own time on screen (a layer
is drawn only from `in` to `out`; motion blur samples inside the frame) plus a frame either side — those frames are
redrawn. --was old.yaml compares with an older document instead (files are then read as they are now). --from/--to
name the window by hand. A change of the whole film (size, fps, duration, words, background, motion blur…) cannot be
patched: the whole film is rendered again.

Checked before it is called done: as many frames as before at the same times; the copied part identical packet for
packet; the redrawn blocks decoded and compared with the old ones — the frames outside the window must come out the
same (if one does not, the window was too small and it is said), and at every joint the step in brightness and
colour from the frame before must be what it was."""
import base64, glob, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time, zlib
import numpy as np

TAG = 'kadr-manifest:1:'


# ---------------------------------------------------------------- the manifest: what each layer is and when it is on

def _file_digest(p, _cache={}):
    st = os.stat(p)
    key = (p, st.st_size, st.st_mtime_ns)
    if key not in _cache:
        h = hashlib.sha1(str(st.st_size).encode())
        with open(p, 'rb') as f:
            if st.st_size <= 8 << 20:
                h.update(f.read())
            else:                                              # footage: its size, head and tail (reading 4K clips whole costs seconds)
                h.update(f.read(1 << 20))
                f.seek(-(1 << 20), 2)
                h.update(f.read())
        _cache[key] = h.hexdigest()[:16]
    return _cache[key]


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


def _files(film, v):
    """every file a piece of the document names, with the files made from it that lie beside it (clip.track.json,
    clip.matte.mp4, photo.depth.png …) → their fingerprints"""
    out = {}
    for s in _strings(v):
        if not s or len(s) > 1024 or '\n' in s or '://' in s:
            continue
        s2 = os.path.expanduser(s)
        for p in ([s2] if os.path.isabs(s2) else [os.path.join(film.root, s2), os.path.join(film.dir, s2)]):
            if os.path.isfile(p):
                stem = os.path.splitext(p)[0]
                for q in sorted(set(glob.glob(glob.escape(stem) + '.*')) | {p}):
                    if os.path.isfile(q):
                        out[os.path.relpath(q, film.dir)] = _file_digest(q)
                break
    return out


def _ordered(v):
    """the same document with its keys in one order: times first, by number, then words. A keyed property has both
    ({0: 0, 0.5: 1, ease: linear}), and json's own sort_keys cannot compare a number with a word"""
    if isinstance(v, dict):
        return {k: _ordered(v[k]) for k in sorted(v, key=lambda k: (0, k, '') if isinstance(k, (int, float)) else (1, 0, str(k)))}
    return [_ordered(x) for x in v] if isinstance(v, (list, tuple)) else v


def _dig(obj, files):
    return hashlib.sha1((json.dumps(_ordered(obj), default=str, ensure_ascii=False) + json.dumps(files, sort_keys=True)).encode()).hexdigest()[:16]


QUOTED = re.compile(r'''["']([^"']{1,200})["']''')


def _deps(raw, ids):
    """the layers this one reads: named as a whole value (parent, matte src, map …) or quoted in a formula (layer("x"))"""
    got = set()
    for s in _strings(raw):
        if s in ids:
            got.add(s)
        for m in QUOTED.findall(s):
            if m in ids:
                got.add(m)
    return got


def manifest(film, enc=None, i0=0):
    """what the film is, layer by layer — written into each render and compared by --patch"""
    import yaml
    data = yaml.safe_load(open(film.path, encoding='utf-8')) or {}
    top = {k: v for k, v in data.items() if k not in ('layers', 'shots')}   # shots become layers: those are compared one by one
    fd = dict(top.get('film') or {})
    audio = fd.pop('audio', [])
    top['film'] = fd
    ids = {L['id'] for L in film.layers}
    through = _deps({k: fd.get(k) for k in ('events', 'lights', 'vars')}, ids)      # a lamp fixed to a layer, a collision of two: who listens to them reads those layers
    rows = []
    for L in film.layers:
        raw = L.get('raw') or {}
        deps = _deps(raw, ids - {L['id']})
        text = json.dumps(raw, default=str, ensure_ascii=False)
        if 'amp(' in text or 'sound' in text:                  # reads the sound: changes when the sound does
            deps.add('~audio')
        if through and re.search(r'event|light|glass|var\(', text):
            deps |= through - {L['id']}
        t1 = L['out'] if math.isfinite(L['out']) else film.duration
        rows.append([L['id'], _dig(raw, _files(film, raw)), round(float(L['in']), 4), round(float(min(t1, film.duration)), 4), sorted(deps)])
    return {'v': 1, 'fps': film.fps, 'frames': film.frames, 'i0': i0, 'film': _dig(top, _files(film, top)),
            'audio': _dig(audio, _files(film, audio)), 'layers': rows, 'enc': enc}


def pack(m):
    return TAG + base64.b64encode(zlib.compress(json.dumps(m, separators=(',', ':'), ensure_ascii=False).encode(), 9)).decode()


def unpack(s):
    if not s or not s.startswith(TAG):
        return None
    try:
        return json.loads(zlib.decompress(base64.b64decode(s[len(TAG):])))
    except (ValueError, zlib.error):
        return None


def windows(old, new, fps, frames):
    """the frames to draw again: [(first, last)], merged, and why → (windows, reasons, whole). whole: what changed is
    the film itself (its size, time, words, background …) — no window helps"""
    if old['film'] != new['film'] or abs(old['fps'] - new['fps']) > 1e-9 or old['frames'] != new['frames']:
        return [], ['изменился сам фильм (размер, кадры в секунду, длительность, слова, фон, размытие движения…)'], True
    o = {r[0]: r for r in old['layers']}
    n = {r[0]: r for r in new['layers']}
    changed = {k for k in o.keys() | n.keys() if (o.get(k) or [None, None])[1] != (n.get(k) or [None, None])[1]}
    if old['audio'] != new['audio']:
        changed.add('~audio')
    why = {k: 'изменился' if k in o and k in n else 'добавлен' if k in n else 'убран' for k in changed if k != '~audio'}
    hit = set(changed)
    while True:                                                # what reads a changed layer changes too (children, matted, formulas)
        more = {k for k, r in list(o.items()) + list(n.items()) if k not in hit and any(d in hit for d in r[4])}
        if not more:
            break
        for k in more:
            why[k] = 'зависит от ' + ', '.join(sorted(d for d in (n.get(k) or o.get(k))[4] if d in hit))
        hit |= more
    spans = []
    for k in hit - {'~audio'}:
        for r in (o.get(k), n.get(k)):
            if r is not None and r[3] > r[2]:
                a = max(0, math.ceil((r[2] - 1e-3) * fps - 1e-6) - 1)        # a layer is on for the frames whose time t + 1 ms lies in [in, out)
                b = min(frames - 1, math.ceil((r[3] - 1e-3) * fps - 1e-6))   # (one frame either side to spare)
                if b >= a:
                    spans.append([a, b])
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    reasons = [f'{k}: {why[k]}' for k in sorted(why)] + (['звук изменился'] if '~audio' in changed else [])
    return [tuple(w) for w in merged], reasons, False


# ---------------------------------------------------------------- the old file

def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def probe(path):
    """frames, their times, key frames, codec and the manifest of a finished file"""
    j = json.loads(_run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-show_data_hash', 'sha256', '-of', 'json', path], text=True).stdout or '{}')
    v = next((s for s in j.get('streams', []) if s.get('codec_type') == 'video'), None)
    if v is None:
        raise ValueError(f'{path}: нет видео')
    pk = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts,duration,flags', '-of', 'csv=p=0', path], text=True).stdout.split()
    rows = [r.split(',') for r in pk if r]
    keys = [i for i, r in enumerate(rows) if 'K' in r[2]]          # (no B-frames in a Kadr file: decode order is display order)
    num, den = map(int, v['r_frame_rate'].split('/'))
    tags = (j.get('format') or {}).get('tags') or {}
    return dict(n=len(rows), pts=[(int(r[0]), int(r[1] or 0)) for r in rows], keys=keys, fps=num / den, codec=v['codec_name'],
                tag=v.get('codec_tag_string'), extradata=v.get('extradata_hash'), size=(v['width'], v['height']), pix=v.get('pix_fmt'),
                bframes=int(v.get('has_b_frames') or 0), audio=any(s.get('codec_type') == 'audio' for s in j.get('streams', [])),
                manifest=unpack(tags.get('comment') or tags.get('COMMENT') or ''))


def x264_options(path):
    """the settings x264 wrote into its first frame («crf=18.0 … bframes=0 …»), or None"""
    raw = _run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v:0', '-frames:v', '1', '-c', 'copy', '-bsf:v', 'h264_mp4toannexb', '-f', 'h264', '-']).stdout
    m = re.search(rb'x264 - core (\d+).*?options: ([^\x00\x80]*)', raw, re.S)
    if not m:
        return None
    return m.group(1).decode(), dict(kv.split('=', 1) for kv in m.group(2).decode('latin-1').split() if '=' in kv)


# ---------------------------------------------------------------- comparing pictures

def _frames(path, first, count, fps, W, H):
    """frames [first, first + count) of a file, decoded, one at a time (8-bit RGB)"""
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{max(0.0, (first - 0.25) / fps)}', '-i', path, '-frames:v', str(count),
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    n = W * H * 3
    try:
        for _ in range(count):
            b = p.stdout.read(n)
            if len(b) < n:
                return
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally:
        p.stdout.close()
        p.wait()


def _half(f):
    """the picture at half size (2×2 means): enough to see a changed detail, half the noise of the coding"""
    H, W = (f.shape[0] // 2) * 2, (f.shape[1] // 2) * 2
    return f[:H, :W].reshape(H // 2, 2, W // 2, 2, 3).astype(np.float32).mean((1, 3))


def compare(old, new, ranges, fps, W, H):
    """the redrawn blocks against the old ones, frame by frame → per frame: (identical, changed, the largest difference,
    the mean colour before, after). Changed: a visible spot — at least CHANGED_PX half-size pixels moved by more than
    CHANGED of 255. The same picture coded again from a different frame before it moves a few pixels by up to ~35
    (measured on a moving ball with motion blur: ≤ 4 pixels over 24, none over 40); a swapped picture moves hundreds"""
    out = {}
    for a, b in ranges:
        lo, hi = max(0, a - 1), b                              # one old frame either side: the joints (b: the first frame after)
        for k, (x, y) in enumerate(zip(_frames(old, lo, hi - lo + 1, fps, W, H), _frames(new, lo, hi - lo + 1, fps, W, H))):
            same = np.array_equal(x, y)
            hx, hy = _half(x), _half(y)
            d = np.abs(hx - hy).max(-1)
            big = int((d > CHANGED).sum())
            out[lo + k] = (same, big >= max(8, d.size * 1e-4), float(d.max()), hx.mean((0, 1)), hy.mean((0, 1)))
    return out


# ---------------------------------------------------------------- the patch

CHANGED = 40.0         # see compare()


def run(a, film):
    from . import cli
    t0 = time.time()
    old, out = os.path.abspath(a.patch), os.path.abspath(a.out)
    say = lambda s: print(s, file=sys.stderr, flush=True)
    if a.alpha:
        say('kadr render --patch: только для mp4/mov без прозрачности')
        return 1
    if old == out:
        say('kadr render --patch: -o должен быть новым файлом — готовый не перезаписывается (проверьте результат, потом замените сами)')
        return 1
    if not os.path.isfile(old):
        say(f'kadr render --patch: нет файла {old}')
        return 1
    info = probe(old)
    m_old = info['manifest']
    i0 = (m_old or {}).get('i0', 0)
    n = info['n']
    if abs(info['fps'] - film.fps) > 1e-6:
        say(f'kadr render --patch: в файле {info["fps"]:g} к/с, в документе {film.fps:g} — это другой фильм, нужен полный рендер')
        return 1
    if info['bframes']:
        say('kadr render --patch: в файле есть B-кадры — его делал не Kadr; кадры такого файла без перекодирования не заменить')
        return 1
    if i0 + n > film.frames + 1 or (m_old is None and n != film.frames):
        say(f'kadr render --patch: в файле {n} кадров, в документе {film.frames} — длительность другая, нужен полный рендер')
        return 1

    # which frames
    if a.start is not None or a.end is not None:
        A = int(round(film.time(a.start) * film.fps)) - i0 if a.start is not None else 0
        B = int(round(film.time(a.end) * film.fps)) - 1 - i0 if a.end is not None else n - 1
        wins, reasons = [(max(0, A), min(n - 1, B))], [f'окно задано вручную: {a.start or 0} … {a.end or "конец"}']
    else:
        from .doc import Film
        if a.was:
            m_old = manifest(Film(a.was), i0=i0)
            src = f'с документом {a.was}'
        elif m_old is None:
            say('kadr render --patch: в файле нет описи слоёв (он отрендерен до того, как Kadr стал её писать) — '
                'назовите окно сами (--from 24.5 --to 28.7) или старый документ (--was старый.yaml)')
            return 1
        else:
            src = 'с описью в готовом файле'
        wins, reasons, whole = windows(m_old, manifest(film, i0=i0), film.fps, film.frames)
        if whole:
            say(f'kadr render --patch: {reasons[0]} — заплаткой не поправить, нужен полный рендер')
            return 1
        wins = [(max(0, a_ - i0), min(n - 1, b_ - i0)) for a_, b_ in wins if b_ >= i0 and a_ - i0 < n]
        say(f'сравнение {src}: ' + ('; '.join(reasons[:12]) + (f' … и ещё {len(reasons) - 12}' if len(reasons) > 12 else '') if reasons else 'ничего не изменилось'))
    if 'звук изменился' in reasons and not a.remix:
        say('ВНИМАНИЕ: звук в документе изменился, а звук берётся из готового файла — добавьте --remix, чтобы свести его заново')

    # the blocks those frames lie in: the render's own grid when the file is Kadr's (every BLOCK-th frame a key frame)
    grid = list(range(0, n, cli.BLOCK))
    keys = set(info['keys'])
    kadr_grid = all(g in keys for g in grid)
    if not kadr_grid:
        if not info['keys'] or info['keys'][0] != 0:
            say('kadr render --patch: файл не начинается с ключевого кадра — его не разрезать без перекодирования')
            return 1
        grid = info['keys']
        say('файл резан не по блокам Kadr — режу по его ключевым кадрам (новые кадры будут не бит в бит как у полного рендера, но того же качества)')
    ranges = []
    for A, B in wins:
        K0 = max(g for g in grid if g <= A)
        K1 = min([g for g in grid if g > B] + [n])
        if ranges and K0 <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], K1)
        else:
            ranges.append([K0, K1])

    # the encoder: as in the first render (written in the manifest), else as the flags say
    enc = (m_old or {}).get('enc') or {}
    hw = cli.hw_encoder() if (enc.get('preset') == 'hw' if enc else a.hw) else None
    preset = 'hw' if hw else enc.get('preset') or ('veryfast' if a.draft else a.preset)
    crf = enc.get('crf', a.crf)
    gpu = enc.get('gpu', a.gpu)
    if enc:
        say(f'кодирую как в первом рендере: {"аппаратный кодер" if preset == "hw" else f"x264 crf {crf} {preset}"}{", видеокарта" if gpu else ""}')
    tmp = tempfile.mkdtemp(prefix='kadr_patch_')
    try:
        jobs = [(i0 + b, i0 + min(b + cli.BLOCK, K1), os.path.join(tmp, f'new{b:07}.mp4'), crf, preset) for K0, K1 in ranges for b in range(K0, K1, cli.BLOCK)]
        total = sum(j[1] - j[0] for j in jobs)
        t_draw = time.time()
        if jobs:
            a.gpu = gpu
            if a.jobs is None:
                a.jobs = min(len(jobs), cli.GPU_JOBS if gpu else max(1, cli.default_jobs() - (0 if a.fg else 1)))
            cli.render_jobs(a, film, jobs, total)
        t_draw = time.time() - t_draw

        # the new pieces must fit the old file: the same codec and stream parameters, the same x264 settings
        if jobs:
            p0 = probe(jobs[0][2])
            bad = [f'{k}: было {info[k]}, стало {p0[k]}' for k in ('codec', 'size', 'pix', 'extradata') if info[k] != p0[k]]
            if info['codec'] == 'h264':
                xo, xn = x264_options(old), x264_options(jobs[0][2])
                if xo and xn:
                    diff = [f'{k}={xo[1].get(k)} → {xn[1].get(k)}' for k in sorted(xo[1].keys() | xn[1].keys()) if xo[1].get(k) != xn[1].get(k) and k not in ('threads', 'lookahead_threads', 'sliced_threads')]
                    if diff:
                        bad.append('настройки x264: ' + ', '.join(diff[:8]))
                    elif xo[0] != xn[0]:
                        say(f'x264 другой версии (core {xo[0]} → {xn[0]}): новые кадры не бит в бит как у полного рендера, но того же качества')
            if bad:
                say('kadr render --patch: новые кадры закодированы не так, как готовый файл — ' + '; '.join(bad) +
                    '. Укажите те же --crf/--preset/--hw, что при рендере (или сделайте полный рендер)')
                return 1

        # cut the old file on the block boundaries without decoding, put the new blocks in between
        cuts = sorted({c for r in ranges for c in r} - {0, n})
        bounds = [0] + cuts + [n]
        if cuts:
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', old, '-map', '0:v:0', '-c', 'copy', '-f', 'segment', '-reset_timestamps', '1',
                            '-segment_frames', ','.join(map(str, cuts)), os.path.join(tmp, 'old%04d.mp4')], check=True)
        else:
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', old, '-map', '0:v:0', '-c', 'copy', os.path.join(tmp, 'old0000.mp4')], check=True)
        lst = []
        for k, (s, e) in enumerate(zip(bounds, bounds[1:])):
            if any(K0 <= s and e <= K1 for K0, K1 in ranges):
                lst += [j[2] for j in jobs if s <= j[0] - i0 < e]
            else:
                lst.append(os.path.join(tmp, f'old{k:04d}.mp4'))
        open(os.path.join(tmp, 'list.txt'), 'w', encoding='utf-8').write(''.join(f"file '{p}'\n" for p in lst))
        cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt'), '-i', old]
        if a.remix:
            from .audio import mix, SR, LIMITER
            sound = mix(film, i0 / film.fps, (i0 + n) / film.fps)
            wav = os.path.join(tmp, 'mix.f32')
            sound.astype(np.float32).tofile(wav)
            cmd += ['-f', 'f32le', '-ac', '2', '-ar', str(SR), '-i', wav, '-map', '0:v', '-map', '2:a', '-filter:a', LIMITER + ',apad',
                    '-c:a', 'aac', '-b:a', '256k', '-shortest']
        else:
            cmd += ['-map', '0:v', '-map', '1:a?', '-c:a', 'copy']
        m_new = manifest(film, enc=dict(crf=crf, preset=preset, gpu=bool(gpu)), i0=i0)
        cmd += ['-c:v', 'copy', *(['-tag:v', info['tag']] if info['tag'] in ('hvc1', 'avc1') else []), '-map_metadata', '1',
                '-metadata', 'comment=' + pack(m_new), '-movflags', '+faststart', out]
        subprocess.run(cmd, check=True)

        # checks: the same frames at the same times; the copied part the same packets; the redrawn blocks against the old
        got = probe(out)
        problems = []
        if got['n'] != n or got['pts'] != info['pts']:
            problems.append(f'кадров {got["n"]} из {n}' if got['n'] != n else 'времена кадров разошлись с прежними')
        md5 = lambda p: [ln.split(',')[-1].strip() for ln in _run(['ffmpeg', '-v', 'error', '-i', p, '-map', '0:v:0', '-c', 'copy', '-f', 'framemd5', '-'], text=True).stdout.splitlines() if ln and not ln.startswith('#')]
        mo, mn = md5(old), md5(out)
        inside = lambda i: any(K0 <= i < K1 for K0, K1 in ranges)
        copied = [i for i in range(min(len(mo), len(mn))) if not inside(i)]
        diff_copy = [i for i in copied if mo[i] != mn[i]]
        if diff_copy:
            problems.append(f'скопированные кадры отличаются: {diff_copy[:5]}')
        cmpd = compare(old, out, ranges, film.fps, *info['size'])
        want = lambda i: any(A <= i <= B for A, B in wins)
        changed = sorted(i for i, r in cmpd.items() if r[1])
        stray = [i for i in changed if not want(i)]
        if stray:
            problems.append(f'изменились кадры вне окна {stray[:6]} — окно мало: задайте --from/--to шире или сделайте полный рендер')
        joints = []
        for K0, K1 in ranges:
            for j in (K0, K1):
                if 0 < j < n and j - 1 in cmpd and j in cmpd:
                    jo = cmpd[j][3] - cmpd[j - 1][3]                  # the step from the frame before, before and after the patch
                    jn = cmpd[j][4] - cmpd[j - 1][4]
                    d = float(np.abs(jn - jo).max())
                    joints.append((j, d))
                    if d > 1.5 and not (want(j) or want(j - 1)):
                        problems.append(f'на стыке у кадра {j} скачок яркости/цвета {d:.1f} из 255')
        same = [i for i, r in cmpd.items() if inside(i) and not want(i)]
        exact = sum(cmpd[i][0] for i in same)
        dt = time.time() - t0
        span = ', '.join(f'{K0}–{K1 - 1}' for K0, K1 in ranges) or 'ни одного'
        say(f'{out}: перерисовано {total} кадров из {n} ({span}; {t_draw:.1f} с рисования), всё вместе {dt:.1f} с')
        say(f'  изменились по-настоящему: {_spans(changed) or "ни один"}; кадров {got["n"]} из {n}, времена те же: {"да" if got["pts"] == info["pts"] else "НЕТ"}; '
            f'скопировано пакет в пакет: {len(copied) - len(diff_copy)} из {len(copied)}')
        if same:
            say(f'  перерисованные кадры вне правки совпали с прежними: {exact} из {len(same)} бит в бит' +
                ('' if exact == len(same) else f', остальные в пределах шума кодека (отдельные точки до {max(cmpd[i][2] for i in same):.0f} из 255)'))
        if joints:
            say('  стыки (скачок яркости/цвета к предыдущему кадру против прежнего): ' + ', '.join(f'кадр {j}: {d:.2f}' for j, d in joints))
        if problems:
            say('ПРОБЛЕМЫ: ' + '; '.join(problems))
            return 2
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _spans(ix):
    out, s = [], None
    for k, i in enumerate(ix):
        if s is None:
            s = p = i
        elif i == p + 1:
            p = i
        else:
            out.append(f'{s}–{p}' if p > s else f'{s}')
            s = p = i
        if k == len(ix) - 1:
            out.append(f'{s}–{p}' if p > s else f'{s}')
    return ', '.join(out)
