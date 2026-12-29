"""The sound mix: voice, music ducked under the voice, effects and footage sound, then one gain to the film loudness.
   Levels in LUFS (ffmpeg ebur128); ducking follows the voice-over words when the film has them, else the voice tracks' own energy."""
import functools, math, re, subprocess
import numpy as np
from .media import probe

SR = 48000
RAMP = 0.35            # s, duck attack/release
GAP = 0.3              # s, pauses shorter than this keep the music down
LIMITER = 'alimiter=limit=0.891:level=0:attack=5:release=60'   # −1 dBFS, no auto-level: the loudness gain stays


def decode(path, start=0.0, dur=None, tempo=1.0, af=None):
    """stereo float32 at SR; tempo ≠ 1 plays a sped-up / slowed footage sound in step with its picture (pitch kept)"""
    from . import safe
    af = safe.audio_filter(af) if af else af                    # only named filters with plain values (kadr/safe.py)
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.6f}', *safe.LOCAL, '-i', path]
    if dur is not None:
        cmd += ['-t', f'{dur:.6f}']
    if abs(tempo - 1) > 1e-4:
        steps, x = [], tempo
        while x < 0.5 or x > 2:                                # atempo takes 0.5…2 per stage
            steps.append(0.5 if x < 0.5 else 2.0)
            x /= steps[-1]
        af = ','.join([f'atempo={v:.5f}' for v in steps + [x]] + ([af] if af else []))
    if af:
        cmd += ['-af', af]
    cmd += ['-vn', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32).reshape(-1, 2).copy()


def lufs_of(a):
    """integrated loudness of a float32 stereo array (fed to ffmpeg in pieces: a whole film is ~1 GB, no copy of it)"""
    p = subprocess.Popen(['ffmpeg', '-v', 'info', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-i', '-', '-af', 'ebur128', '-f', 'null', '-'],
                         stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    import threading
    err = []
    th = threading.Thread(target=lambda: err.append(p.stderr.read()))
    th.start()
    a = np.ascontiguousarray(a, np.float32)
    for i in range(0, len(a), SR * 10):
        p.stdin.write(a[i:i + SR * 10].tobytes())
    p.stdin.close()
    p.wait()
    th.join()
    v = re.findall(rb'I:\s+(-?[\d.]+) LUFS', err[0] if err else b'')
    return float(v[-1]) if v else None


@functools.lru_cache(None)
def file_lufs(path):
    return lufs_of(decode(path))


def active_rms_lufs(a):
    """active loudness for short clips (< 3 s) where ITU-R BS.1770 / ebur128 400 ms gating returns None or under-reads:
    mean power of 20 ms windows above -45 dBFS (and within 20 dB of the clip's peak window), mapped to LUFS scale"""
    if not len(a):
        return None
    win = max(1, int(0.02 * SR))
    m = len(a) // win
    if m < 1:
        p = float((a.astype(np.float64) ** 2).mean())
        return -0.691 + 10.0 * np.log10(p) if p > 1e-12 else None
    w = (a[:m * win].astype(np.float64).reshape(m, win, -1) ** 2).mean(axis=(1, 2))
    top = float(w.max())
    if top <= 1e-12:
        return None
    gate = max(10.0 ** (-45.0 / 10.0), top * 0.01)
    act = w[w >= gate]
    p = float(act.mean()) if len(act) else top
    return -0.691 + 10.0 * np.log10(max(p, 1e-12))


def clip_lufs(path, start, dur, x):
    """integrated loudness of the actual played slice `x`; uses active_rms_lufs when shorter than 3 s or when ebur128 gates out"""
    if abs(start) < 1e-6 and dur is None and len(x) >= int(3.0 * SR):
        lu = file_lufs(path)
        if lu is not None and lu > -70:
            return lu
    if len(x) >= int(3.0 * SR):
        lu = lufs_of(x)
        if lu is not None and lu > -70:
            return lu
    return active_rms_lufs(x)


def carve_voice_band(a, gain_db=-4.0, f0=1850.0, q=1.1):
    """zero-phase overlap-add bell EQ cut in the speech-clarity band (1.85 kHz) — applied dynamically under voice"""
    if not len(a) or gain_db >= -1e-3:
        return a
    N = 4096
    hop = N // 2
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    bw = f0 / max(0.1, q)
    # smooth symmetric bell curve in log-frequency around f0
    bell = np.exp(-0.5 * (np.log2(np.maximum(freqs, 1.0) / f0) / (np.log2(1.0 + bw / f0) * 0.85)) ** 2)
    H = (10.0 ** ((gain_db * bell) / 20.0)).astype(np.float32)[:, None]
    win = np.hanning(N).astype(np.float32)[:, None]
    pad = np.pad(a, ((hop, hop + N), (0, 0)))
    out = np.zeros_like(pad)
    wsum = np.zeros((len(pad), 1), np.float32)
    w2 = win * win
    for i in range(0, len(pad) - N + 1, hop):
        spec = np.fft.rfft(pad[i:i + N] * win, axis=0)
        out[i:i + N] += np.fft.irfft(spec * H, n=N, axis=0).astype(np.float32) * win
        wsum[i:i + N] += w2
    out /= np.maximum(wsum, 1e-6)
    return out[hop:hop + len(a)]


def fade(a, fin, fout):
    n = len(a)
    for secs, rev in ((fin, False), (fout, True)):
        k = min(n, int(secs * SR))
        if k > 0:
            r = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k, dtype=np.float32)))[:, None]
            if rev:
                a[n - k:] *= r[::-1]
            else:
                a[:k] *= r
    return a


def apply_pan(x, film, track_at, pan_prop=None, pan_to=None):
    """Equal-power stereo panning (`p in [-1, 1]`): identity at center (`p = 0`), full energy Left at `-1` and Right at `+1`."""
    if not len(x) or (pan_prop is None and not pan_to):
        return x
    from .render import place
    L_target = film._by_id.get(pan_to) if pan_to else None
    dur_s = len(x) / SR
    step_s = 0.01
    m = max(2, int(math.ceil(dur_s / step_s)) + 1)
    ts = track_at + np.linspace(0.0, dur_s, m, dtype=np.float64)
    p_ctrl = np.zeros(m, np.float32)

    last_lp = None
    if L_target is not None:
        # Pre-seed last_lp from nearest active timestamp if track starts slightly before layer `in`
        pl0 = place(film, L_target, max(L_target['in'], min(float(ts[0]), L_target['out'] - 1e-4)))
        if pl0 is not None:
            last_lp = max(-1.0, min(1.0, (float(pl0[0]) - film.W * 0.5) / max(film.W * 0.5, 1.0) * 0.92))

    for j, tau in enumerate(ts):
        pv = 0.0
        if L_target is not None:
            pl = place(film, L_target, float(tau))
            if pl is not None:
                last_lp = max(-1.0, min(1.0, (float(pl[0]) - film.W * 0.5) / max(film.W * 0.5, 1.0) * 0.92))
            if last_lp is not None:
                pv += last_lp
        if pan_prop is not None:
            pv += float(pan_prop.at(float(tau)))
        p_ctrl[j] = max(-1.0, min(1.0, pv))

    if np.all(np.abs(p_ctrl) < 1e-5):
        return x
    p = np.interp(np.linspace(0.0, m - 1, len(x), dtype=np.float64), np.arange(m, dtype=np.float64), p_ctrl).astype(np.float32)
    theta = (p + 1.0) * (math.pi * 0.25)
    gL = (math.sqrt(2.0) * np.cos(theta)).astype(np.float32)
    gR = (math.sqrt(2.0) * np.sin(theta)).astype(np.float32)
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1]) * (1.0 - np.abs(p))
    out = np.empty_like(x)
    out[:, 0] = mid * gL + side
    out[:, 1] = mid * gR - side
    return out


@functools.lru_cache(16)
def _studio_room_ir(preset, decay_q):
    """Synthesize deterministic stereo studio room impulse response `(N_ir, 2)` combining early wall reflections
    with a decorrelated low-passed velvet-noise tail."""
    decay = max(0.05, float(decay_q))
    n_ir = max(256, int(round(decay * SR)))
    ir = np.zeros((n_ir, 2), np.float32)

    if preset == 'small_booth':
        taps_ms = ((4.8, 5.4, 0.52), (8.3, 7.6, -0.38), (12.1, 13.0, 0.28), (16.4, 15.5, -0.21), (21.0, 22.3, 0.15))
        f_cut, f_hp = 2600.0, 130.0
    elif preset == 'cinema_hall':
        taps_ms = ((13.5, 15.1, 0.55), (21.8, 19.9, -0.44), (31.4, 33.6, 0.36), (43.0, 40.8, 0.29),
                   (55.2, 58.0, -0.23), (68.5, 65.4, 0.18))
        f_cut, f_hp = 4200.0, 95.0
    else:  # tight_studio
        taps_ms = ((6.8, 7.7, 0.54), (11.4, 10.5, -0.40), (16.9, 18.2, 0.31), (22.6, 21.3, -0.24),
                   (28.9, 30.4, 0.18), (35.2, 33.8, -0.14))
        f_cut, f_hp = 3400.0, 115.0

    for ms_l, ms_r, amp in taps_ms:
        il, ir_i = int(round(ms_l * 1e-3 * SR)), int(round(ms_r * 1e-3 * SR))
        if il < n_ir:
            ir[il, 0] += amp
        if ir_i < n_ir:
            ir[ir_i, 1] += amp * 0.96

    rng = np.random.default_rng(202604 + int(round(decay * 1000)))
    t_ax = np.arange(n_ir, dtype=np.float32) / SR
    # Smooth build-up over first 8 ms, then exponential RT-like decay
    env = (1.0 - np.exp(-t_ax / 0.006)) * np.exp(-4.2 * t_ax / decay)
    tail = rng.standard_normal((n_ir, 2)).astype(np.float32) * env[:, None] * 0.16
    tail[:int(0.004 * SR)] = 0.0
    ir += tail

    # Spectral shaping: studio HF wall absorption + LF rumble cut
    n_fft = 1 << int(math.ceil(math.log2(n_ir * 2)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    lp = 1.0 / (1.0 + (freqs / f_cut) ** 2)
    hp = (freqs ** 2) / (freqs ** 2 + f_hp ** 2)
    H = (lp * hp).astype(np.float32)[:, None]
    ir_f = np.fft.irfft(np.fft.rfft(ir, n=n_fft, axis=0) * H, n=n_fft, axis=0)[:n_ir].astype(np.float32)
    # Normalize total wet IR energy so `mix` represents predictable wet-to-dry balance
    nrm = float(np.sqrt(np.mean(np.sum(ir_f ** 2, axis=0))))
    if nrm > 1e-6:
        ir_f /= nrm
    return ir_f


def apply_room_ir(x, room_cfg, max_extra=0):
    """Convolve stereo clip `x` with cached studio impulse response via fast FFT overlap-add, extending by up to
    `max_extra` samples so reverb tails decay naturally after speech/SFX ends."""
    if not len(x) or not room_cfg or room_cfg.get('mix', 0.0) <= 1e-4:
        return x
    mix_w = float(room_cfg['mix'])
    ir = _studio_room_ir(room_cfg['preset'], round(float(room_cfg['decay']), 3))
    ext = min(len(ir) - 1, max(0, int(max_extra)))
    out_len = len(x) + ext
    m_ir = len(ir)

    block = 32768
    n_fft = 1 << int(math.ceil(math.log2(min(len(x), block) + m_ir)))
    H_ir = np.fft.rfft(ir, n=n_fft, axis=0)
    step = n_fft - m_ir + 1
    wet = np.zeros((len(x) + m_ir - 1, 2), np.float32)
    for pos in range(0, len(x), step):
        seg = x[pos:pos + step]
        conv = np.fft.irfft(np.fft.rfft(seg, n=n_fft, axis=0) * H_ir, n=n_fft, axis=0)
        end_p = min(len(wet), pos + len(seg) + m_ir - 1)
        wet[pos:end_p] += conv[:end_p - pos].astype(np.float32)

    out = np.zeros((out_len, 2), np.float32)
    dry_g = math.sqrt(max(0.0, 1.0 - 0.5 * mix_w))
    out[:len(x)] = x * dry_g
    out += wet[:out_len] * mix_w
    return out


ENV_RATE = 1000         # the duck envelope is shaped at 1 ms steps, then spread to samples (a sample-rate convolution of a
                        # whole film is 10¹² multiplications)


def smooth_mask(on, n, ramp=RAMP):
    """0/1 per millisecond → raised-cosine ramps of `ramp` s, per sample"""
    k = max(1, int(ramp * ENV_RATE))
    w = np.hanning(2 * k + 1).astype(np.float32)
    w /= w.sum()
    e = np.clip(np.convolve(on, w, mode='same'), 0, 1)
    return np.interp(np.arange(n, dtype=np.float64) * (ENV_RATE / SR), np.arange(len(e)), e).astype(np.float32)


def voice_activity(film, voice, n):
    m = int(np.ceil(n * ENV_RATE / SR)) + 1
    on = np.zeros(m, np.float32)
    if film.words:
        spans = []
        for _, s, e, _ in film.words:
            if spans and s - spans[-1][1] < GAP:
                spans[-1][1] = e
            else:
                spans.append([s, e])
        for s, e in spans:
            on[int(s * ENV_RATE):int(e * ENV_RATE)] = 1
    else:                                                     # no words: 20-ms windows of the voice tracks above −45 dBFS
        win, ms = int(0.02 * SR), SR // ENV_RATE
        for i in range(0, n - win, win):
            if np.abs(voice[i:i + win]).max() > 10 ** (-45 / 20):
                on[max(0, (i - int(GAP * SR)) // ms):(i + win + int(GAP * SR)) // ms] = 1
    return smooth_mask(on, n)


def remap_audio_segments(L, dur_src):
    """piecewise-linear playable audio segments [(film_at, src_start, src_end, tempo)] of a time-remapped video layer:
    plays normal / constant-speed stretches (e.g. speech before a freeze-frame) while muting holds, reverses and extreme ramps"""
    rm = L.get('remap')
    if rm is None:
        return []
    t_in, t_out = L['in'], L['out']
    if rm.keys is None and rm.expr is None:
        return []
    segs = []
    if rm.keys is not None:
        ks = rm.keys
        # before first key or after last key: held constant (slope 0 → silent)
        for (t0, v0, e, *arc), (t1, v1, *_) in zip(ks, ks[1:]):
            if arc or e != 'linear' or t1 <= t0 + 0.03:
                continue
            spd = (float(v1) - float(v0)) / (t1 - t0)
            if not (0.25 <= spd <= 4.0):
                continue
            fa, fb = max(t_in, t0), min(t_out, t1)
            if fb <= fa + 0.03:
                continue
            sa = float(v0) + (fa - t0) * spd
            sb = float(v0) + (fb - t0) * spd
            if sa < 0:
                fa += (-sa) / spd
                sa = 0.0
            if sb > dur_src:
                fb -= (sb - dur_src) / spd
                sb = dur_src
            if fb > fa + 0.03 and sb > sa + 0.01:
                segs.append((fa, sa, sb, spd))
    return segs


def decode_segments(path, segments, tempo=1.0, af=None, crossfade=0.012):
    """Assemble multiple source slices [(s0, s1), …] into one sample-accurate stereo array with raised-cosine
    micro-crossfades (`crossfade` s, default 12 ms) at every internal join so speech cuts never click or drift."""
    if not segments:
        return np.zeros((0, 2), np.float32)
    tempo = max(1e-4, float(tempo))
    total_dur = sum(max(0.0, s1 - s0) for s0, s1 in segments) / tempo
    total_n = max(0, int(round(total_dur * SR)))
    if total_n == 0:
        return np.zeros((0, 2), np.float32)
    out = np.zeros((total_n, 2), np.float32)
    xf = max(0, int(round(float(crossfade) * SR)))
    half_xf = xf // 2
    cur_t = 0.0
    m = len(segments)
    for idx, (s0, s1) in enumerate(segments):
        seg_film_dur = max(0.0, (s1 - s0) / tempo)
        i0 = int(round(cur_t * SR))
        i1 = min(total_n, int(round((cur_t + seg_film_dur) * SR)))
        cur_t += seg_film_dur
        if i1 <= i0:
            continue
        # Symmetric overlap margins around internal joins (clamped so we never step before 0.0s or exceed half segment)
        max_h = min(half_xf, (i1 - i0) // 3)
        pad_l_samp = min(max_h, i0, int(math.floor(s0 / tempo * SR))) if idx > 0 else 0
        pad_r_samp = min(max_h, total_n - i1) if (idx + 1 < m) else 0
        src_start = max(0.0, s0 - (pad_l_samp / SR) * tempo)
        src_dur = (s1 - src_start) + (pad_r_samp / SR) * tempo
        chunk = decode(path, src_start, src_dur, tempo, af)
        want_n = (i1 - i0) + pad_l_samp + pad_r_samp
        if len(chunk) < want_n:
            chunk = np.pad(chunk, ((0, want_n - len(chunk)), (0, 0)))
        else:
            chunk = chunk[:want_n]
        # Outer 3 ms de-click at very first start / very last end; smooth cosine crossfade across internal 2*half_xf joins
        if idx == 0:
            fade(chunk, min(0.004, seg_film_dur * 0.2), 0.0)
        elif pad_l_samp > 0:
            # Left overlap covers [i0 - pad_l_samp .. i0 + pad_l_samp] (width 2 * pad_l_samp)
            w_in = min(len(chunk), 2 * pad_l_samp)
            r = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, w_in, dtype=np.float32)))[:, None]
            chunk[:w_in] *= r
        else:
            fade(chunk, min(0.004, seg_film_dur * 0.2), 0.0)

        if idx + 1 == m:
            fade(chunk, 0.0, min(0.004, seg_film_dur * 0.2))
        elif pad_r_samp > 0:
            w_out = min(len(chunk), 2 * pad_r_samp)
            r = (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, w_out, dtype=np.float32)))[:, None]
            chunk[len(chunk) - w_out:] *= r
        else:
            fade(chunk, 0.0, min(0.004, seg_film_dur * 0.2))

        dst0 = i0 - pad_l_samp
        dst1 = min(total_n, dst0 + len(chunk))
        out[dst0:dst1] += chunk[:dst1 - dst0]
    return out


def tracks(film):
    """film.audio + footage sound of video layers with a volume"""
    out = [a for a in film.audio if not a.get('mute')]        # mute: only for amp() / band() / spectrum to hear (a voice already in the mix)
    for L in film.layers:
        if L['type'] == 'video' and (L.get('volume') is not None or L.get('loudness') is not None):
            pr = probe(L['src'])
            if not pr['audio']:
                continue
            if L.get('remap') is not None:
                for fa, sa, sb, spd in remap_audio_segments(L, pr['duration']):
                    out.append(dict(src=L['src'], role='fx', at=fa, start=sa, end=sb, tempo=spd,
                                    volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), loudness_of=L.get('loudness_of', 'file'), duck=0.0,
                                    duck_eq=0.0, duck_music=L.get('duck_music', 0.0),
                                    fade_in=min(0.02, L['fade_in'] or 0.02), fade_out=min(0.03, L['fade_out'] or 0.03), where=L['id'],
                                    audio_filter=L.get('audio_filter')))
                continue
            if L.get('segments'):
                out.append(dict(src=L['src'], role=L.get('role', 'fx'), at=L['in'], start=0.0, end=None,
                                segments=L['segments'], crossfade=L.get('crossfade', 0.012), tempo=L['speed'],
                                volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), loudness_of=L.get('loudness_of', 'file'), duck=0.0,
                                duck_eq=0.0, duck_music=L.get('duck_music', 0.0),
                                fade_in=L['fade_in'], fade_out=L['fade_out'], where=L['id'],
                                audio_filter=L.get('audio_filter')))
                continue
            end = L['from'] + (L['out'] - L['in']) * L['speed']
            if L.get('until') is not None:
                end = min(end, L['until'])
            if L.get('sound_to') is not None:
                end = min(end, L['sound_to'])
            out.append(dict(src=L['src'], role='fx', at=L['in'], start=L['from'], end=end, tempo=L['speed'],
                            volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), loudness_of=L.get('loudness_of', 'file'), duck=0.0,
                            duck_eq=0.0, duck_music=L.get('duck_music', 0.0),
                            fade_in=min(0.05, L['fade_in'] or 0.05), fade_out=min(0.12, L['fade_out'] or 0.05), where=L['id'],
                            audio_filter=L.get('audio_filter')))
    return out


def mix(film, t0=0.0, t1=None):
    """float32 stereo mix of [t0, t1) at SR (peaks are limited to −1 dBFS when muxed, see LIMITER)"""
    t1 = film.duration if t1 is None else t1
    n = int(round(film.duration * SR))
    buses = {r: np.zeros((n, 2), np.float32) for r in ('voice', 'music', 'fx')}
    env = None
    music_cuts = []                                            # [(sample_start, sample_end, gain_lin)] from clips with duck_music
    for a in sorted(tracks(film), key=lambda a: a['role'] == 'music'):     # voices & fx first: music ducks under voice and duck_music inserts
        dur = None if a['end'] is None else a['end'] - a['start']
        if a.get('segments'):
            x = decode_segments(a['src'], a['segments'], a.get('tempo', a.get('speed', 1.0)), a.get('audio_filter'), a.get('crossfade', 0.012))
            dur = sum(s1 - s0 for s0, s1 in a['segments'])
        else:
            x = decode(a['src'], a['start'], dur, a.get('tempo', a.get('speed', 1.0)), a.get('audio_filter'))
        g = a['volume']
        if a['loudness'] is not None:
            # by the whole file, so two pieces of one take keep their balance; `loudness_of: part` — by what is played (a quiet
            # quote cut out of a loud recording); a clip put together of segments has no other measure
            lu = clip_lufs(a['src'], a['start'], dur, x) if a.get('segments') or a.get('loudness_of') == 'part' else file_lufs(a['src'])
            if lu is not None and lu > -70:
                g += min(a['loudness'] - lu, a.get('max_gain', 99))
        x = fade(x * 10 ** (g / 20), a['fade_in'], a['fade_out'])
        i = int(round(a['at'] * SR))
        if i < 0:                                              # started before the film: play only what falls inside
            x, i = x[-i:], 0
        if i >= n or not len(x):
            continue
        x = x[:n - i]
        if a.get('pan') is not None or a.get('pan_to'):
            x = apply_pan(x, film, i / SR, a.get('pan'), a.get('pan_to'))
        if a.get('room'):
            x = apply_room_ir(x, a['room'], max_extra=n - i - len(x))
            x = x[:n - i]
        dm = a.get('duck_music', 0.0)
        if dm and a['role'] != 'music':
            music_cuts.append((i, i + len(x), 0.0 if dm <= -59.0 else float(10 ** (dm / 20))))
        if a['role'] == 'music' and (a['duck'] or a.get('duck_eq')):
            if env is None:
                env = voice_activity(film, buses['voice'], n)
            e_slice = env[i:i + len(x)][:, None]
            if a.get('duck_eq'):
                carved = carve_voice_band(x, gain_db=float(a['duck_eq']))
                x = x * (1.0 - e_slice) + carved * e_slice
            if a['duck']:
                x *= (1.0 - e_slice * (1.0 - 10 ** (a['duck'] / 20)))
        buses[a['role']][i:i + len(x)] += x
    if music_cuts and buses['music'].any():                    # smooth 80 ms ducking of music under insert clips (B-roll, quotes, reactions)
        m_ms = int(np.ceil(n * ENV_RATE / SR)) + 1
        gain_env = np.ones(n, np.float32)
        for s0, s1, glin in music_cuts:
            on = np.zeros(m_ms, np.float32)
            on[max(0, int(s0 * ENV_RATE / SR)):min(m_ms, int(np.ceil(s1 * ENV_RATE / SR)))] = 1.0
            sm = smooth_mask(on, n, ramp=0.08)
            gain_env = np.minimum(gain_env, 1.0 - sm * (1.0 - glin))
        buses['music'] *= gain_env[:, None]
    out = buses.pop('voice')                                  # summed in place: each bus of a whole film is ~0.8 GB
    out += buses.pop('music')
    out += buses.pop('fx')
    if film.loudness is not None and out.any():
        lu = lufs_of(out)
        if lu is not None and lu > -70:
            out *= 10 ** ((film.loudness - lu) / 20)
    return out[int(t0 * SR):int(t1 * SR)]
