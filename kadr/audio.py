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
        for (t0, v0, e), (t1, v1, _) in zip(ks, ks[1:]):
            if e != 'linear' or t1 <= t0 + 0.03:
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
                                    volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), duck=0.0,
                                    duck_eq=0.0, duck_music=L.get('duck_music', 0.0),
                                    fade_in=min(0.02, L['fade_in'] or 0.02), fade_out=min(0.03, L['fade_out'] or 0.03), where=L['id'],
                                    audio_filter=L.get('audio_filter')))
                continue
            if L.get('segments'):
                out.append(dict(src=L['src'], role=L.get('role', 'fx'), at=L['in'], start=0.0, end=None,
                                segments=L['segments'], crossfade=L.get('crossfade', 0.012), tempo=L['speed'],
                                volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), duck=0.0,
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
                            volume=L.get('volume') or 0.0, loudness=L.get('loudness'), max_gain=L.get('max_gain', 99), duck=0.0,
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
            lu = clip_lufs(a['src'], a['start'], dur, x)
            if lu is not None and lu > -70:
                g += min(a['loudness'] - lu, a.get('max_gain', 99))
        x = fade(x * 10 ** (g / 20), a['fade_in'], a['fade_out'])
        i = int(round(a['at'] * SR))
        if i < 0:                                              # started before the film: play only what falls inside
            x, i = x[-i:], 0
        if i >= n or not len(x):
            continue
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
