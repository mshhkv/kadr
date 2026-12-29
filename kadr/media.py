"""Footage: probing and frame-exact sequential reading through ffmpeg (no extra dependencies)."""
import functools, json, math, queue, subprocess, threading
import numpy as np


@functools.lru_cache(1)
def can_tonemap():
    """does this machine's ffmpeg have the filters that turn HDR footage into SDR (zscale, tonemap)?"""
    r = subprocess.run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True, encoding='utf-8', errors='replace')
    txt = r.stdout or ''
    return (' zscale ' in txt) and (' tonemap ' in txt)


@functools.lru_cache(None)
def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-show_streams', '-show_format', '-of', 'json', path], capture_output=True, text=True, encoding='utf-8', errors='replace')
    d = json.loads(r.stdout or '{}')
    v = next((s for s in d.get('streams', []) if s['codec_type'] == 'video'), None)
    if v is None:
        raise ValueError(f'в {path} нет видеодорожки')
    rate = v.get('avg_frame_rate', v['r_frame_rate'])
    num, den = map(int, rate.split('/'))
    if not num:
        rate = v['r_frame_rate']
        num, den = map(int, rate.split('/'))
    dur = float(v.get('duration') or d['format']['duration'])
    w, h = int(v['width']), int(v['height'])
    # a phone films upright into a frame stored on its side, with a note to turn it; ffmpeg turns it when it reads, so the
    # frames that come are h × w of what is stored. Without this a portrait clip was read as a sheared mess, silently
    turn = next((float(sd['rotation']) for sd in v.get('side_data_list') or [] if 'rotation' in sd), float((v.get('tags') or {}).get('rotate', 0) or 0))
    if round(abs(turn)) % 180 == 90:
        w, h = h, w
    trc = (v.get('color_transfer') or '').lower()
    prm = (v.get('color_primaries') or '').lower()
    csp = (v.get('color_space') or '').lower()
    return dict(w=w, h=h, fps=num / den, rate=rate, duration=dur,
                audio=any(s['codec_type'] == 'audio' for s in d.get('streams', [])),
                color_transfer=trc, color_primaries=prm, color_space=csp, hdr=trc in ('arib-std-b67', 'smpte2084', 'smpte428'))


def cfr(path):
    """an ffmpeg filter that hands frames out at exactly the clip's average rate: frame n is the picture at n/fps.
    Phones and screen recorders write variable-rate files (a screen recording only stores a frame when the screen
    changed; an exported clip may say 120 fps over frames 1/30 s apart). Raw output otherwise follows the declared
    rate: frames came duplicated or dropped, and a reader that counts them at the average rate played the clip
    slower, in jerks (a 120/30 clip at a quarter of its speed, four copies of each frame)."""
    return f"fps={probe(path)['rate']}:round=near"


def cfr_args(path, first=None):
    # with -copyts the fps filter keeps the source's own clock, so after a seek the first frame out is the one on the
    # grid point n/fps — an output `-r` restarted the clock at the seek and doubled the first frame (one frame late)
    return ['-copyts', '-vf', (first + ',' if first else '') + cfr(path), '-fps_mode', 'passthrough']


class VideoReader:
    """Frame shown at source time t = frame floor(t·fps). Reads forward without re-seeking; seeks (frame-exact) only when asked to jump."""

    def __init__(self, path, tonemap=False):
        self.path = path
        self.tonemap = tonemap
        p = probe(path)
        self.w, self.h, self.fps = p['w'], p['h'], p['fps']
        self.last = max(0, int(p['duration'] * self.fps) - 1)
        self._vf = None
        do_tm = (tonemap is True) or (tonemap == 'auto' and p.get('hdr', False))
        if do_tm and can_tonemap():
            tin = p['color_transfer'] if p.get('color_transfer') in ('arib-std-b67', 'smpte2084') else 'arib-std-b67'
            pin = 'bt2020' if '2020' in (p.get('color_primaries') or 'bt2020') else 'bt2020'
            min_ = 'bt2020nc' if '2020' in (p.get('color_space') or 'bt2020nc') else 'bt2020nc'
            self._vf = (f'zscale=tin={tin}:pin={pin}:min={min_}:t=linear:npl=100,format=gbrpf32le,'
                        f'zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709,format=rgb24')
        self.proc, self.next, self.frame, self.idx = None, None, None, None
        # the last few frames read, by index: motion-blur samples ask for the frame just before the one shown, and a step
        # back used to restart ffmpeg (a feed scrolling under motion blur: 48 new decoders in 41 frames, 6 of 11.6 s waiting)
        self.recent = {}

    def _start(self, n):
        self.close()
        self.recent = {}
        ss = max(0.0, (n - 0.5) / self.fps)                  # frames with pts ≥ ss → the first one out is frame n
        self.proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{ss:.6f}', '-protocol_whitelist', 'file,pipe', '-i', self.path, '-an', *cfr_args(self.path, self._vf), '-f', 'rawvideo',
                                      '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.w * self.h * 3 * 2)
        self.next = n
        # a reader thread keeps up to AHEAD frames waiting: the pipe holds only 64 KB, so without it ffmpeg stalls until
        # each frame is asked for and decoding never overlaps the drawing (the read lets go of Python's lock)
        self.q = queue.Queue(AHEAD)
        self.thread = threading.Thread(target=self._pump, args=(self.proc, self.q), daemon=True)
        self.thread.start()

    def _pump(self, proc, q):
        size = self.w * self.h * 3
        while True:
            try:
                buf = proc.stdout.read(size)
            except (ValueError, OSError):                     # closed under us (a jump): stop
                buf = b''
            q.put(np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3) if len(buf) == size else None)
            if len(buf) < size:
                return

    def _read(self):
        f = self.q.get()
        if f is None:
            self.q.put(None)                                   # stays at the end for any later read
            return None
        self.next += 1
        return f

    def at(self, t):
        n = min(self.last, max(0, int(math.floor(t * self.fps + 1e-4))))
        if self.idx == n:
            return self.frame
        if n in self.recent:                                 # a step back within the frames just read: no re-seek
            return self.recent[n]
        if self.proc is None or n < self.next or n > self.next + 2 * self.fps:
            self._start(n)
        f = self.frame
        while self.next <= n:
            g = self._read()
            if g is None:                                     # ran out early (duration rounding): hold the last frame
                break
            f = g
            self.recent[self.next - 1] = g
            if len(self.recent) > max(1, min(BACK, BACK_BYTES // (self.w * self.h * 3))):
                del self.recent[min(self.recent)]
        self.frame, self.idx = f, n
        return f

    def pair(self, t):
        """the two source frames around time t and how far t is from the first to the second (frame blending); the
        second is None at a frame's own moment and at the clip's end. Read forward: the earlier one is kept"""
        x = t * self.fps
        n = min(self.last, max(0, int(math.floor(x + 1e-4))))
        w = min(1.0, max(0.0, x - n))
        if n >= self.last or w < 1e-3:
            return self.at(t), None, 0.0
        if not (self.idx == n + 1 and getattr(self, '_prev_idx', None) == n):
            a = self.at((n + 0.5) / self.fps)
            b = self.at((n + 1.5) / self.fps)
            self._prev, self._prev_idx = a, n
        return self._prev, self.frame, w

    def close(self):
        if self.proc:
            self.proc.kill()
            while True:                                        # let the reader thread finish (it may wait on a full queue)
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    if not self.thread.is_alive():
                        break
                    self.thread.join(0.01)
            self.proc.stdout.close()
            self.proc.wait()
            self.proc = None


BACK = 4                # frames read kept for a step back (motion-blur samples just before the frame shown);
BACK_BYTES = 50 << 20   # fewer of large ones: two of a 4K clip
AHEAD = 2               # decoded frames waiting per open clip (6 MB each at 1080p, 25 MB at 4K)

_local = threading.local()   # each render thread its own decoders: two threads in one clip would seek each other back
OPEN = 3                # decoders kept open per thread: each is an ffmpeg (≈ 100 MB) — a whole film has hundreds of clips


def _readers():
    d = getattr(_local, 'readers', None)
    if d is None:
        d = _local.readers = {}
    return d


def reader(path, tonemap=False):
    """the reader of a clip, most recently used last; the oldest is closed once more than OPEN are open"""
    rs = _readers()
    key = (path, tonemap)
    r = rs.pop(key, None) or VideoReader(path, tonemap=tonemap)
    rs[key] = r
    while len(rs) > OPEN:
        rs.pop(next(iter(rs))).close()
    return r


def close_all():
    rs = _readers()
    while rs:
        rs.popitem()[1].close()
