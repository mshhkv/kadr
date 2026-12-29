"""Known answers for reading footage: after a jump to any frame the reader gives exactly that frame and the ones after it —
clips with and without sound, several frame rates, a coarse (millisecond) time base.
python tests/ae/test_reader.py"""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from kadr import media

D, bad = tempfile.mkdtemp(), []
PX = 64 * 64 * 3


def clip(i, fps, sound, extra):
    f = os.path.join(D, f'{i}.mp4')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f"nullsrc=s=64x64:r={fps}:d=5,geq=lum='16+mod(N,55)*4':cb=128:cr=128"]
    cmd += ['-f', 'lavfi', '-i', 'sine=r=48000:d=5', '-c:a', 'aac'] if sound else []
    subprocess.run([*cmd, '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-crf', '4', *extra, f], check=True)
    return f


i = 0
for fps in ('24', '25', '24000/1001', '30', '30000/1001', '50', '60'):
    for sound in (False, True):
        for extra in ((), ('-bf', '0'), ('-video_track_timescale', '1000')):
            i += 1
            f = clip(i, fps, sound, extra)
            rate = media.probe(f)['fps']
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-an', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
            want = [raw[k * PX + PX // 2] for k in range(len(raw) // PX)]
            wrong = []
            for s in (0, 1, 2, 7, 50, 51, 99, 100):
                r = media.VideoReader(f)
                wrong += [(s, n) for n in range(s, s + 10) if abs(int(r.at(n / rate + 1e-5).reshape(-1)[PX // 2]) - want[n]) > 2]
                r.close()
            what = f'{fps} к/с, {"со звуком" if sound else "без звука"} {" ".join(extra)}'
            print(f'{"OK  " if not wrong else "FAIL"} {what}' + (f': (прыжок, кадр) {wrong[:4]}' if wrong else ''))
            if wrong:
                bad.append(what)
print('СХОДИТСЯ' if not bad else f'НЕ СХОДИТСЯ: {len(bad)}')
sys.exit(1 if bad else 0)
