"""Known answers for variable-rate footage (phones, screen recordings, clips exported with a 120 fps header over frames
1/30 s apart): the reader hands out frame n at n/fps of the clip's average rate — no duplicates, no frame late after a
seek. Before media.cfr a 120/30 clip played at a quarter of its speed, each frame four times.
python tests/ae/test_vfr.py"""
import os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from kadr.media import VideoReader, probe

bad = []
with tempfile.TemporaryDirectory() as d:
    src = os.path.join(d, 'vfr.mp4')
    # 30 frames a second on a 1/120 clock, every fifth frame a quarter-frame late: declared 120 fps, average 30
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=128x72:r=30:d=3', '-vf',
                    "settb=1/120,setpts='N*4+if(eq(mod(N\\,5)\\,2)\\,1\\,0)'", '-fps_mode', 'passthrough',
                    '-enc_time_base', '1/120', '-c:v', 'libx264', '-crf', '10', '-bf', '0', src], check=True)
    declared = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate',
                                        '-of', 'csv=p=0', src]).decode().strip()
    print(('OK  ' if declared == '120/1' and abs(probe(src)['fps'] - 30) < 1e-6 else 'FAIL') + f' клип с переменной частотой: заявлено {declared}, в среднем {probe(src)["fps"]:.2f}')
    frames = np.frombuffer(subprocess.check_output(['ffmpeg', '-v', 'error', '-i', src, '-fps_mode', 'passthrough', '-f', 'rawvideo',
                                                    '-pix_fmt', 'rgb24', '-']), np.uint8).reshape(-1, 72, 128, 3).astype(int)
    for start in (0, 31, 62):                                  # from the beginning and after two seeks
        r = VideoReader(src)
        off = [int(np.argmin([np.abs(r.at(k / 30 + 0.004).astype(int) - f).mean() for f in frames])) - k for k in range(start, start + 20)]
        ok = not any(off)
        print(('OK  ' if ok else 'FAIL') + f' кадры с {start}-го идут по одному на 1/30 с' + ('' if ok else f': сдвиги {off}'))
        if not ok:
            bad.append(start)
print('ВСЁ СХОДИТСЯ' if not bad else 'НЕ СХОДИТСЯ')
sys.exit(1 if bad else 0)
