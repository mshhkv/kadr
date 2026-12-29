"""Known-answer & CPU/GPU parity tests for Kadr's 6 NLE, Sensor & AE 2.0 blocks:
  1. `kadr inspect`: scene palette + saturated accent + WCAG contrast, LUFS, and consonant-safe RMS speech pauses
  2. Native speech cutting `segments:` + `words_of:` auto word-timestamp remapping + 12 ms de-click crossfade + `cutout` sync
  3. AE Text Animator 2.0 (`by: lines`, `clip_lines: true`, `rotation`, `skew`, `tracking`)
  4. AE Trace Path (`layer("curve").path_pos(u)` & `path_angle(u)` riding a Bezier `trim` tip)
  5. `page_turn` (`CC Page Turn`), `god_rays` (`CC Radial Fast Blur`), `conic` gradient, and `stroke.align: inside | outside`
  6. Art-director `kadr check --pacing`: dead-static (> 6.5 s) detector, micro-text (< 24 px @ 1080p), and text clutter (≥ 5 texts).
python tests/ae/test_nle_sensors.py"""
import json, math, os, shutil, subprocess, sys, tempfile, wave
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

from kadr.doc import Film
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr.check import run as check
from kadr import audio, inspect_media

bad = []
D = tempfile.mkdtemp(prefix='kadr_nle_')


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


def cpu_gpu_match(what, film, t=0.25, tol=2):
    c = to_u8(Renderer(film).frame(t))
    g = GpuRenderer(film).frame_u8(t)
    diff = int(np.max(np.abs(c.astype(int) - g.astype(int))))
    ok(f'{what} совпадает на CPU и GPU', diff <= tol, f'max Δ = {diff}')
    return c, g


# ---- Build a 3.0s test clip with distinct colours per second (0..1s RED, 1..2s BLUE [bad take], 2..3s GREEN)
# and speech bursts at 0.10..0.85s and 2.10..2.85s with real silence in between!
sr = 48000
t_aud = np.arange(sr * 3, dtype=np.float64) / sr
sig = np.zeros_like(t_aud)
m1 = (t_aud >= 0.10) & (t_aud <= 0.85)
m_bad = (t_aud >= 1.25) & (t_aud <= 1.65)
m2 = (t_aud >= 2.10) & (t_aud <= 2.85)
sig[m1] = 0.25 * np.sin(2 * np.pi * 220.0 * t_aud[m1])
sig[m_bad] = 0.25 * np.sin(2 * np.pi * 330.0 * t_aud[m_bad])
sig[m2] = 0.25 * np.sin(2 * np.pi * 440.0 * t_aud[m2])

wav_p = os.path.join(D, 'raw.wav')
with wave.open(wav_p, 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(np.clip(np.round(sig * 32767), -32767, 32767).astype(np.int16).tobytes())

vid_p = os.path.join(D, 'raw.mp4')
matte_p = os.path.join(D, 'raw.matte.mp4')
# Encode 3s 25fps video: 0..1s warm terracotta (#d45a2a), 1..2s blue (#2050d0), 2..3s forest teal (#1f7a68)
subprocess.run([
    'ffmpeg', '-y', '-v', 'error',
    '-f', 'lavfi', '-i', 'color=c=#d45a2a:s=320x240:r=25:d=1.0',
    '-f', 'lavfi', '-i', 'color=c=#2050d0:s=320x240:r=25:d=1.0',
    '-f', 'lavfi', '-i', 'color=c=#1f7a68:s=320x240:r=25:d=1.0',
    '-i', wav_p,
    '-filter_complex', '[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]',
    '-map', '[v]', '-map', '3:a', '-c:v', 'libx264', '-crf', '16', '-c:a', 'aac', vid_p
], check=True)
subprocess.run([
    'ffmpeg', '-y', '-v', 'error',
    '-f', 'lavfi', '-i', 'color=c=white:s=320x240:r=25:d=3.0,format=gray',
    '-c:v', 'libx264', '-crf', '16', matte_p
], check=True)

words_p = os.path.join(D, 'raw_words.json')
json.dump({'words': [
    {'word': 'старт', 'start': 0.12, 'end': 0.82},
    {'word': 'оговорка', 'start': 1.26, 'end': 1.64},
    {'word': 'финал', 'start': 2.12, 'end': 2.82},
]}, open(words_p, 'w', encoding='utf-8'), ensure_ascii=False)


# ---- 1. `kadr inspect` sensor passport
rep = inspect_media.inspect_file(vid_p, words_path=words_p, min_pause=0.18)
ok('kadr inspect извлекает палитру сцены, живой акцент и громкость LUFS',
   len(rep['palette']) >= 2 and rep['accent'] is not None and rep['audio']['lufs'] is not None,
   f"accent={rep['accent']}, lufs={rep['audio']}")
ok('kadr inspect находит реальные паузы тишины между словами с защитой согласных',
   any(0.84 <= p['start'] <= 0.92 and 1.15 <= p['end'] <= 1.25 and p['after'] == 'старт' for p in rep['pauses']),
   str(rep['pauses']))


# ---- 2. `segments:` + `words_of:` + `speed:` + 12ms audio crossfade + `cutout: true`
# Cut out the middle 1.0..2.0s blue bad-take ("оговорка") and play [0.0..1.0] + [2.0..3.0] at speed 1.25 -> duration 1.60s!
F_seg = Film(data={
    'film': {'size': [320, 240], 'fps': 25, 'words': 'raw_words.json', 'words_of': 'talk', 'root': D},
    'layers': [
        {'id': 'talk', 'type': 'video', 'src': 'raw.mp4', 'speed': 1.25,
         'segments': [[0.0, 1.0], [2.0, 3.0]], 'role': 'voice', 'loudness': -16, 'cutout': True},
        {'id': 'tag', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [60, 60],
         'position': [160, 120], 'in': 'word:финал', 'fill': '#ffffff'},
    ],
})
# Check duration = (1.0 + 1.0) / 1.25 = 1.60s, "оговорка" dropped, "финал" mapped from 2.12s -> (1.0 + 0.12)/1.25 = 0.896s!
kept_words = [w[0] for w in F_seg.words]
t_final = F_seg.time('word:финал')
ok('segments + words_of выкидывает вырезанную оговорку и точно пересчитывает таймкод word:финал',
   kept_words == ['старт', 'финал'] and abs(F_seg.duration - 1.60) < 0.02 and abs(t_final - 0.896) < 0.02,
   f'words={kept_words}, dur={F_seg.duration:.3f}, word:финал={t_final:.3f}')

# At t=0.30 (inside seg 1 -> terracotta red dominant); at t=1.10 (inside seg 2 -> teal green dominant + white tag at word:финал)
_, g_s1 = cpu_gpu_match('video segments + cutout (сегмент 1)', F_seg, 0.30)
_, g_s2 = cpu_gpu_match('video segments + cutout (сегмент 2 после склейки)', F_seg, 1.10)
ok('видео-сегменты переключают кадр с первого дубля на третий, минуя вырезанный синий дубль',
   g_s1[30, 30, 0] > 150 and g_s2[30, 30, 1] > g_s2[30, 30, 0] and g_s2[120, 160].mean() > 240,
   f'seg1_px={g_s1[30, 30].tolist()}, seg2_px={g_s2[30, 30].tolist()}')

mix_pcm = audio.mix(F_seg)
join_i = int(round(0.80 * audio.SR))
max_step = float(np.max(np.abs(np.diff(mix_pcm[join_i - 600:join_i + 600, 0]))))
ok('звук на стыке segments сшивается 12-мс кроссфейдом без щелчка и точно совпадает по длине',
   abs(len(mix_pcm) - int(round(1.60 * audio.SR))) <= 2 and max_step < 0.15,
   f'samples={len(mix_pcm)}, max_step_at_join={max_step:.4f}')


# ---- 3. AE Text Animator 2.0 (`by: lines`, `clip_lines: true`, `rotation`, `skew`, `tracking`)
F_txt = Film(data={
    'film': {'size': [420, 260], 'fps': 25, 'duration': 1.0, 'background': '#0e131a'},
    'layers': [
        {'id': 'hl', 'type': 'text', 'font': 'Inter-Bold', 'size': 40, 'max_width': 340,
         'position': [210, 130], 'color': '#f4efe6',
         'text': 'Первая строка\nВторая строка',
         'spans': [{'match': 'Вторая', 'color': '#ff6b35'}],
         'animate': {
             'by': 'lines', 'at': 0.0, 'stagger': 0.25, 'dur': 0.40, 'ease': 'outCubic',
             'clip_lines': True,
             'from': {'y': 52, 'rotation': 4, 'skew': -6, 'tracking': 6, 'opacity': 1.0},
         }},
    ],
})
_, g_t0 = cpu_gpu_match('AE Text Animator 2.0 (by: lines + clip_lines + rotation + skew + tracking, t=0.02)', F_txt, 0.02)
_, g_t1 = cpu_gpu_match('AE Text Animator 2.0 (в покое t=0.85)', F_txt, 0.85)
# At t=0.02 both lines are shifted down by +52 px -> clip_lines: true clips them inside their line boxes, so far fewer lit pixels than at rest!
lit_clipped = int((g_t0.max(axis=-1) > 40).sum())
lit_rest = int((g_t1.max(axis=-1) > 40).sum())
ok('clip_lines: true реально обрезает выезжающие снизу строки по их собственным полосам',
   lit_clipped < lit_rest * 0.45 and lit_rest > 800, f'lit_t0.02={lit_clipped}, lit_rest={lit_rest}')


# ---- 4. AE Trace Path (`path_pos`, `path_angle`)
F_trace = Film(data={
    'film': {'size': [360, 220], 'fps': 25, 'duration': 1.0, 'background': '#10151d'},
    'layers': [
        {'id': 'route', 'type': 'shape', 'shape': 'path', 'd': 'M 40 170 C 120 40 240 40 320 170',
         'stroke': {'color': '#3a86ff', 'width': 5, 'taper': [0.2, 0.6]},
         'trim': {0.0: [0, 0.05], 1.0: [0, 1.0], 'ease': 'linear'}},
        {'id': 'tip', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [22, 10], 'radius': 3, 'fill': '#ffd166',
         'position': '=layer("route").path_pos(layer("route").trim[1])',
         'rotation': '=layer("route").path_angle(layer("route").trim[1])'},
    ],
})
_, g_tr = cpu_gpu_match('Trace Path (path_pos + path_angle на кончике trim)', F_trace, 0.35)
px_mid, py_mid = F_trace.layer_ref('route', 0.50).path_pos(0.5)
ang_mid = F_trace.layer_ref('route', 0.50).path_angle(0.5)
# Symmetric arch M 40 170 C 120 40 240 40 320 170 has apex at X=180, Y=72.5, horizontal tangent angle ~ 0 deg!
ok('path_pos(0.5) и path_angle(0.5) точно попадают в вершину симметричной дуги Безье',
   abs(px_mid - 180.0) < 2.0 and abs(py_mid - 72.5) < 2.5 and abs(ang_mid) < 2.0,
   f'pos=({px_mid:.1f}, {py_mid:.1f}), angle={ang_mid:.2f}°')


# ---- 5. `page_turn`, `god_rays`, `conic` gradient & `stroke.align: inside | outside`
F_phys = Film(data={
    'film': {'size': [380, 240], 'fps': 25, 'duration': 1.0, 'background': '#0c1017'},
    'layers': [
        {'id': 'cg', 'type': 'gradient', 'kind': 'conic', 'size': [110, 110], 'position': [75, 120], 'angle': 0,
         'stops': [[0.0, '#ff6b35'], [0.5, '#2ec4b6'], [1.0, '#ff6b35']]},
        {'id': 'box_in', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [70, 70], 'position': [190, 70],
         'fill': '#1b263b', 'stroke': {'color': '#ffd166', 'width': 10, 'align': 'inside'}},
        {'id': 'box_out', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [70, 70], 'position': [190, 175],
         'fill': '#1b263b', 'stroke': {'color': '#ff6b35', 'width': 10, 'align': 'outside'}},
        {'id': 'sheet', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [100, 140], 'position': [310, 120],
         'fill': '#3a86ff',
         'effects': [
             {'type': 'page_turn', 'fold': [62, 95], 'angle': 45, 'radius': 24, 'back_color': '#f5ebd6', 'shadow': 0.45},
             {'type': 'god_rays', 'center': [50, 70], 'length': 0.45, 'threshold': 0.45, 'exposure': 0.65, 'color': '#ffd166'},
         ]},
    ],
})
_, g_ph = cpu_gpu_match('page_turn + god_rays + conic gradient + stroke.align (inside/outside)', F_phys, 0.25)
# Verify stroke.align='inside' stays strictly inside [190-35 .. 190+35] = [155..225]: pixel x=151, y=70 is dark background!
# While stroke.align='outside' extends outside [155..225]: pixel x=150, y=175 is bright orange stroke!
ok('stroke.align: inside не вылезает за край фигуры, а outside ложится строго снаружи края',
   g_ph[70, 150, 0] < 35 and g_ph[175, 150, 0] > 200,
   f'outside_of_inside_box={g_ph[70, 150].tolist()}, outside_of_outside_box={g_ph[175, 150].tolist()}')
# Verify page_turn peeled bottom-right corner of sheet [310+50=360, 120+70=190] away and drew warm cream back_color flap inside!
ok('page_turn сгибает угол документа, убирая угол и рисуя оборотную сторону бумаги',
   g_ph[186, 356, 2] < 60 and (g_ph[100:170, 270:345, 0] > 180).any(),
   f'peeled_corner={g_ph[186, 356].tolist()}')


# ---- 6. Art-director `kadr check --pacing` (dead static > 6.5s, micro-text < 24px @ 1080p, clutter >= 5 texts)
F_lazy = Film(data={
    'film': {'size': [1080, 1920], 'fps': 25, 'duration': 9.0, 'background': '#141820', 'safe': 'reels'},
    'layers': [
        {'id': 'bg', 'type': 'solid', 'color': '#1a2230'},
        {'id': 'tiny', 'type': 'text', 'text': 'микроподпись', 'size': 16, 'position': [540, 400], 'color': '#ffffff'},
    ] + [
        {'id': f'cl_{k}', 'type': 'text', 'text': f'Строка {k}', 'size': 42, 'position': [540, 520 + k * 75],
         'in': 0.0, 'out': 1.2, 'color': '#ffffff'}
        for k in range(5)
    ],
})
iss_lazy = check(F_lazy)
kinds_lazy = {getattr(x, 'kind', '') for x in iss_lazy}
ok('kadr check --safe reels / --pacing ловит мёртвую статику > 6.5 с, микро-текст < 24 px и перегруз ≥ 5 титрами',
   {'статика', 'мелкий текст', 'перегруз текста'}.issubset(kinds_lazy),
   str([str(x) for x in iss_lazy]))

shutil.rmtree(D, ignore_errors=True)
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
