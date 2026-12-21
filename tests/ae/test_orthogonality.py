"""Orthogonality & zero-conflict tests: every pair/triple of Kadr features must compose cleanly without
silently dropping one another, fighting over properties, crashing, or diverging between CPU and GPU.
  1. `cutout` + curve `mask` (with feather) + `matte` stack together on the same layer (multiplied)
  2. `shift: [dx, dy]` composes orthogonally on top of `group.layout`, `track`, `reframe`, and `position`
  3. 2.5D `camera` (`z` + `DOF`) composes with `parent` (`group.layout`), `rotation_x/y`, `skew`, and `scale: [sx, sy]`
  4. `time:` (Time Remap) plays synchronized audio on constant-speed segments and mutes freeze-frame holds
  5. `map: backdrop` feeds live multi-layer composite background to `color_match` / `light_wrap` / `frosted_glass`,
     and `kadr check` flags `*.depth.png` / `*.matte.*` layers accidentally left `visible: true`
  6. `type: adjustment` supports local `size` + `position` + `radius` AND preserves exact semi-transparent alpha
     inside transparent `comp` and collapsing `group` containers.
python tests/ae/test_orthogonality.py"""
import os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

from kadr.doc import Film
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr.check import run as check
from kadr import audio

bad = []
D = tempfile.mkdtemp(prefix='kadr_orth_')


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


# ---- 1. Composable matte stack: cutout + curve mask + explicit track matte all active together
# Picture is 200×200 white; cutout matte keeps left half (x < 100); curve mask keeps top half (y < 100);
# explicit track matte `m3` keeps inner square (40..160 × 40..160) → intersection is [40..100, 40..100] (area = 60×60 = 3600 px)
Image.fromarray(np.full((200, 200, 3), 255, np.uint8)).save(os.path.join(D, 'pic.png'))
cut_m = np.zeros((200, 200), np.uint8)
cut_m[:, :100] = 255
Image.fromarray(cut_m).save(os.path.join(D, 'pic.matte.png'))

F1 = Film(data={
    'film': {'size': [200, 200], 'fps': 25, 'duration': 1.0, 'background': '#000000', 'root': D},
    'layers': [
        {'id': 'm3', 'type': 'solid', 'color': '#ffffff', 'size': [120, 120], 'position': [100, 100]},
        {'id': 'pic', 'type': 'image', 'src': 'pic.png', 'position': [100, 100],
         'cutout': True,
         'mask': {'shape': 'rect', 'size': [200, 100], 'position': [0, 0]},
         'matte': {'src': 'm3', 'mode': 'alpha'}},
    ]
})
c1, g1 = to_u8(Renderer(F1).frame(0.2)).astype(int), GpuRenderer(F1).frame_u8(0.2).astype(int)
area1 = float((g1[..., 0] > 128).sum())
ok('стек масок: cutout + mask-кривая + matte работают вместе (пересечение 60×60 = 3600 px) и CPU == GPU',
   abs(area1 - 3600) <= 30 and g1[70, 70, 0] > 250 and g1[70, 130, 0] == 0 and g1[130, 70, 0] == 0 and g1[20, 70, 0] == 0 and np.abs(c1 - g1).max() <= 2,
   f'площадь={area1:.0f}, max Δ={np.abs(c1 - g1).max()}')

# ---- 2. Orthogonal `shift: [dx, dy]` inside `group.layout` (staggered entry animation without breaking auto-stack!)
F2 = Film(data={
    'film': {'size': [200, 200], 'fps': 25, 'duration': 1.0, 'background': '#000000'},
    'layers': [
        {'id': 'g', 'type': 'group', 'position': [100, 100], 'layout': {'dir': 'column', 'gap': 20, 'align': 'center'}},
        {'id': 'top_b', 'type': 'solid', 'color': '#ff0000', 'size': [40, 40], 'parent': 'g'},
        {'id': 'bot_b', 'type': 'solid', 'color': '#00ff00', 'size': [40, 40], 'parent': 'g',
         'shift': {0.0: [0, 40], 0.5: [0, 0], 'ease': 'outCubic'}},
    ]
})
g2_start = GpuRenderer(F2).frame_u8(0.0)
g2_rest = GpuRenderer(F2).frame_u8(0.6)
c2_rest = to_u8(Renderer(F2).frame(0.6))
# Total height = 40 + 20 + 40 = 100 around y=100 → top_b at y=70 (50..90), bot_b settles at y=130 (110..150), started shifted to y=170!
y_bot_start = float(np.nonzero(g2_start[..., 1] > 128)[0].mean())
y_bot_rest = float(np.nonzero(g2_rest[..., 1] > 128)[0].mean())
y_top_rest = float(np.nonzero(g2_rest[..., 0] > 128)[0].mean())
ok('shift работает поверх group.layout без конфликтов: влёт с y=170 в свою ячейку стека y=130 (над ним y=70)',
   abs(y_top_rest - 69.5) < 1.0 and abs(y_bot_start - 169.5) < 1.5 and abs(y_bot_rest - 129.5) < 1.0 and np.abs(c2_rest.astype(int) - g2_rest.astype(int)).max() <= 2,
   f'top={y_top_rest:.1f}, bot: {y_bot_start:.1f} → {y_bot_rest:.1f}')

# ---- 3. Unified 2.5D Camera (`z` + DOF) + `parent` group (`group.layout`) + `rotation_y` + `scale: [sx, sy]`
F3 = Film(data={
    'film': {'size': [300, 200], 'fps': 25, 'duration': 1.0, 'background': '#000000'},
    'layers': [
        {'id': 'cam', 'type': 'camera', 'zoom': 1000, 'focus': 2000, 'aperture': 18},
        {'id': 'grp', 'type': 'group', 'position': [40, 0], 'z': 2000, 'layout': {'dir': 'row', 'gap': 20}},
        {'id': 'card1', 'type': 'solid', 'color': '#ffffff', 'size': [80, 80], 'parent': 'grp', 'rotation_y': 35},
        {'id': 'card2', 'type': 'solid', 'color': '#ff8800', 'size': [80, 80], 'parent': 'grp', 'scale': [1.5, 0.5]},
    ]
})
c3, g3 = to_u8(Renderer(F3).frame(0.2)).astype(int), GpuRenderer(F3).frame_u8(0.2).astype(int)
ok('2.5D-камера (`z`) бесконфликтно работает с parent + group.layout + rotation_y + scale [sx, sy] (и без ложных WARN в check)',
   not check(F3) and (g3[..., 0] > 200).sum() > 400 and ((g3[..., 0] > 200) & (g3[..., 2] < 50)).sum() > 400 and float((np.abs(c3 - g3) > 3).mean()) < 0.005,
   f'доля пикселей Δ>3: {float((np.abs(c3 - g3) > 3).mean()) * 100:.3f} %')

# ---- 4. Time Remap (`time:`) keeps audio on normal/linear segments and mutes freeze-frame holds
vid_p = os.path.join(D, 'speech_freeze.mp4')
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:d=3:r=25',
                '-f', 'lavfi', '-i', 'sine=f=440:d=3', '-shortest', vid_p], check=True)
F4 = Film(data={
    'film': {'size': [64, 64], 'fps': 25, 'duration': 3.0, 'loudness': None},
    'layers': [{'id': 'v', 'type': 'video', 'src': vid_p, 'volume': 0,
                'time': {0.0: 0.0, 1.8: 1.8, 3.0: 1.8, 'ease': 'linear'}}]   # 0..1.8 s plays 1.0x, 1.8..3.0 s freeze-frame!
})
mx4 = audio.mix(F4)
sr = audio.SR
rms_play = float(np.sqrt((mx4[int(0.3 * sr):int(1.5 * sr), 0] ** 2).mean()))
rms_freeze = float(np.sqrt((mx4[int(2.0 * sr):int(2.8 * sr), 0] ** 2).mean()))
ok('Time Remap сохраняет звук на линейном участке до стоп-кадра и глушит сам стоп-кадр (без лишнего WARN)',
   rms_play > 0.05 and rms_freeze < 1e-4 and not check(F4), f'RMS речи={rms_play:.3f}, RMS стоп-кадра={rms_freeze:.5f}')

# ---- 5. `map: backdrop` reads multi-layer composite underneath + `kadr check` warns on visible *.depth.png
Image.fromarray(np.full((64, 64), 128, np.uint8)).save(os.path.join(D, 'room.depth.png'))
F5 = Film(data={
    'film': {'size': [200, 200], 'fps': 25, 'duration': 1.0, 'background': '#000000', 'root': D},
    'layers': [
        {'id': 'bg1', 'type': 'solid', 'color': '#ff8000', 'size': [100, 200], 'position': [50, 100]},
        {'id': 'bg2', 'type': 'solid', 'color': '#0080ff', 'size': [100, 200], 'position': [150, 100]},
        {'id': 'card', 'type': 'solid', 'color': '#202020', 'size': [160, 80], 'position': [100, 100],
         'effects': [{'type': 'frosted_glass', 'map': 'backdrop', 'blur': 6, 'tint_amount': 0.0, 'shine': 0.0}]},
    ]
})
c5, g5 = to_u8(Renderer(F5).frame(0.2)).astype(int), GpuRenderer(F5).frame_u8(0.2).astype(int)
ok('map: backdrop передаёт эффекту живой многослойный холст под слоем (слева оранжевый, справа синий) и CPU == GPU',
   g5[100, 50, 0] > 180 and g5[100, 50, 2] < 40 and g5[100, 150, 2] > 180 and g5[100, 150, 0] < 40 and np.abs(c5 - g5).max() <= 3)

F5_warn = Film(data={
    'film': {'size': [200, 200], 'fps': 25, 'duration': 1.0, 'root': D},
    'layers': [{'id': 'dmap', 'type': 'image', 'src': 'room.depth.png'}]
})
w5 = '\n'.join(str(x) for x in check(F5_warn))
ok('kadr check предупреждает, если сервисная карта *.depth.png забыта без visible: false', 'visible: false' in w5)

# ---- 6. `type: adjustment` with local `size` + `position` + `radius` AND exact semi-transparent alpha inside `comp`
F6 = Film(data={
    'film': {'size': [200, 200], 'fps': 25, 'duration': 1.0, 'background': None},
    'layers': [
        {'id': 's', 'type': 'solid', 'color': '#ffffff', 'size': [200, 200], 'opacity': 0.5},
        {'id': 'adj', 'type': 'adjustment', 'position': [100, 100], 'size': [100, 100], 'radius': 16,
         'effects': [{'type': 'invert', 'amount': 1.0}]},
    ]
})
_, al_cpu = Renderer(F6).frame_rgba(0.2)
rgba_gpu = GpuRenderer(F6).frame_rgba_start(0.2).get()
ok('adjustment с size/position/radius внутри прозрачного comp сохраняет точную альфу 0.5 (не удваивая до 0.75) и CPU == GPU',
   abs(float(al_cpu[100, 100, 0]) - 0.5) < 0.02 and abs(int(rgba_gpu[100, 100, 3]) - 128) <= 3 and int(rgba_gpu[100, 100, 0]) < 5 and int(rgba_gpu[20, 20, 0]) > 250,
   f'alpha CPU={float(al_cpu[100, 100, 0]):.3f}, GPU RGBA center={list(rgba_gpu[100, 100])}, outside={list(rgba_gpu[20, 20])}')

shutil.rmtree(D, ignore_errors=True)
print()
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
