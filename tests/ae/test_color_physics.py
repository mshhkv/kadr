"""Known-answer & CPU/GPU parity tests for Kadr's DaVinci / AE color, optics & spring-follower blocks:
  1. `selective_color`: targeted hue shift without affecting warm skin tones (`Change to Color`) + `keep_only: 1` (`Leave Color`)
  2. Native iPhone HDR (`arib-std-b67` HLG, `bt2020nc`) auto-tonemapping (`tonemap: auto` vs `tonemap: false`)
  3. `unsharp_mask` with skin-noise `threshold` protection (sharpens crisp edges while leaving low-contrast noise untouched)
  4. `directional_blur` along arbitrary diagonal flight angle (`45°`)
  5. Stateless damped spring follower `follow("leader", lag, bounce, offset)` with real inertial overshoot & zero rest drift.
python tests/ae/test_color_physics.py"""
import math, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

from kadr.doc import Film, DocError
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr import media

bad = []
D = tempfile.mkdtemp(prefix='kadr_colphys_')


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


# ---- 1. `selective_color`: left half warm skin tone [215, 162, 132], right half cobalt blue blazer [38, 105, 225]
split_p = os.path.join(D, 'skin_blue.png')
arr = np.zeros((160, 280, 3), np.uint8)
arr[:, :140] = [215, 162, 132]
arr[:, 140:] = [38, 105, 225]
Image.fromarray(arr, 'RGB').save(split_p)

F_sel = Film(data={
    'film': {'size': [280, 160], 'fps': 25, 'duration': 1.0, 'root': D},
    'layers': [
        {'id': 'im', 'type': 'image', 'src': 'skin_blue.png',
         'effects': [{'type': 'selective_color', 'key': '#2669e1', 'tolerance': 0.12, 'softness': 0.08,
                      'hue_shift': -105.0, 'saturation': 1.05}]},
    ],
})
_, g_sel = cpu_gpu_match('selective_color (перекраска синего пиджака без затрагивания кожи)', F_sel, 0.2)
skin_delta = int(np.max(np.abs(g_sel[80, 60].astype(int) - np.array([215, 162, 132]))))
blazer_px = g_sel[80, 210].tolist()
ok('selective_color не трогает тон кожи (Δ ≤ 2) и перекрашивает синий предмет в изумрудно-зелёный',
   skin_delta <= 2 and blazer_px[1] > blazer_px[2] + 50,
   f'skin_px={g_sel[80, 60].tolist()} (Δ={skin_delta}), blazer_px={blazer_px}')

F_leave = Film(data={
    'film': {'size': [280, 160], 'fps': 25, 'duration': 1.0, 'root': D},
    'layers': [
        {'id': 'im', 'type': 'image', 'src': 'skin_blue.png',
         'effects': [{'type': 'selective_color', 'key': '#2669e1', 'tolerance': 0.12, 'softness': 0.08, 'keep_only': 1.0}]},
    ],
})
_, g_lv = cpu_gpu_match('selective_color keep_only: 1 (AE Leave Color)', F_leave, 0.2)
bg_chroma = int(g_lv[80, 60].max()) - int(g_lv[80, 60].min())
fg_chroma = int(g_lv[80, 210].max()) - int(g_lv[80, 210].min())
ok('selective_color с keep_only: 1 обесцвечивает невыбранные тона в ч/б, сохраняя цвет выбранного объекта',
   bg_chroma <= 3 and fg_chroma > 140, f'bg_chroma={bg_chroma}, fg_chroma={fg_chroma}')


# ---- 2. Native iPhone HLG HDR (`arib-std-b67`, `bt2020nc`) auto-tonemapping in `VideoReader`
hlg_p = os.path.join(D, 'iphone_hlg.mp4')
subprocess.run([
    'ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=#f0d2b8:s=160x120:r=25:d=0.4',
    '-vf', 'format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc',
    '-c:v', 'libx265', '-x265-params', 'colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc', hlg_p
], check=True)
pr_hlg = media.probe(hlg_p)
ok('media.probe определяет HDR-трансфер HLG (arib-std-b67)', pr_hlg.get('hdr') is True, str(pr_hlg))

hlg = lambda **kw: Film(data={'film': {'size': [160, 120], 'fps': 25, 'duration': 0.3, 'root': D}, 'layers': [{'id': 'v', 'type': 'video', 'src': 'iphone_hlg.mp4', **kw}]})
g_raw, g_def = GpuRenderer(hlg(tonemap=False)).frame_u8(0.1), GpuRenderer(hlg()).frame_u8(0.1)
ok('без tonemap кадры HDR-клипа идут как всегда — готовые фильмы не меняют цвет', np.array_equal(g_raw, g_def))
if media.can_tonemap():
    _, g_tm = cpu_gpu_match('iPhone HLG tonemap: true', hlg(tonemap=True), 0.1)
    ok('tonemap: true переводит HLG в SDR', int(g_tm[60, 80].mean()) != int(g_raw[60, 80].mean()), f'{g_tm[60, 80].tolist()} против {g_raw[60, 80].tolist()}')
else:
    try:
        hlg(tonemap=True); said_ = ''
    except DocError as e:
        said_ = str(e)
    ok('tonemap: true на ffmpeg без zscale — ошибка словами, а не молча тот же кадр', 'zscale' in said_, said_[:90])
media.close_all()


# ---- 3. `unsharp_mask` with skin-protecting `threshold` & `directional_blur` at 45°
tex_p = os.path.join(D, 'skin_edge.png')
tex = np.full((160, 240, 3), 128, np.uint8)
tex[:, :120] = np.where((np.indices((160, 120)).sum(axis=0) % 2) == 0, 130, 126)[:, :, None]
tex[:, 120:180] = 90
tex[:, 180:] = 175
Image.fromarray(tex, 'RGB').save(tex_p)

F_ush = Film(data={
    'film': {'size': [240, 160], 'fps': 25, 'duration': 1.0, 'root': D},
    'layers': [
        {'id': 't', 'type': 'image', 'src': 'skin_edge.png',
         'effects': [{'type': 'unsharp_mask', 'amount': 1.4, 'radius': 3.0, 'threshold': 0.06}]},
    ],
})
_, g_ush = cpu_gpu_match('unsharp_mask с защитой кожи threshold', F_ush, 0.2)
pore_span = int(g_ush[80, 30:90, 0].max()) - int(g_ush[80, 30:90, 0].min())
edge_peak = int(g_ush[80, 175:186, 0].max())
ok('unsharp_mask усиливает реальную грань (> 200) и не раздувает мелкий шум кожи (размах ≤ 6 с учётом ±1 дизера)',
   pore_span <= 6 and edge_peak > 200, f'pore_span={pore_span}, edge_peak={edge_peak}')

F_dblur = Film(data={
    'film': {'size': [220, 220], 'fps': 25, 'duration': 1.0, 'background': '#000000'},
    'layers': [
        {'id': 'dot', 'type': 'shape', 'shape': 'ellipse', 'anchor': 'center', 'size': [22, 22],
         'position': [110, 110], 'fill': '#ffffff',
         'effects': [{'type': 'directional_blur', 'angle': 45.0, 'length': 36.0}]},
    ],
})
_, g_db = cpu_gpu_match('directional_blur под углом 45°', F_dblur, 0.2)
ok('directional_blur размывает строго вдоль диагонали полёта 45°, не размазывая поперёк',
   g_db[130, 130, 0] > 30 and g_db[90, 130, 0] < 3,
   f'along_45={int(g_db[130, 130, 0])}, perp={int(g_db[90, 130, 0])}')


# ---- 4. Physical damped-spring follower `follow("leader", lag, bounce, offset)`
F_fol = Film(data={
    'film': {'size': [400, 200], 'fps': 50, 'duration': 1.5, 'background': '#0e131a'},
    'layers': [
        {'id': 'lead', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [40, 40], 'fill': '#3a86ff',
         'position': {0.0: [80, 100], 0.20: [280, 100], 1.5: [280, 100], 'ease': 'linear'}},
        {'id': 'sub', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [24, 24], 'fill': '#ffd166',
         'position': '=follow("lead", lag=0.12, bounce=0.55, offset=[0, 40])'},
    ],
})
_, _ = cpu_gpu_match('пружина-поводок follow()', F_fol, 0.26)
xs_sub = [F_fol.layer_ref('sub', k * 0.02).position[0] for k in range(60)]
x_mid = F_fol.layer_ref('sub', 0.15).position[0]
x_peak = max(xs_sub)
x_rest, y_rest = F_fol.layer_ref('sub', 1.40).position
ok('follow() отстаёт в разгоне, пролетает по инерции за 280 px на торможении и точно замирает в [280, 140]',
   x_mid < 205.0 and x_peak > 286.0 and abs(x_rest - 280.0) < 0.5 and abs(y_rest - 140.0) < 0.5,
   f'x(0.15)={x_mid:.1f}, max_overshoot={x_peak:.1f}, rest=({x_rest:.2f}, {y_rest:.2f})')

shutil.rmtree(D, ignore_errors=True)
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
