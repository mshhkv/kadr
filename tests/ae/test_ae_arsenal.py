"""Known-answer & orthogonality tests for Kadr's pure After Effects functional arsenal:
  1. AE Layer Styles (`light_sweep`, `rim_light`, `alpha_stroke`, `inner_shadow`, `bevel`) — physics & CPU == GPU parity
  2. AE Optics, Depth & Warp (`depth_blur`, `optics_compensation`, `bend`) + Color (`gradient_map`, `vignette`) — CPU == GPU
  3. AE Path & Edge Modifiers (`roughen_edges`, `round_corners`, `wiggle_paths`, `stroke.taper`, `type: svg` `trim`) — CPU == GPU
  4. AE Velocity / Inertia (`.vx`, `.vy`, `.vz`, `.speed` without self-recursion), `camera.target` (+ DOF autofocus),
     and exact HarfBuzz word coordinates (`word_x/y/w/h`, `word_pos`, `word_size`, `word_box` across `max_width` & `group.layout`)
  5. Dynamic speaker face-overlap check in `kadr check --avoid-faces` (`film.avoid_faces: true`).
python tests/ae/test_ae_arsenal.py"""
import json, math, os, shutil, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

from kadr.doc import Film
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr.check import run as check

bad = []
D = tempfile.mkdtemp(prefix='kadr_ae_arsenal_')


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


# ---- Helper test assets (transparent subject PNG, depth map PNG, stroke+fill SVG)
subj_p = os.path.join(D, 'subj.png')
im_s = Image.new('RGBA', (140, 140), (0, 0, 0, 0))
ImageDraw.Draw(im_s).rounded_rectangle([25, 25, 115, 115], radius=18, fill=(70, 130, 190, 255))
im_s.save(subj_p)

depth_p = os.path.join(D, 'scene.depth.png')
# Left half near (white = 230 -> ~0.90), right half far (dark = 38 -> ~0.15)
d_arr = np.zeros((180, 320), np.uint8)
d_arr[:, :160] = 230
d_arr[:, 160:] = 38
Image.fromarray(d_arr, 'L').save(depth_p)

checker_p = os.path.join(D, 'checker.png')
yy, xx = np.mgrid[0:180, 0:320]
chk = np.where(((xx // 8) + (yy // 8)) % 2 == 0, 235, 35).astype(np.uint8)
Image.fromarray(np.stack([chk, np.clip(chk * 0.8, 0, 255).astype(np.uint8), 255 - chk // 2], -1), 'RGB').save(checker_p)

svg_p = os.path.join(D, 'arrow.svg')
open(svg_p, 'w', encoding='utf-8').write(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60" width="120" height="60">'
    '<path d="M 10 30 L 95 30 M 75 12 L 98 30 L 75 48" fill="none" stroke="#ff6b35" stroke-width="6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

svg_fill_p = os.path.join(D, 'badge.svg')
open(svg_fill_p, 'w', encoding='utf-8').write(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80" width="80" height="80">'
    '<circle cx="40" cy="40" r="28" fill="#ffd166"/></svg>'
)


# ---- 1. AE Layer Styles: light_sweep, rim_light, alpha_stroke, inner_shadow, bevel
F_ls = Film(data={
    'film': {'size': [360, 200], 'fps': 25, 'duration': 1.0, 'background': '#10141c', 'root': D},
    'layers': [
        {'id': 'a', 'type': 'image', 'src': 'subj.png', 'position': [90, 100],
         'effects': [
             {'type': 'light_sweep', 'center': [70, 70], 'angle': -25, 'width': 42, 'intensity': 0.9, 'edge': 1.4},
             {'type': 'rim_light', 'angle': -35, 'width': 8, 'softness': 8, 'strength': 0.9, 'color': '#ffd166'},
             {'type': 'alpha_stroke', 'width': 6, 'color': '#ffffff', 'opacity': 1.0},
         ]},
        {'id': 'b', 'type': 'image', 'src': 'subj.png', 'position': [265, 100],
         'effects': [
             {'type': 'inner_shadow', 'blur': 12, 'offset': [0, 7], 'opacity': 0.75, 'color': '#05070a'},
             {'type': 'bevel', 'depth': 5, 'softness': 3, 'angle': -45, 'highlight': 0.65, 'shadow': 0.6},
         ]},
    ],
})
_, g_ls = cpu_gpu_match('AE Layer Styles (light_sweep + rim_light + alpha_stroke + inner_shadow + bevel)', F_ls, 0.2)
# Verify alpha_stroke drew white border just outside subj [90 - 45 - 3 = 42] while far corner stays #10141c
ok('alpha_stroke рисует чёткий контур снаружи вырезки и не пачкает пустой фон',
   g_ls[100, 42].mean() > 180 and g_ls[5, 5].max() < 35,
   f'border={g_ls[100, 42].tolist()}, bg={g_ls[5, 5].tolist()}')
# Verify inner_shadow darkened top inner rim relative to center of layer b
ok('inner_shadow + bevel затемняют внутренний край и подсвечивают фаску',
   g_ls[60, 265].mean() < g_ls[105, 265].mean(),
   f'top_inner={g_ls[60, 265].mean():.1f}, mid={g_ls[105, 265].mean():.1f}')


# ---- 2. AE Optics, Depth & Warp + Color: depth_blur, optics_compensation, bend, gradient_map, vignette
F_opt = Film(data={
    'film': {'size': [320, 180], 'fps': 25, 'duration': 1.0, 'background': '#000000', 'root': D},
    'layers': [
        {'id': 'dmap', 'type': 'image', 'src': 'scene.depth.png', 'visible': False},
        {'id': 'pic', 'type': 'image', 'src': 'checker.png',
         'effects': [
             {'type': 'depth_blur', 'map': 'dmap', 'focus': 0.90, 'radius': 14, 'gamma': 1.6},
             {'type': 'gradient_map', 'shadows': '#0c1624', 'midtones': '#2e778d', 'highlights': '#f4ebd9', 'amount': 0.55},
             {'type': 'vignette', 'amount': 0.45, 'midpoint': 0.55, 'feather': 0.45},
         ]},
    ],
})
_, g_opt = cpu_gpu_match('depth_blur + gradient_map + vignette', F_opt, 0.2)
# Left side (depth ~0.90 == focus 0.90) must retain sharp checker contrast; right side (depth ~0.15) must blur smooth
std_near = float(g_opt[50:130, 30:130].astype(float).std())
std_far = float(g_opt[50:130, 190:290].astype(float).std())
ok('depth_blur держит фокусную зону резкой и размывает задний план в боке',
   std_near > std_far * 2.0, f'std_near={std_near:.1f} vs std_far={std_far:.1f}')

F_warp = Film(data={
    'film': {'size': [320, 220], 'fps': 25, 'duration': 1.0, 'background': '#12151c', 'root': D},
    'layers': [
        {'id': 'doc', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [90, 140], 'radius': 10,
         'position': [160, 130], 'fill': '#f3efe6',
         'effects': [{'type': 'bend', 'amount': 0.65, 'angle': 0, 'radius': 140, 'shade': 0.2}]},
        {'id': 'adj', 'type': 'adjustment',
         'effects': [{'type': 'optics_compensation', 'fov': 55, 'reverse': 1.0}]},
    ],
})
_, g_warp = cpu_gpu_match('bend + optics_compensation на adjustment', F_warp, 0.2)
# Unbent top center at x=160, y=68 bends to the right (x ~ 185..205), so x=192, y=75 becomes bright paper!
ok('bend физически изгибает верх карточки вправо по дуге',
   g_warp[78, 192].mean() > 140, f'bent_px={g_warp[78, 192].tolist()}')


# ---- 3. AE Path & Edge Modifiers: roughen_edges, round_corners, wiggle_paths, stroke.taper, svg trim
F_paths = Film(data={
    'film': {'size': [360, 220], 'fps': 25, 'duration': 1.0, 'background': '#0e131a', 'root': D},
    'layers': [
        {'id': 'poly', 'type': 'shape', 'shape': 'polygon', 'points': [[30, 40], [130, 40], [130, 170], [30, 170]],
         'round_corners': 24, 'wiggle_paths': {'size': 4, 'detail': 20, 'speed': 2.0, 'seed': 3},
         'fill': '#2a6f7f', 'effects': [{'type': 'roughen_edges', 'border': 5, 'scale': 22, 'sharpness': 2.0}]},
        {'id': 'swoosh', 'type': 'shape', 'shape': 'path', 'd': 'M 160 175 C 210 55 280 55 335 165',
         'stroke': {'color': '#ffd166', 'width': 16, 'taper': [0.35, 0.75]},
         'trim': {0.0: [0, 0], 0.5: [0, 1], 'ease': 'linear'}},
        {'id': 'ico', 'type': 'svg', 'src': 'arrow.svg', 'size': [110, 55], 'position': [250, 55],
         'trim': {0.0: [0, 0], 0.6: [0, 1], 'ease': 'linear'}},
        {'id': 'ico2', 'type': 'svg', 'src': 'badge.svg', 'size': [60, 60], 'position': [250, 145],
         'trim': {0.0: [0, 0], 0.8: [0, 1], 'ease': 'linear'}},
    ],
})
_, g_p1 = cpu_gpu_match('round_corners + wiggle_paths + roughen_edges + taper + svg trim (t=0.35)', F_paths, 0.35)
_, g_p2 = cpu_gpu_match('svg trim + boiling wiggle_paths (t=0.85)', F_paths, 0.85)
# SVG arrow grows significantly more lit pixels at t=0.85 (trim=1.0) than at t=0.15 (trim=0.25)
g_p0 = GpuRenderer(F_paths).frame_u8(0.15)
lit_early = int((g_p0[20:90, 190:310, 0] > 180).sum())
lit_full = int((g_p2[20:90, 190:310, 0] > 180).sum())
ok('type: svg с trim рисует векторную иконку по ходу времени', lit_full > lit_early * 2, f'early={lit_early}, full={lit_full}')
# Tapered stroke is thick near middle of arc and narrow near tip
mid_col = int((g_p2[70:120, 248, 0] > 180).sum())
tip_col = int((g_p2[140:185, 332, 0] > 180).sum())
ok('stroke.taper сужает кончик линии относительно середины росчерка', mid_col > tip_col >= 0, f'mid_h={mid_col}, tip_h={tip_col}')


# ---- 4. Velocity (.vx, .vy, .speed), camera.target (+ autofocus DOF), and HarfBuzz word_x/y/w/h coordinates
F_expr = Film(data={
    'film': {'size': [480, 320], 'fps': 25, 'duration': 1.0, 'background': '#10141b'},
    'layers': [
        {'id': 'cam', 'type': 'camera', 'position': [0, 0, -1000], 'zoom': 1000, 'target': 'stack', 'aperture': 45},
        {'id': 'bg_far', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [160, 160], 'fill': '#2c4a63',
         'position': [120, 150], 'z': 600},
        {'id': 'stack', 'type': 'group', 'position': {0.0: [120, 160], 0.5: [360, 160], 1.0: [360, 160], 'ease': 'linear'},
         'z': 0, 'layout': {'dir': 'column', 'gap': 18}},
        {'id': 'head', 'type': 'text', 'parent': 'stack', 'font': 'Inter-Bold', 'size': 30, 'max_width': 260,
         'text': 'Важный договор мастера', 'color': '#ffffff',
         'spans': [{'match': 'договор', 'color': '#ffd166'}],
         'rotation': '=clamp(layer("stack").vx * 0.015, -12, 12)'},
        # Highlight frame positioned purely by word_pos / word_w / word_h of "договор" (ZERO hardcoded pixels!)
        {'id': 'mark', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'radius': 6,
         'position': '=layer("head").word_pos("договор")',
         'size': '=[layer("head").word_w("договор") + 14, layer("head").word_h("договор") + 10]',
         'stroke': {'color': '#ff6b35', 'width': 2}},
    ],
})
ok('формулы .vx, camera.target и word_pos/word_w/word_h собираются без ошибок и зацикливания', not F_expr.issues, str(F_expr.issues))
_, g_move = cpu_gpu_match('velocity inertia + camera.target + word_pos/word_w/word_h (в движении t=0.25)', F_expr, 0.25)
_, g_rest = cpu_gpu_match('velocity inertia + camera.target + word_pos/word_w/word_h (в покое t=0.80)', F_expr, 0.80)

# At t=0.25 stack is moving at vx = +480 px/s -> head tilts by clamp(480*0.015) = +7.2 deg; at t=0.80 vx = 0 -> rotation = 0!
vx_move = F_expr.layer_ref('stack', 0.25).vx
vx_rest = F_expr.layer_ref('stack', 0.80).vx
ok('layer("id").vx даёт точную скорость в движении и 0 после остановки',
   abs(vx_move - 480.0) < 5.0 and abs(vx_rest) < 1e-3, f'vx(0.25)={vx_move:.1f}, vx(0.80)={vx_rest:.2f}')

# At t=0.80 camera.target="stack" keeps stack centered around frame center X=240 even though stack moved to X=360!
wx, wy = F_expr.layer_ref('head', 0.80).word_pos('договор')
ww, wh = F_expr.layer_ref('head', 0.80).word_size('договор')
ok('camera.target держит уехавшую группу в центре кадра, а word_pos/word_size отдают точные экранные px слова после переноса строки',
   120 < wx < 360 and 80 < wy < 240 and ww > 40 and wh > 12,
   f'word_pos=({wx:.1f}, {wy:.1f}), word_size=({ww:.1f}, {wh:.1f})')


# ---- 5. Dynamic speaker face protection in `kadr check --avoid-faces`
# Seed synthetic face trajectory via .frame.json sidecar (person speaking with face at [130, 80, 60, 70])
vid_stub = os.path.join(D, 'talk.png')
Image.new('RGB', (320, 480), (40, 50, 60)).save(vid_stub)
# Use cached faces entry directly via check._detect_faces_cached cache file so test is 100% deterministic & instant
import hashlib
st_v = os.stat(vid_stub)
fkey = hashlib.sha1(f'{os.path.abspath(vid_stub)}|{st_v.st_mtime_ns}|{st_v.st_size}'.encode()).hexdigest()[:16]
cdir = os.path.expanduser('~/.kadr/cache')
os.makedirs(cdir, exist_ok=True)
json.dump({'w': 320, 'h': 480, 'fps': 1.0, 'step': 1, 'faces': [[120.0, 90.0, 80.0, 95.0]]},
          open(os.path.join(cdir, f'faces_{fkey}.json'), 'w', encoding='utf-8'))

F_face_bad = Film(data={
    'film': {'size': [320, 480], 'fps': 25, 'duration': 1.0, 'root': D, 'avoid_faces': True},
    'layers': [
        {'id': 'speaker', 'type': 'image', 'src': 'talk.png'},
        {'id': 'bad_card', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [160, 60],
         'position': [160, 135], 'fill': '#ffffff'},
        {'id': 'safe_card', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [160, 60],
         'position': [160, 360], 'fill': '#ffffff'},
    ],
})
iss_face = check(F_face_bad)
ok('kadr check --avoid-faces ловит плашку поверх лица и не ругается на нижнюю плашку',
   any(getattr(x, 'kind', '') == 'перекрыто лицо' and 'bad_card' in x.where for x in iss_face)
   and not any(getattr(x, 'kind', '') == 'перекрыто лицо' and 'safe_card' in x.where for x in iss_face),
   str([str(x) for x in iss_face]))

# And when a full-screen cutaway sits ABOVE the speaker, overlays on the cutaway must NOT trigger speaker face warning!
F_face_cutaway = Film(data={
    'film': {'size': [320, 480], 'fps': 25, 'duration': 1.0, 'root': D, 'avoid_faces': True},
    'layers': [
        {'id': 'speaker', 'type': 'image', 'src': 'talk.png'},
        {'id': 'broll_bg', 'type': 'solid', 'color': '#151a22'},
        {'id': 'broll_title', 'type': 'shape', 'shape': 'rect', 'anchor': 'center', 'size': [180, 60],
         'position': [160, 135], 'fill': '#ffd166'},
    ],
})
iss_cut = check(F_face_cutaway)
ok('kadr check --avoid-faces понимает, что полноэкранная перебивка скрыла спикера, и не даёт ложных тревог',
   not any(getattr(x, 'kind', '') == 'перекрыто лицо' for x in iss_cut),
   str([str(x) for x in iss_cut]))

shutil.rmtree(D, ignore_errors=True)
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
