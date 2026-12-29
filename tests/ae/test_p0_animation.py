"""Known-answer suite for P0 character animation upgrades:
1. Puppet mesh vertex motion blur (stationary outer frame + fast single limb, sharp face, CPU vs GPU match, hold cuts).
2. Puppet 2-bone IK & world contact hold (1080p <= 2 px accuracy at 5.8 s and 51.45 s, +100 px target shift without
   rewriting keys, parent transforms, non-flipping elbow, angle limits, smooth manual/IK blend, unreachable warning).
3. Unified contact events (`film.events`: manual & sub-frame swept trajectory collision, pose + camera impulse + cracks
   + SFX peak_at shifting together by 6 frames at 39.70 s, and `kadr check` distinguishing impact window from stray jerks).
python tests/ae/test_p0_animation.py"""
import math, os, sys, tempfile, wave
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from kadr.doc import Film, DocError
from kadr.render import Renderer, to_u8, layer_point_world
from kadr.gpu import GpuRenderer
from kadr import check as ck
from kadr import audio as aud

bad = []
D = tempfile.mkdtemp()


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


# ---- Build a crisp 2D character sprite with distinct colored markers on face (cyan) and fingertip (lime)
CHAR_PNG = os.path.join(D, 'char_arm.png')
cw, ch = 520, 620
im = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
dr = ImageDraw.Draw(im)
# Torso + head
dr.rounded_rectangle([130, 190, 270, 520], radius=36, fill=(40, 70, 120, 255))
dr.ellipse([155, 60, 245, 175], fill=(235, 190, 160, 255))
# High-contrast face detail (eyes + cyan nose dot) to prove face stays razor-sharp under arm motion blur
dr.rectangle([176, 102, 186, 112], fill=(15, 20, 30, 255))
dr.rectangle([214, 102, 224, 112], fill=(15, 20, 30, 255))
dr.ellipse([195, 120, 205, 130], fill=(0, 240, 255, 255))
# Right arm extending out with a slight natural downward elbow bend:
# shoulder=(250, 230), elbow=(345, 265), wrist=(435, 235), fingertip=(472, 235)
dr.line([(250, 230), (345, 265)], fill=(40, 70, 120, 255), width=38)
dr.ellipse([326, 246, 364, 284], fill=(40, 70, 120, 255))
dr.line([(345, 265), (440, 235)], fill=(235, 190, 160, 255), width=30)
dr.ellipse([424, 218, 484, 252], fill=(235, 190, 160, 255))
# Bright lime disc right at fingertip (472, 235), radius 9 px
dr.ellipse([463, 226, 481, 244], fill=(40, 255, 60, 255))
im.save(CHAR_PNG)

BASE_PINS = {
    'head': {'at': [200, 115]},
    'hip_l': {'at': [160, 480]},
    'hip_r': {'at': [240, 480]},
    'shoulder': {'at': [250, 230]},
    'elbow': {'at': [345, 265]},
    'wrist': {'at': [435, 235]},
}


# ==============================================================================
# 1. PUPPET VERTEX MOTION BLUR (stationary frame, fast hand, sharp face, CPU=GPU)
# ==============================================================================
def make_mb_film(mb_on, hold_cut=False):
    pins = {k: dict(v) for k, v in BASE_PINS.items()}
    if hold_cut:
        pins['wrist'] = {'at': [435, 235], 'to': {0.0: [435, 235], 0.50: [410, 110], 'ease': 'hold'}}
    else:
        # Fast smooth swing across t = 0.50 s (~1400 px/s at the hand, while layer position/scale/rotation stay still)
        pins['wrist'] = {'at': [435, 235], 'to': {0.35: [435, 340], 0.65: [415, 110], 'ease': 'linear'}}
        pins['elbow'] = {'at': [345, 265], 'to': {0.35: [345, 300], 0.65: [340, 195], 'ease': 'linear'}}
    return Film(data={
        'film': {'size': [640, 640], 'fps': 30, 'duration': 1.0, 'background': '#101216', 'motion_blur': mb_on},
        'layers': [{'id': 'hero', 'type': 'puppet', 'src': CHAR_PNG, 'position': [320, 320], 'mesh': 10, 'pins': pins}],
    })


f_sharp = make_mb_film(False)
f_blur = make_mb_film(True)
R_sharp = Renderer(f_sharp)
R_blur, G_blur = Renderer(f_blur), GpuRenderer(f_blur)

n_samp, _ = R_blur.mb_samples(f_blur.layers[0], 0.50)
ok('motion blur: у неподвижного слоя puppet быстрый взмах кисти включает субкадровые выборки',
   n_samp >= 6, f'выборок затвора: {n_samp}')

fr_sharp = to_u8(R_sharp.frame(0.50)).astype(int)
fr_cpu = to_u8(R_blur.frame(0.50)).astype(int)
fr_gpu = G_blur.frame_u8(0.50).astype(int)

# Face box in frame px: layer centre (320, 320), image (520, 620) => origin (60, 10); face (155..245, 60..175) => frame (215..305, 70..185)
face_diff = int(np.abs(fr_cpu[70:185, 215:305] - fr_sharp[70:185, 215:305]).max())
face_mean = float(np.abs(fr_cpu[70:185, 215:305] - fr_sharp[70:185, 215:305]).mean())
hand_diff = int(np.abs(fr_cpu[:, 400:] - fr_sharp[:, 400:]).max())
lime_sharp = int(((fr_sharp[..., 1] > 180) & (fr_sharp[..., 0] < 100) & (fr_sharp[..., 2] < 100)).sum())
lime_blur_spread = int(((fr_cpu[..., 1] > 32) & (fr_cpu[..., 1] > fr_cpu[..., 0] + 15) & (fr_cpu[..., 1] > fr_cpu[..., 2] + 15)).sum())
cpu_gpu_diff = int(np.abs(fr_cpu - fr_gpu).max())

ok('motion blur: быстрая кисть размывается вдоль дуги, а неподвижное лицо остаётся резким',
   hand_diff > 100 and lime_blur_spread > int(lime_sharp * 1.6) and face_diff <= 5 and face_mean < 0.15,
   f'разница на руке {hand_diff}/255 (след маркера {lime_sharp} → {lime_blur_spread} px), на лице ср. {face_mean:.3f}/255 (макс {face_diff}/255)')
ok('motion blur: CPU и GPU рисуют субкадровую деформацию сетки puppet одинаково',
   cpu_gpu_diff <= 4, f'наибольшая разница CPU vs GPU: {cpu_gpu_diff} из 255')

f_cut = make_mb_film(True, hold_cut=True)
n_cut, _ = Renderer(f_cut).mb_samples(f_cut.layers[0], 0.50)
ok('motion blur: мгновенная склейка позы (ease: hold) не размазывается', n_cut == 1, f'выборок на склейке: {n_cut}')


# ==============================================================================
# 2. TWO-BONE IK & CONTACT HOLD AT 1080p (5.8 s & 51.45 s, +100 px shift, limits)
# ==============================================================================
def make_ik_reel(btn_shift_x=0.0, extra_unreachable=False):
    pins = {k: dict(v) for k, v in BASE_PINS.items()}
    # Manual gesture outside contact hold intervals
    pins['wrist'] = {'at': [435, 235], 'move': '=[0, 28 * sin(t * 2.0)]'}
    btn_x = (20.0 + btn_shift_x) if not extra_unreachable else 360.0
    return Film(data={
        'film': {'size': [1080, 1920], 'fps': 30, 'duration': 53.0, 'background': '#0e1318'},
        'layers': [
            # Parented & rotated panel carrying the button (tests full parent transform chain!)
            {'id': 'panel', 'type': 'group', 'position': [560, 1020], 'anchor': [560, 1020], 'scale': 1.1, 'rotation': 8},
            {'id': 'btn', 'type': 'shape', 'parent': 'panel', 'shape': 'ellipse', 'size': [84, 84], 'anchor': 'center',
             'position': [560 + btn_x, 945], 'fill': '#ff3b30'},
            {'id': 'hero', 'type': 'puppet', 'src': CHAR_PNG, 'position': [470, 1100], 'scale': 1.15, 'mesh': 10,
             'pins': pins,
             'ik': {
                 'arm_r': {
                     'pins': ['shoulder', 'elbow', 'wrist'],
                     'tip': [472, 235],
                     'bend': 'cw',
                     'limits': {'shoulder': [-115, 95], 'elbow': [-145, 35]},
                     'target': {'layer': 'btn'},
                     'blend': 0.22,
                     'hold': [[5.60, 6.00], [51.25, 51.65]],
                 }
             }},
        ],
    })


def measure_tip_screen_px(renderer, t):
    fr = renderer.frame_u8(t) if hasattr(renderer, 'frame_u8') else to_u8(renderer.frame(t))
    # Bright lime marker at fingertip (R < 95, G > 185, B < 110)
    mask = (fr[..., 1].astype(int) > 185) & (fr[..., 0].astype(int) < 95) & (fr[..., 2].astype(int) < 110)
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())), int(mask.sum())


f_ik0 = make_ik_reel(0.0)
G_ik0, R_ik0 = GpuRenderer(f_ik0), Renderer(f_ik0)
btn0 = f_ik0._by_id['btn']

errs_0 = []
for t_test in (5.80, 51.45):
    want = layer_point_world(f_ik0, btn0, t_test)
    got_gpu, area_g = measure_tip_screen_px(G_ik0, t_test)
    got_cpu, _ = measure_tip_screen_px(R_ik0, t_test)
    errs_0.append((t_test, math.dist(got_gpu, want), math.dist(got_cpu, want), area_g))

ok('IK 1080p: на 5,8 с и 51,45 с кончик пальца держит кнопку (с учётом parent/scale/rotation) точнее 2 px',
   all(eg <= 2.0 and ec <= 2.0 and ar > 40 for _, eg, ec, ar in errs_0),
   '; '.join(f't={tt:.2f}с: GPU {eg:.2f} px, CPU {ec:.2f} px' for tt, eg, ec, _ in errs_0))

# Shift button by +100 px within reach WITHOUT rewriting any puppet keys
f_ik100 = make_ik_reel(100.0)
G_ik100 = GpuRenderer(f_ik100)
btn100 = f_ik100._by_id['btn']
errs_100 = []
for t_test in (5.80, 51.45):
    want = layer_point_world(f_ik100, btn100, t_test)
    got_gpu, _ = measure_tip_screen_px(G_ik100, t_test)
    errs_100.append((t_test, math.dist(got_gpu, want)))

ok('IK 1080p: кнопка сдвинута на +100 px без правки ключей — палец следует за ней с ошибкой ≤ 2 px',
   all(eg <= 2.0 for _, eg in errs_100),
   '; '.join(f't={tt:.2f}с: ошибка {eg:.2f} px' for tt, eg in errs_100))

# Sweep target across 90 positions to verify zero elbow side flip & exact bone lengths
from kadr import puppet as pp
f_sweep = Film(data={
    'film': {'size': [1080, 1920], 'fps': 30, 'duration': 3.0, 'background': '#000000'},
    'layers': [
        {'id': 'goal', 'type': 'shape', 'shape': 'ellipse', 'size': [20, 20], 'anchor': 'center',
         'position': '=[615 + 45 * cos(t * 2.1), 1020 + 85 * sin(t * 2.1)]', 'fill': '#ffffff'},
        {'id': 'hero', 'type': 'puppet', 'src': CHAR_PNG, 'position': [470, 1100], 'mesh': 10,
         'pins': BASE_PINS,
         'ik': {'arm': {'pins': ['shoulder', 'elbow', 'wrist'], 'tip': [472, 235], 'bend': 'cw', 'target': 'goal'}}},
    ],
})
L_sw = f_sweep._by_id['hero']
ch_sw = L_sw['ik'][0]
signs, max_len_err, max_elbow_step, prev_E = [], 0.0, 0.0, None
for k_i in range(91):
    ts = 3.0 * k_i / 90
    pts = pp.targets(L_sw, ts, f_sweep)
    S, E, Fp = pts[ch_sw['root']], pts[ch_sw['mid']], pts[ch_sw['tip']]
    cr = (Fp[0] - S[0]) * (E[1] - S[1]) - (Fp[1] - S[1]) * (E[0] - S[0])
    if abs(cr) > 1e-3:
        signs.append(1 if cr > 0 else -1)
    max_len_err = max(max_len_err, abs(math.dist(S, E) - ch_sw['L1']), abs(math.dist(E, Fp) - ch_sw['L2']))
    if prev_E is not None:
        max_elbow_step = max(max_elbow_step, math.dist(E, prev_E))
    prev_E = E

ok('IK: локоть ни разу не перескакивает на другую сторону и длины костей сохраняются точно',
   len(set(signs)) == 1 and signs[0] == 1 and max_len_err < 1e-6 and max_elbow_step < 18.0,
   f'знак сгиба всегда +1 ({len(signs)} поз), ошибка длин костей {max_len_err:.1e} px, макс. шаг локтя {max_elbow_step:.1f} px')

# Unreachable target clamps cleanly and emits a clear Russian warning in `kadr check`
f_unreach = make_ik_reel(extra_unreachable=True)
rep_unreach = ck.report(ck.run(f_unreach))
pts_unreach = pp.targets(f_unreach._by_id['hero'], 5.80, f_unreach)
ch_u = f_unreach._by_id['hero']['ik'][0]
dist_u = math.dist(pts_unreach[ch_u['root']], pts_unreach[ch_u['tip']])
ok('IK: недостижимая цель ограничивает вытягивание суммой костей и выдаёт понятное предупреждение в check',
   dist_u <= ch_u['L1'] + ch_u['L2'] + 1e-5 and 'не дотягивается до цели' in rep_unreach and 'растягивают' not in rep_unreach,
   rep_unreach.splitlines()[0] if rep_unreach else '')


# ==============================================================================
# 3. UNIFIED CONTACT EVENTS (39.70 s + 6 frames shift, fast CCD sweep, check window)
# ==============================================================================
SFX_WAV = os.path.join(D, 'knock.wav')
sr = 48000
n_wav = int(0.45 * sr)
wav_arr = np.zeros(n_wav, np.float32)
# Sharp knock peak at exactly 0.160 s into the audio file
pk_idx = int(0.160 * sr)
t_decay = np.arange(0, int(0.12 * sr), dtype=np.float32) / sr
wav_arr[pk_idx:pk_idx + len(t_decay)] = 0.92 * np.exp(-45.0 * t_decay) * np.sin(2.0 * np.pi * 420.0 * t_decay)
wav_arr[pk_idx] = 0.98
with wave.open(SFX_WAV, 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(np.clip(np.round(wav_arr * 32767), -32768, 32767).astype('<i2').tobytes())


def make_knock_film(hit_time, stray_jerk=False, bad_text=False):
    hero_pos = {38.0: [540, 1200], 'event:hit3': [540, 1200], 'event:hit3 + 2f': [585, 1240], 'event:hit3 + 0.35': [540, 1200], 'ease': 'outCubic'}
    if stray_jerk:
        # Accidental un-eased velocity jump at 38.60 s (far outside the 39.70 s event window!)
        hero_pos[38.5667] = [540, 1200]
        hero_pos[38.60] = [615, 1200]
        hero_pos[38.90] = [615, 1200]
    layers = [
        {'id': 'cam', 'type': 'camera', 'position': "=impulse('hit3', [0, 26, 0])", 'zoom': 1000},
        {'id': 'room', 'type': 'solid', 'color': '#121820', 'size': [1400, 2200], 'position': [0, 0], 'z': 1000},
        {'id': 'hero_card', 'type': 'shape', 'shape': 'rect', 'size': [240, 320], 'anchor': 'center',
         'fill': '#34d399', 'position': hero_pos, 'in': 38.0, 'out': 41.0, 'pop': 'ok'},
        {'id': 'cracks', 'type': 'shape', 'shape': 'polyline', 'points': [[420, 880], [540, 960], [650, 890]],
         'stroke': {'color': '#ffffff', 'width': 6}, 'in': 'event:hit3 + 1f', 'out': 41.0, 'pop': 'ok'},
    ]
    if bad_text:
        layers.append({'id': 'cut_txt', 'type': 'text', 'text': 'ОБРЕЗАННЫЙ ЗАГОЛОВОК ЗА КРАЕМ', 'size': 96,
                       'position': [980, 500], 'in': 38.0, 'out': 40.8})
    return Film(data={
        'film': {
            'size': [1080, 1920], 'fps': 30, 'duration': 41.2, 'background': '#0a0e12', 'loudness': None,
            'events': {'hit3': hit_time},
            'poses': {'actor': {'defaults': {'recoil': 0.0}, 'keys': [['event:hit3', 0.05, {'recoil': 1.0}]]}},
            'audio': [{'id': 'knock', 'src': SFX_WAV, 'role': 'fx', 'peak_at': 'event:hit3 + 0.02', 'volume': 0}],
        },
        'layers': layers,
    })


f_3970 = make_knock_film(39.70)
f_shift6 = make_knock_film(round(39.70 + 6.0 / 30.0, 5))   # moved by +6 frames (0.200 s)

# Measure reaction pose, camera impulse, cracks `in`, and actual mixed audio peak in both films
dt_expect = 6.0 / 30.0
cracks_shift = f_shift6._by_id['cracks']['in'] - f_3970._by_id['cracks']['in']
pose_a = next(t0 for t0, _, _ in f_3970.poses['actor']['tracks']['recoil'])
pose_b = next(t0 for t0, _, _ in f_shift6.poses['actor']['tracks']['recoil'])
cam_a = f_3970.camera['position'].at(39.70 + 0.02)
cam_b = f_shift6.camera['position'].at(39.70 + dt_expect + 0.02)

mix_a = aud.mix(f_3970, 39.5, 40.3)
mix_b = aud.mix(f_shift6, 39.5, 40.3)
peak_t_a = 39.5 + float(np.argmax(np.abs(mix_a[:, 0]))) / sr
peak_t_b = 39.5 + float(np.argmax(np.abs(mix_b[:, 0]))) / sr

ok('событие контакта (39,70 с → +6 кадров): поза, импульс камеры, трещины и пик SFX синхронно сдвигаются на 6 кадров',
   (abs(cracks_shift - dt_expect) < 1e-4 and abs((pose_b - pose_a) - dt_expect) < 1e-4
    and abs(cam_a[1] - cam_b[1]) < 1e-4 and cam_a[1] > 10.0
    and abs(peak_t_a - 39.72) < 0.003 and abs((peak_t_b - peak_t_a) - dt_expect) < 0.002),
   f'трещины +{cracks_shift * 30:.1f} к, поза +{(pose_b - pose_a) * 30:.1f} к, камера {cam_a[1]:.1f}={cam_b[1]:.1f} px, пик звука {peak_t_a:.3f} → {peak_t_b:.3f} с (+{(peak_t_b - peak_t_a) * 30:.1f} к)')

# Check discrimination: clean on expected impact, catches stray jerk outside event window AND keeps other warnings!
issues_clean = ck.run(f_3970)
issues_stray = ck.run(make_knock_film(39.70, stray_jerk=True, bad_text=True))
rep_clean = ck.report(issues_clean)
rep_stray = ck.report(issues_stray)

ok('kadr check: ожидаемый удар на 39,70 с не считается ошибкой, а случайный рывок вне окна и другие предупреждения сохраняются',
   (not issues_clean and 'рывок' in rep_stray and '38.6' in rep_stray and '39.7' not in rep_stray and 'обрезан текст' in rep_stray),
   f'чистый удар: «{rep_clean}»; со случайным рывком и текстом за краем: {len(issues_stray)} замеч.')

# Fast sub-frame trajectory collision (`collide: [fast_btn, target_wall]`):
# `fast_btn` moves from x=100 at t=1.000 (frame 30) to x=980 at t=1.0333 (frame 31), crossing `target_wall` at x=540
# entirely BETWEEN frames 30 and 31 (zero overlap at t=1.000 and zero overlap at t=1.0333)!
f_ccd = Film(data={
    'film': {
        'size': [1080, 1920], 'fps': 30, 'duration': 2.0, 'background': '#000000',
        'events': {'impact': {'collide': ['fast_btn', 'glass_wall']}},
    },
    'layers': [
        {'id': 'fast_btn', 'type': 'shape', 'shape': 'ellipse', 'size': [40, 40], 'anchor': 'center',
         'position': {0.0: [100, 960], 1.0: [100, 960], round(31 / 30, 6): [980, 960], 2.0: [980, 960], 'ease': 'linear'},
         'fill': '#ff3b30'},
        {'id': 'glass_wall', 'type': 'shape', 'shape': 'rect', 'size': [30, 400], 'anchor': 'center',
         'position': [540, 960], 'fill': '#a5f3fc'},
        {'id': 'crack_fx', 'type': 'shape', 'shape': 'rect', 'size': [80, 80], 'anchor': 'center',
         'position': [540, 960], 'fill': '#ffffff', 'in': 'event:impact'},
    ],
})
# Analytical entry instant: fast_btn right edge is 120 + 880*u, glass_wall left edge is 525 => 880*u = 405 => u = 405/880 = 0.460227
t_ccd_expect = 1.0 + (405.0 / 880.0) * (1.0 / 30.0)
t_ccd_got = f_ccd.event_time('impact')
ok('событие по пересечению траекторий: сверхбыстрый пролёт сквозь преграду МЕЖДУ кадрами найден точно',
   abs(t_ccd_got - t_ccd_expect) < 0.001 and abs(f_ccd._by_id['crack_fx']['in'] - t_ccd_got) < 1e-6,
   f'найдено t={t_ccd_got:.5f} с (аналитически {t_ccd_expect:.5f} с, разница {abs(t_ccd_got - t_ccd_expect) * 1000:.2f} мс)')

if bad:
    print('НЕ ПРОШЛО:', ', '.join(bad))
    sys.exit(1)
print('\nВСЁ СХОДИТСЯ')
