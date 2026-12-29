"""Known-answer acceptance suite for Sprint 3 (P2 & Cinema+) engine upgrades:
  1. `film.color_space: linear_filmic` + `film.filmic`: physical linear-light shutter integration (>2x brighter highlight
     motion streaks vs sRGB) + soft filmic highlight rolloff + CPU == GPU parity.
  2. `crystal_glass` WGSL shader: thick bevelled refraction over `map: backdrop` with R/G/B Cauchy chromatic dispersion
     and live `film.lights` specular reflection + CPU == GPU parity.
  3. Cinema `camera`: Steadicam `deadzone` + `max_speed`/`max_accel` (0.0 random-access jump diff), delayed multi-target
     `focus_target` (`focus_lag`, `breathing`), and vertical oval `bokeh` anamorphic DOF + CPU == GPU parity.
  4. Unified 3D/2.5D `scene3d`: `occlude_by` depth-split occlusion (single 3D torus passes both in front of and behind a
     2D avatar) + invisible 3D `shadow_catcher` plane casting soft 3D PCF shadows onto a 2D backdrop + CPU == GPU parity.
  5. `shatter` (collide-triggered impact-point Voronoi 3D fracture preserving texture & extruded 3D bevels, CPU == GPU).
  6. Spatial cinema sound (`audio.py`): `pan_to` equal-power stereo tracking and `room` studio impulse-response ambience.
"""
import math, os, sys, tempfile, wave
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from kadr.doc import Film
from kadr.render import Renderer, to_u8, camera_at, camera_focus_at
from kadr.gpu import GpuRenderer
from kadr import check, audio

bad = []


def report(name, ok, detail=''):
    print(f'{"OK  " if ok else "FAIL"} {name}' + (f': {detail}' if detail else ''))
    if not ok:
        bad.append(name)


def pct_diff(a_u8, b_u8):
    return float(np.abs(a_u8.astype(np.float32) - b_u8.astype(np.float32)).mean() / 255.0 * 100.0)


def write_wav(path, samples_mono, sr=48000):
    pcm = np.clip(np.round(samples_mono * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


with tempfile.TemporaryDirectory() as tmp:
    # -------------------------------------------------------------------------
    # 1. Linear-Light Shutter Integration + Filmic Master Tonemapper
    # -------------------------------------------------------------------------
    def _streak_film(cs):
        return Film(data={
            'film': {'size': [480, 240], 'fps': 25, 'duration': 0.3, 'background': '#040406',
                     'motion_blur': True, 'color_space': cs},
            'layers': [
                {'id': 'bar', 'type': 'shape', 'shape': 'rect', 'anchor': 'center',
                 'size': [10, 110], 'fill': '#ffffff',
                 'position': {0.0: [40, 120], 0.12: [440, 120], 'ease': 'linear'}},
            ],
        })

    f_srgb = _streak_film('srgb')
    f_linf = _streak_film('linear_filmic')
    c_srgb = to_u8(Renderer(f_srgb).frame(0.06))
    c_linf = to_u8(Renderer(f_linf).frame(0.06))
    g_linf = GpuRenderer(f_linf).frame_u8(0.06)

    # Along y=120 inside the motion-blurred sweep [210..270], compare mean streak brightness
    lum_srgb = float(c_srgb[120, 210:270].mean())
    lum_linf = float(g_linf[120, 210:270].mean())
    lin_diff = pct_diff(c_linf, g_linf)
    report('color_space: linear_filmic — физический смаз блика в линейном свете (> 2× ярче sRGB) + плёночный rolloff, CPU == GPU',
           lum_linf > lum_srgb * 2.0 and lum_linf > 60.0 and lin_diff <= 0.20,
           f'яркость шлейфа sRGB={lum_srgb:.1f} → linear_filmic={lum_linf:.1f} (×{lum_linf / max(lum_srgb, 1e-3):.2f}), CPU vs GPU: {lin_diff:.3f}%')

    # -------------------------------------------------------------------------
    # 2. Crystal Glass WGSL Shader (Refraction + R/G/B Dispersion + Film Light)
    # -------------------------------------------------------------------------
    def _glass_film(light_int):
        return Film(data={
            'film': {
                'size': [420, 300], 'fps': 25, 'duration': 0.5, 'background': '#080c12',
                'lights': {'key_l': {'at': [110, 80], 'z': 150, 'color': '#fff2d6', 'intensity': light_int, 'radius': 420}},
            },
            'layers': [
                # Crisp high-contrast white vertical stripe positioned under the left curved bevel of the glass card
                {'id': 'stripe', 'type': 'shape', 'shape': 'rect', 'anchor': 'center',
                 'size': [16, 260], 'fill': '#ffffff', 'position': [136, 150]},
                {'id': 'glass', 'type': 'shape', 'shape': 'rect', 'anchor': 'center',
                 'size': [200, 160], 'radius': 28, 'fill': '#ffffff', 'position': [210, 150],
                 'effects': [{'type': 'crystal_glass', 'map': 'backdrop', 'light': 'key_l',
                              'refract': 28.0, 'bevel': 38.0, 'ior': 1.54, 'dispersion': 0.55, 'roughness': 0.2,
                              'shine': 0.75, 'tint': '#e8f7ff', 'tint_amount': 0.08}]},
            ],
        })

    fg_off = _glass_film(0.0)
    fg_on = _glass_film(2.2)
    cg_on = to_u8(Renderer(fg_on).frame(0.1))
    gg_on = GpuRenderer(fg_on).frame_u8(0.1)
    gg_off = GpuRenderer(fg_off).frame_u8(0.1)

    # Inside the left bevel band [x=114..165, y=140..160], R and B split from Cauchy chromatic dispersion
    bevel_patch = gg_on[140:160, 114:165].astype(np.float32)
    max_rb_split = float(np.abs(bevel_patch[..., 0] - bevel_patch[..., 2]).max())
    # Top-left bevel specular boost when film.lights.key_l turns on
    spec_boost = float((gg_on[74:125, 114:175].astype(np.float32) - gg_off[74:125, 114:175].astype(np.float32)).max())
    gl_diff = pct_diff(cg_on, gg_on)
    report('crystal_glass: преломление фона фаской, R/G/B хроматическая дисперсия и живой блик от film.lights, CPU == GPU',
           max_rb_split >= 18.0 and spec_boost >= 22.0 and gl_diff <= 0.20,
           f'дисперсия |R−B|={max_rb_split:.1f}, блик от света +{spec_boost:.1f}, CPU vs GPU: {gl_diff:.3f}%')

    # -------------------------------------------------------------------------
    # 3. Cinema Camera: Deadzone + Speed/Accel Limits + Rack Focus + Anamorphic Bokeh
    # -------------------------------------------------------------------------
    f_cam = Film(data={
        'film': {'size': [420, 320], 'fps': 30, 'duration': 1.2, 'background': '#05070a'},
        'layers': [
            {'id': 'cam', 'type': 'camera', 'zoom': 900,
             'target': 'hero', 'deadzone': [55, 40], 'max_speed': 420.0, 'max_accel': 1600.0,
             'focus_target': {0.0: 'hero', 0.40: 'far_spark', 0.95: 'hero'},
             'focus_lag': 0.16, 'breathing': 0.06, 'aperture': 42.0,
             'bokeh': {'anamorphic': 1.85, 'highlights': 2.2, 'threshold': 0.55}},
            {'id': 'far_spark', 'type': 'shape', 'shape': 'ellipse', 'anchor': 'center',
             'size': [10, 10], 'fill': '#ffffff', 'position': [0, 0], 'z': 1800},
            {'id': 'hero', 'type': 'shape', 'shape': 'rect', 'anchor': 'center',
             'size': [36, 36], 'fill': '#22ff99', 'z': 900,
             'position': {
                 0.0: [0, 0],
                 0.15: [32, 14],     # strictly inside [55, 40] deadzone -> camera must NOT move!
                 0.30: [0, 0],
                 0.75: [360, 0],     # exits deadzone fast -> camera follows smoothly capped by max_speed
                 'ease': 'linear',
             }},
        ],
    })
    cam_0 = camera_at(f_cam, 0.0)
    cam_dz = camera_at(f_cam, 0.18)
    dz_drift = math.hypot(cam_dz[0] - cam_0[0], cam_dz[1] - cam_0[1])

    # Measure peak camera pan speed across 0.30..0.90s (must obey max_speed ~420 px/s)
    c_xs = [camera_at(f_cam, 0.30 + 0.60 * k / 60)[0] for k in range(61)]
    peak_cam_spd = max(abs(c_xs[k + 1] - c_xs[k]) / 0.01 for k in range(60))

    # Random-access determinism check
    c_ref = camera_at(f_cam, 0.82)
    _ = camera_at(f_cam, 0.12)
    _ = camera_at(f_cam, 1.05)
    c_jmp = camera_at(f_cam, 0.82)
    cam_jump_err = max(abs(a - b) for a, b in zip(c_ref, c_jmp))

    # Delayed Rack Focus check: cue switches 900 -> 1800 at t=0.40
    fz_early = camera_focus_at(f_cam, 0.42)
    fz_pulled = camera_focus_at(f_cam, 0.85)
    zoom_near = camera_at(f_cam, 0.20)[3]
    zoom_far = camera_at(f_cam, 0.85)[3]

    # Anamorphic oval bokeh disc on out-of-focus `far_spark` at t=0.20 (isolate far_spark by hiding hero or checking center)
    f_bk = Film(data={
        'film': {'size': [240, 240], 'fps': 30, 'duration': 0.3, 'background': '#000000'},
        'layers': [
            {'id': 'cam', 'type': 'camera', 'zoom': 900, 'focus': 900, 'aperture': 44.0,
             'bokeh': {'anamorphic': 1.9, 'highlights': 2.0, 'threshold': 0.5}},
            {'id': 'spark', 'type': 'shape', 'shape': 'ellipse', 'anchor': 'center',
             'size': [8, 8], 'fill': '#ffffff', 'position': [0, 0], 'z': 1900},
        ],
    })
    c_bk = to_u8(Renderer(f_bk).frame(0.1))
    g_bk = GpuRenderer(f_bk).frame_u8(0.1)
    lit_mask = g_bk[..., 1] > 18
    ys_b, xs_b = np.where(lit_mask)
    w_bokeh = int(xs_b.max() - xs_b.min() + 1) if len(xs_b) else 1
    h_bokeh = int(ys_b.max() - ys_b.min() + 1) if len(ys_b) else 0
    bk_ratio = h_bokeh / max(w_bokeh, 1)
    bk_diff = pct_diff(c_bk, g_bk)

    report('camera Steadicam + Rack Focus + anamorphic bokeh: deadzone=0 px, лимит скорости, плавный фокус + breathing и овальное боке',
           dz_drift < 1e-4 and 120.0 < peak_cam_spd <= 445.0 and cam_jump_err == 0.0
           and 905.0 < fz_early < 1150.0 and fz_pulled > 1680.0 and abs(zoom_near - zoom_far) > 8.0
           and bk_ratio >= 1.45 and bk_diff <= 0.20,
           f'deadzone дрейф {dz_drift:.4f} px, пик скорости {peak_cam_spd:.0f} px/с, фокус 0.42с={fz_early:.0f}→0.85с={fz_pulled:.0f}, боке H/W={bk_ratio:.2f}, CPU vs GPU: {bk_diff:.3f}%')

    # -------------------------------------------------------------------------
    # 4. Unified 3D/2.5D Depth Occlusion (`occlude_by`) + 3D `shadow_catcher`
    # -------------------------------------------------------------------------
    f_occ = Film(data={
        'film': {'size': [400, 320], 'fps': 25, 'duration': 0.3, 'background': '#080a0f'},
        'layers': [
            # Coral 2D avatar column at screen center x=200, y=50..270
            {'id': 'avatar', 'type': 'shape', 'shape': 'rect', 'anchor': 'center',
             'size': [84, 220], 'radius': 18, 'fill': '#eb5242', 'position': [200, 160]},
            # Single 3D torus tilted in X so its lower arc (z > 0) orbits IN FRONT of avatar and upper arc (z < 0) BEHIND avatar
            {'id': 'ring3d', 'type': 'scene3d', 'size': [400, 320], 'position': [200, 160],
             'occlude_by': {'layer': 'avatar', 'depth': 0.0},
             'scene': {
                 'camera': {'position': [0, 0, 5.2], 'look_at': [0, 0, 0], 'fov': 42},
                 'nodes': [
                     {'id': 'ring', 'shape': 'torus', 'radius': 1.30, 'tube': 0.22, 'segments': 48,
                      'rotation': [-68, 0, 0], 'color': '#20ff98', 'unlit': True},
                 ],
             }},
        ],
    })
    c_occ = to_u8(Renderer(f_occ).frame(0.1))
    g_occ = GpuRenderer(f_occ).frame_u8(0.1)
    # Find front arc y (> 165) and back arc y (< 155) by checking without avatar or scanning x=200
    # At x=200 below center (y=170..255), front arc of green ring must appear OVER coral avatar (G > 180, R < 90)
    lower_col = g_occ[170:255, 200]
    front_over_avatar = bool(((lower_col[:, 1] > 180) & (lower_col[:, 0] < 90)).any())
    # At x=200 above center (y=75..150), coral avatar must hide the back arc completely (all pixels coral R > 200, G < 110)
    upper_col = g_occ[80:150, 200]
    back_hidden_by_avatar = bool(((upper_col[:, 0] > 200) & (upper_col[:, 1] < 110)).all())
    # Left/right wings of the ring outside avatar (x=95..145) must still be visible emerald green!
    wing_visible = bool((g_occ[130:190, 95:145, 1] > 180).any())
    occ_diff = pct_diff(c_occ, g_occ)

    f_sc = Film(data={
        'film': {'size': [360, 280], 'fps': 25, 'duration': 0.3, 'background': '#f0f2f5'},
        'layers': [
            {'id': 'prop3d', 'type': 'scene3d', 'size': [360, 280], 'position': [180, 140], 'samples': 4,
             'scene': {
                 'camera': {'position': [0, 2.4, 4.8], 'look_at': [0, 0.2, 0], 'fov': 40},
                 'lights': [
                     {'type': 'spot', 'position': [0.0, 5.0, 0.8], 'look_at': [0, 0, 0],
                      'intensity': 45, 'angle': 50, 'shadow': True},
                     {'type': 'sky', 'intensity': 0.35},
                 ],
                 'nodes': [
                     {'id': 'ball', 'shape': 'sphere', 'radius': 0.62, 'position': [0, 1.05, 0],
                      'color': '#1f7aff', 'roughness': 0.35, 'cast': True},
                     {'id': 'floor', 'shape': 'plane', 'size': [8, 8], 'rotation': [-90, 0, 0],
                      'position': [0, 0, 0], 'shadow_catcher': True, 'shadow_opacity': 0.85},
                 ],
             }},
        ],
    })
    c_sc = to_u8(Renderer(f_sc).frame(0.1))
    g_sc = GpuRenderer(f_sc).frame_u8(0.1)
    # Unshadowed floor area near left/right edge (x=45, y=200) must leave #f0f2f5 backdrop completely untouched (~240),
    # while directly under the sphere on the floor (x=180, y=175..225), cast shadow darkens the backdrop significantly!
    unshadowed_lum = float(g_sc[200, 45].mean())
    shadow_min_lum = float(g_sc[168:232, 165:195].mean(axis=-1).min())
    sc_diff = pct_diff(c_sc, g_sc)

    report('scene3d occlude_by + shadow_catcher: 3D-кольцо спереди перекрывает аватар и сзади прячется за него; тень падает на 2D-фон без плоскости',
           front_over_avatar and back_hidden_by_avatar and wing_visible and occ_diff <= 0.20
           and unshadowed_lum >= 236.0 and shadow_min_lum < 195.0 and sc_diff <= 0.25,
           f'спереди={front_over_avatar}, сзади скрыто={back_hidden_by_avatar}, фон вне тени={unshadowed_lum:.1f}, в тени={shadow_min_lum:.1f}, CPU vs GPU: {max(occ_diff, sc_diff):.3f}%')

    # -------------------------------------------------------------------------
    # 5. Voronoi 3D Impact `shatter`
    # -------------------------------------------------------------------------
    # Textured card shattered by colliding projectile at exact auto-detected `event:smash`
    tex_path = os.path.join(tmp, 'plaquette.png')
    tim = Image.new('RGBA', (180, 140), (24, 195, 130, 255))
    td = ImageDraw.Draw(tim)
    td.rectangle([10, 10, 170, 130], outline=(255, 215, 90, 255), width=8)
    td.line([(20, 70), (160, 70)], fill=(255, 255, 255, 255), width=10)
    tim.save(tex_path)

    f_shat = Film(data={
        'film': {
            'size': [460, 360], 'fps': 30, 'duration': 0.9, 'background': '#06080c',
            'events': {'smash': {'collide': ['bullet', 'plaquette']}},
        },
        'layers': [
            {'id': 'plaquette', 'type': 'image', 'src': tex_path, 'position': [250, 180],
             'shatter': {'at': 'event:smash', 'point': 'bullet', 'pieces': 26,
                         'impulse': 620.0, 'gravity': [0, 1100], 'spin': 280.0, 'tumble': 3.5, 'depth': 8.0, 'seed': 19}},
            {'id': 'bullet', 'type': 'shape', 'shape': 'ellipse', 'anchor': 'center',
             'size': [22, 22], 'fill': '#ff4d4d',
             'position': {0.0: [40, 180], 0.35: [230, 180], 'ease': 'linear'}, 'out': 0.32},
        ],
    })
    t_smash = f_shat.event_time('smash')
    g_before = GpuRenderer(f_shat).frame_u8(max(0.02, t_smash - 0.06))
    t_after = min(0.85, t_smash + 0.22)
    c_after = to_u8(Renderer(f_shat).frame(t_after))
    g_after = GpuRenderer(f_shat).frame_u8(t_after)

    # Before impact: plaquette center (250, 180) is solid intact white/emerald (> 150)
    intact_center = float(g_before[180, 250].max())
    # After impact + 0.22s: impact region around left-center has opened up to dark background (< 25) while outer ring has flying textured shards!
    opened_hole = float(g_after[170:190, 175:210].mean()) < 45.0
    flying_shards_px = int((g_after[..., 1] > 80).sum())
    # Verify shards spread wider than original 180x140 box [160..340, 110..250]
    ys_sh, xs_sh = np.where(g_after[..., 1] > 80)
    spread_w = int(xs_sh.max() - xs_sh.min()) if len(xs_sh) else 0
    shat_diff = pct_diff(c_after, g_after)

    report('shatter: осколки Вороного с текстурой и 3D-гранью разлетаются от удара',
           intact_center > 180.0 and opened_hole and flying_shards_px > 2500 and spread_w > 220 and shat_diff <= 0.25,
           f'осколков px={flying_shards_px} (разлёт {spread_w} px), CPU vs GPU: {shat_diff:.3f}%')

    # -------------------------------------------------------------------------
    # 6. Spatial Cinema Sound: `pan_to` + `room` IR Reverb
    # -------------------------------------------------------------------------
    sr = audio.SR
    t_tone = np.arange(sr, dtype=np.float32) / sr
    tone_wav = os.path.join(tmp, 'tone.wav')
    write_wav(tone_wav, 0.5 * np.sin(2.0 * np.pi * 440.0 * t_tone))

    click_samples = np.zeros(int(0.05 * sr), np.float32)
    click_samples[100:220] = np.hanning(120).astype(np.float32) * 0.9
    click_wav = os.path.join(tmp, 'click.wav')
    write_wav(click_wav, click_samples)

    f_pan = Film(data={
        'film': {
            'size': [1080, 1920], 'fps': 30, 'duration': 0.9, 'loudness': None,
            'audio': [{'src': tone_wav, 'role': 'fx', 'at': 0.0, 'to': 0.9, 'pan_to': 'flyer'}],
        },
        'layers': [
            {'id': 'flyer', 'type': 'shape', 'shape': 'ellipse', 'anchor': 'center', 'size': [60, 60], 'fill': '#ffffff',
             'position': {0.0: [60, 960], 0.9: [1020, 960], 'ease': 'linear'}},
        ],
    })
    mx_pan = audio.mix(f_pan)
    rms_l_start = float(np.sqrt(np.mean(mx_pan[:int(0.15 * sr), 0] ** 2)))
    rms_r_start = float(np.sqrt(np.mean(mx_pan[:int(0.15 * sr), 1] ** 2)))
    rms_l_end = float(np.sqrt(np.mean(mx_pan[int(0.75 * sr):, 0] ** 2)))
    rms_r_end = float(np.sqrt(np.mean(mx_pan[int(0.75 * sr):, 1] ** 2)))

    def _click_film(rm):
        return Film(data={
            'film': {
                'size': [1080, 1920], 'fps': 30, 'duration': 0.45, 'loudness': None, 'room': rm,
                'audio': [{'src': click_wav, 'role': 'voice', 'loudness': None, 'at': 0.02}],
            },
            'layers': [],
        })

    mx_dry = audio.mix(_click_film(False))
    mx_room = audio.mix(_click_film({'preset': 'tight_studio', 'mix': 0.28, 'decay': 0.26}))
    dry_tail_rms = float(np.sqrt(np.mean(mx_dry[int(0.09 * sr):int(0.28 * sr)] ** 2)))
    room_tail = mx_room[int(0.09 * sr):int(0.28 * sr)]
    room_tail_rms = float(np.sqrt(np.mean(room_tail ** 2)))
    stereo_decorr = float(np.sqrt(np.mean((room_tail[:, 0] - room_tail[:, 1]) ** 2)))

    report('spatial audio (pan_to + room): панорама ведёт звук L→R за слоем, room даёт стерео-хвост студии',
           rms_l_start > rms_r_start * 3.5 and rms_r_end > rms_l_end * 3.5
           and dry_tail_rms < 1e-6 and room_tail_rms > 1.5e-3 and stereo_decorr > 5e-4,
           f'pan L/R старт={rms_l_start / max(rms_r_start, 1e-6):.1f}× финал R/L={rms_r_end / max(rms_l_end, 1e-6):.1f}×, room tail={room_tail_rms:.4f}')

if bad:
    sys.exit(1)
print('ВСЁ СХОДИТСЯ')

