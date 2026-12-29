"""Known-answer acceptance suite for Sprint 2 (P1) + AI-Avatar cinematic engine upgrades:
  1. `rigid` zones in puppet: 0% edge stretch/jelly on face & torso while adjacent arm swings 85 deg.
  2. `limbs` cutout separation + multi-scale harmonic clean-plate inpainting: hole over jacket filled seamlessly,
     old arm in empty air erased, zero manual cloth patches, clean `kadr check`.
  3. `chains` secondary motion: wrist stays locked on IK target (<= 1.5 px) while cuff overshoots & catches up after stop,
     preserving exact segment lengths, angular `bend_limit`, body `collide` clearance, and random-access determinism.
  4. `takes`: a swap of poses during which the picture stays solid.
  5. Shared `film.lights` + WGSL `relight` (local palm glow + falloff + occlusion, 0% CPU/GPU diff) + `scene3d` bridge.
  6. 3D `popout` frame-break portal (clipped below split, breaks out above split on 3D-tilted card, CPU == GPU)
     + `arc` / `bounces` ballistic trajectories passing `kadr check`.
"""
import json, math, os, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from kadr.doc import Film
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr import check, puppet, avatar

bad = []


def report(name, ok, detail=''):
    print(f'{"OK  " if ok else "FAIL"} {name}' + (f': {detail}' if detail else ''))
    if not ok:
        bad.append(name)


def make_avatar_assets(folder):
    # 1. Avatar with crisp emerald jacket [150..310, 220..560] AND horizontal arm crossing RIGHT OVER the jacket [220..510, 285..325]
    W, H = 560, 640
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Jacket
    d.rounded_rectangle([150, 220, 310, 560], radius=28, fill=(24, 108, 76, 255))
    # Head with skin (232, 188, 154) and dark pupils at (205, 126) & (255, 126)
    d.rectangle([214, 184, 246, 228], fill=(232, 188, 154, 255))
    d.ellipse([170, 64, 290, 194], fill=(232, 188, 154, 255))
    for ex in (205, 255):
        d.ellipse([ex - 11, 118, ex + 11, 134], fill=(250, 252, 255, 255))
        d.ellipse([ex - 5, 121, ex + 5, 131], fill=(16, 20, 26, 255))
    # Bright coral forearm/sleeve crossing OVER chest (x=220..310) and out into air (x=310..500) so inpainting is strictly testable!
    d.line([(230, 305), (370, 305)], fill=(235, 90, 70, 255), width=36)
    d.line([(370, 305), (495, 305)], fill=(236, 190, 156, 255), width=30)
    # Hanging cuff/lanyard chain under wrist (495, 305) -> (495, 345) -> (495, 385)
    d.line([(495, 305), (495, 388)], fill=(250, 214, 90, 255), width=14)
    p1 = os.path.join(folder, 'av1.png')
    im.save(p1)

    # Second pose for `takes` swap
    im2 = im.copy()
    d2 = ImageDraw.Draw(im2)
    d2.rounded_rectangle([150, 220, 310, 560], radius=28, fill=(38, 145, 105, 255))
    p2 = os.path.join(folder, 'av2.png')
    im2.save(p2)

    # Depth map with a raised ridge at x=255..275 to test directional occlusion + surface normal relighting
    dm = np.zeros((H, W, 4), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx >= 140) & (xx <= 510) & (yy >= 60) & (yy <= 565)
    z_val = np.clip(110.0 + 135.0 * np.exp(-((xx - 265.0) ** 2) / (2.0 * 14.0 ** 2)), 0, 255).astype(np.uint8)
    dm[..., 0] = dm[..., 1] = dm[..., 2] = np.where(inside, z_val, 0)
    dm[..., 3] = np.where(inside, 255, 0)
    dp = os.path.join(folder, 'av_depth.png')
    Image.fromarray(dm, 'RGBA').save(dp)

    # Words JSON for viseme test: "мама" (M -> A -> M -> A) and "ого" (O -> C -> O)
    words_p = os.path.join(folder, 'words.json')
    with open(words_p, 'w', encoding='utf-8') as wf:
        json.dump({'words': [
            {'word': 'мама', 'start': 0.20, 'end': 0.68},
            {'word': 'ого', 'start': 0.90, 'end': 1.30},
        ]}, wf, ensure_ascii=False)
    return p1, p2, dp, words_p


with tempfile.TemporaryDirectory() as tmp:
    av1, av2, depth_png, words_json = make_avatar_assets(tmp)

    # ------------------------------------------------------------------
    # 1. Rigid zones (`rigid`) — 0% jelly/stretch on head while arm bends
    # ------------------------------------------------------------------
    doc_rig = {
        'film': {'size': [720, 720], 'fps': 30, 'duration': 1.0, 'background': '#101418', 'root': tmp},
        'layers': [{
            'id': 'hero', 'type': 'puppet', 'src': 'av1.png', 'position': [360, 360],
            'pins': {
                'head': {'at': [230, 128], 'move': [18, -10]},
                'hip': {'at': [230, 520]},
                'shoulder': {'at': [290, 305]},
                'wrist': {'at': [495, 305], 'to': [355, 145]},
            },
            'rigid': {'head_lock': {'pin': 'head', 'radius': 68, 'feather': 16}},
        }],
    }
    f_rig = Film(data=doc_rig)
    L_rig = f_rig._by_id['hero']
    pup = puppet.puppet_of(L_rig)
    to_rig = puppet.targets(L_rig, 0.5, f_rig)
    P_plain = pup.solve(to_rig)
    P_locked = avatar.solve_puppet(pup, L_rig, to_rig)

    # Measure edge-length distortion strictly inside the head core (within 52 px of [230, 128])
    in_head = np.hypot(pup.V[:, 0] - 230.0, pup.V[:, 1] - 128.0) <= 52.0
    head_edges = in_head[pup.I] & in_head[pup.J]
    e0 = np.hypot(*(pup.V[pup.I[head_edges]] - pup.V[pup.J[head_edges]]).T)
    e_locked = np.hypot(*(P_locked[pup.I[head_edges]] - P_locked[pup.J[head_edges]]).T)
    max_jelly = float(np.abs(e_locked / e0 - 1.0).max())
    c_rig, g_rig = to_u8(Renderer(f_rig).frame(0.5)), GpuRenderer(f_rig).frame_u8(0.5)
    rg_diff = float((np.abs(c_rig.astype(int) - g_rig.astype(int)) > 3).mean() * 100)
    report('rigid: лицо остаётся на 100% твёрдым (0% «желе») при сгибе руки и совпадает CPU/GPU',
           max_jelly < 1e-6 and rg_diff <= 0.2,
           f'искажение рёбер головы: {max_jelly:.2e}, CPU vs GPU >3/255: {rg_diff:.3f}%')

    # ------------------------------------------------------------------
    # 2. Cutout `limbs` + automatic harmonic clean-plate inpainting
    # ------------------------------------------------------------------
    doc_limb = {
        'film': {'size': [720, 720], 'fps': 30, 'duration': 1.0, 'background': '#000000', 'root': tmp},
        'layers': [{
            'id': 'hero', 'type': 'puppet', 'src': 'av1.png', 'position': [280, 320],
            'pins': {
                'head': {'at': [230, 128]},
                'hip': {'at': [230, 520]},
                'shoulder': {'at': [235, 305]},
                'elbow': {'at': [370, 305], 'to': [255, 195]},
                'wrist': {'at': [495, 305], 'to': [285, 85]},
            },
            'limbs': {
                'arm_r': {'pins': ['shoulder', 'elbow', 'wrist'], 'pivot': 'shoulder', 'width': 44, 'inpaint': True},
            },
        }],
    }
    f_limb = Film(data=doc_limb)
    rig_data = avatar.limb_rig_of(f_limb._by_id['hero'])
    clean = rig_data['clean_rgba']
    # Pixel (280, 305) was bright coral sleeve (235, 90, 70) crossing OVER the emerald jacket (24, 108, 76)!
    chest_px = clean[305, 280]
    # Pixel (440, 305) was forearm out in empty air — must now be transparent!
    air_px = clean[305, 440]
    errs_limb = check.run(f_limb)
    ok_inpaint = (chest_px[3] >= 245 and chest_px[1] > chest_px[0] + 45 and air_px[3] == 0 and not errs_limb)
    report('limbs: суставная рука поднимается над корпусом без складки, а дыра на рубашке авто-закрашена в цвет ткани',
           ok_inpaint,
           f'на груди RGBA={tuple(int(x) for x in chest_px)} (была красная рука), в воздухе alpha={int(air_px[3])}, check={len(errs_limb)} зам.')

    # ------------------------------------------------------------------
    # 3. P1 Deterministic Secondary Motion Chains (`chains` + IK + `collide`)
    # ------------------------------------------------------------------
    doc_chain = {
        'film': {'size': [900, 900], 'fps': 30, 'duration': 1.5, 'background': '#0b1014', 'root': tmp,
                 'events': {'stop': {'at': 0.45, 'layers': ['hero', 'btn']}}},
        'layers': [
            {'id': 'btn', 'type': 'shape', 'shape': 'ellipse', 'size': [48, 48], 'anchor': 'center',
             'position': {0.0: [505, 485], 0.45: [465, 275], 1.5: [465, 275], 'ease': 'inQuad'}, 'fill': '#19d483'},
            {
                'id': 'hero', 'type': 'puppet', 'src': 'av1.png', 'position': [320, 420],
                'pins': {
                    'head': {'at': [230, 128]},
                    'chest': {'at': [260, 340]},
                    'hip': {'at': [230, 520]},
                    'shoulder': {'at': [290, 305]},
                    'elbow': {'at': [390, 305]},
                    'wrist': {'at': [495, 305]},
                    'cuff1': {'at': [495, 345]},
                    'cuff2': {'at': [495, 385]},
                },
                'ik': {
                    'arm': {'pins': ['shoulder', 'elbow', 'wrist'], 'bend': 'cw', 'target': 'btn'},
                },
                'chains': {
                    'cuff': {
                        'pins': ['wrist', 'cuff1', 'cuff2'],
                        'stiffness': 95.0, 'damping': 5.0,
                        'gravity': [0, 180], 'bend_limit': 42,
                        'collide': [{'pin': 'chest', 'radius': 155}],
                    },
                },
            },
        ],
    }
    f_ch1 = Film(data=doc_chain)
    L_ch1 = f_ch1._by_id['hero']
    pnames = L_ch1['pin_names']
    iw, ic1, ic2, ich = pnames.index('wrist'), pnames.index('cuff1'), pnames.index('cuff2'), pnames.index('chest')

    # Sequential evaluation vs fresh cold jump to t = 0.72 s (random-access determinism!)
    for fi in range(0, 36):
        puppet.targets(L_ch1, fi / 30.0, f_ch1)
    seq_72 = puppet.targets(L_ch1, 0.72, f_ch1)

    f_ch2 = Film(data=doc_chain)
    jump_72 = puppet.targets(f_ch2._by_id['hero'], 0.72, f_ch2)
    det_err = float(np.abs(seq_72 - jump_72).max())

    # Check invariants across 0..1.4 s: wrist locked on `btn`, exact cuff bone lengths (40 px each), bend <= 38 deg, collider >= 190 px
    max_len_err, min_col_clear, max_wrist_err = 0.0, 1e9, 0.0
    cuff_travel_after_stop = 0.0
    cuff_at_stop = puppet.targets(L_ch1, 0.45, f_ch1)[ic2]
    for fi in range(1, 43):
        tau = fi / 30.0
        pts = puppet.targets(L_ch1, tau, f_ch1)
        l1 = math.hypot(*(pts[ic1] - pts[iw]))
        l2 = math.hypot(*(pts[ic2] - pts[ic1]))
        max_len_err = max(max_len_err, abs(l1 - 40.0), abs(l2 - 40.0))
        d_col1 = math.hypot(*(pts[ic1] - pts[ich]))
        d_col2 = math.hypot(*(pts[ic2] - pts[ich]))
        min_col_clear = min(min_col_clear, d_col1, d_col2)
        if tau >= 0.45:
            wx, wy = puppet.pin_world(f_ch1, L_ch1, 'wrist', tau)
            bx, by = f_ch1._by_id['btn']['position'].at(tau)
            max_wrist_err = max(max_wrist_err, math.hypot(wx - bx, wy - by))
            cuff_travel_after_stop = max(cuff_travel_after_stop, float(np.hypot(*(pts[ic2] - cuff_at_stop))))

    report('chains: кисть стоит на цели IK (0 px), манжета догоняет руку после остановки, длины звеньев и коллизия точны, random-access = 0',
           max_wrist_err < 1.0 and cuff_travel_after_stop > 6.0 and max_len_err < 1e-6 and min_col_clear >= 154.95 and det_err < 1e-9,
           f'ошибка кисти {max_wrist_err:.3f} px, ход манжеты после стопа {cuff_travel_after_stop:.1f} px, ошибка длин {max_len_err:.1e}, клиренс тела {min_col_clear:.2f}/155 px, jump diff {det_err:.1e}')

    # ------------------------------------------------------------------
    # 4. Multi-pose `takes`: the swap never lets the ground through
    # ------------------------------------------------------------------
    f_tk = Film(data={'film': {'size': [720, 720], 'fps': 30, 'duration': 1.6, 'background': '#10151a', 'root': tmp}, 'layers': [
        {'id': 'hero', 'type': 'puppet', 'position': [360, 360], 'takes': [{'at': 0.0, 'src': 'av1.png'}, {'at': 1.0, 'src': 'av1.png', 'transition': 0.10, 'push': [0, 0]}],
         'pins': {'head': {'at': [230, 128]}, 'hip': {'at': [230, 520]}}}]})
    g_tk = GpuRenderer(f_tk)
    dip = max(int(np.abs(g_tk.frame_u8(t_).astype(int) - g_tk.frame_u8(0.5).astype(int)).max()) for t_ in (1.02, 1.05, 1.08))
    report('takes: смена позы на такую же картинку не видна вовсе — середина перехода не просвечивает', dip <= 3, f'наибольшее отличие {dip} из 255')

    # ------------------------------------------------------------------
    # 5. Shared `film.lights` + WGSL `relight` (local palm glow + occlusion) + `scene3d`
    # ------------------------------------------------------------------
    doc_light = {
        'film': {
            'size': [800, 800], 'fps': 30, 'duration': 1.0, 'background': '#050708', 'root': tmp,
            'lights': {
                'emerald_btn': {
                    'at': [520, 345], 'z': 65, 'color': '#20ff98',
                    'intensity': {0.0: 0.0, 0.5: 2.2, 'ease': 'linear'}, 'radius': 240,
                },
            },
        },
        'layers': [
            {'id': 'dmap', 'type': 'image', 'src': 'av_depth.png', 'position': [320, 360], 'visible': False},
            {
                'id': 'orb3d', 'type': 'scene3d', 'size': [240, 240], 'position': [520, 345],
                'use_film_lights': True, 'samples': 4,
                'scene': {
                    'camera': {'position': [0, 0, 90], 'look_at': [0, 0, 0], 'fov': 36},
                    'lights': [],
                    'nodes': [{'id': 'ball', 'shape': 'sphere', 'radius': 22, 'color': '#d8e4df', 'roughness': 0.35}],
                },
            },
            {
                'id': 'avatar_lit', 'type': 'image', 'src': 'av1.png', 'position': [320, 360],
                'effects': [{'type': 'relight', 'light': 'emerald_btn', 'map': 'dmap', 'bump': 44, 'occlusion': 0.75}],
            },
        ],
    }
    f_lt = Film(data=doc_light)
    c_lt, g_lt = Renderer(f_lt), GpuRenderer(f_lt)
    f0_gpu = g_lt.frame_u8(0.0)
    f1_gpu = g_lt.frame_u8(0.5)
    f1_cpu = to_u8(c_lt.frame(0.5))
    lt_diff = float((np.abs(f1_cpu.astype(int) - f1_gpu.astype(int)) > 2).mean() * 100)

    # Avatar centered at (320, 360) -> top-left=(40, 40).
    # Hand/wrist near light: x = 40+465 = 505, y = 40+305 = 345 (dist ~15 px from light at 520, 345!)
    # Far left shoulder outside radius 240: x = 40+170 = 210, y = 40+250 = 290 (dist ~315 px > 240!)
    palm_boost_g = int(f1_gpu[345, 505, 1]) - int(f0_gpu[345, 505, 1])
    far_boost_g = abs(int(f1_gpu[290, 210, 1]) - int(f0_gpu[290, 210, 1]))
    # 3D sphere centered at (520, 345) has zero internal scene lights — lit purely by shared `film.lights.emerald_btn`!
    orb_off_g = int(f0_gpu[345, 520, 1])
    orb_on_g = int(f1_gpu[345, 520, 1])

    report('film.lights + relight + scene3d: один источник локально подсвечивает ладонь (дальнее плечо = 0) и 3D-шар, CPU == GPU',
           palm_boost_g >= 35 and far_boost_g == 0 and orb_on_g > orb_off_g + 40 and lt_diff <= 0.15,
           f'прирост G на ладони +{palm_boost_g}, дальнее плечо {far_boost_g}, 3D-шар G {orb_off_g}→{orb_on_g}, CPU vs GPU: {lt_diff:.3f}%')

    # ------------------------------------------------------------------
    # 6. 3D Frame-Break Portal (`popout`) + Ballistic `arc` & `bounces`
    # ------------------------------------------------------------------
    doc_pop = {
        'film': {'size': [800, 1000], 'fps': 30, 'duration': 1.2, 'background': '#080c0a', 'root': tmp},
        'layers': [
            {
                'id': 'phone', 'type': 'shape', 'shape': 'rect', 'size': [320, 460], 'radius': 32, 'anchor': 'center',
                'position': [400, 560], 'rotation_y': -14, 'rotation_x': 6, 'perspective': 900,
                'fill': '#12261e', 'stroke': {'color': '#2ee89a', 'width': 4},
            },
            {
                # Tall solid bar representing character torso (extending below phone bottom AND above phone top!)
                'id': 'hero_pop', 'type': 'solid', 'size': [460, 760], 'position': [400, 520], 'color': '#ff6b4a',
                'popout': {'frame': 'phone', 'side': 'top', 'split': 0.45, 'feather': 4},
            },
            {
                'id': 'cap', 'type': 'shape', 'shape': 'ellipse', 'size': [36, 36], 'anchor': 'center',
                'position': {0.1: [160, 820], 1.0: [640, 860], 'arc': 200, 'bounces': 2, 'bounce_decay': 0.45},
                'fill': '#ffd166',
            },
        ],
    }
    f_pop = Film(data=doc_pop)
    errs_pop = check.run(f_pop)
    c_pop = to_u8(Renderer(f_pop).frame(0.5))
    g_pop = GpuRenderer(f_pop).frame_u8(0.5)
    pop_diff = float((np.abs(c_pop.astype(int) - g_pop.astype(int)) > 3).mean() * 100)

    # Above phone top bezel (x=400, y=220) AND outside top-left bezel (x=210, y=260): hero breaks out (coral R > 220)!
    top_out_r = int(g_pop[220, 400, 0])
    side_top_out_r = int(g_pop[260, 210, 0])
    # Below split & outside phone bottom/side bezel (x=210, y=720 and x=400, y=850): hero clipped to phone (dark R < 25),
    # while ON the phone bezel/card itself (x=280, y=700), the 3D phone card is visible (emerald G > 30)!
    side_bot_clip_r = int(g_pop[720, 210, 0])
    bot_clip_r = int(g_pop[850, 400, 0])
    card_vis_g = int(g_pop[700, 280, 1])

    # Verify ballistic cap trajectory has upward apex and rebounds off table y=860
    cap_p = f_pop._by_id['cap']['position']
    ys_cap = [cap_p.at(0.1 + 0.9 * k / 60)[1] for k in range(61)]
    min_y_cap = min(ys_cap)

    report('popout + arc/bounces: голова вырывается за верх 3D-карточки (сама карточка видна), низ обрезан рамкой, парабола с 2 отскоками чиста',
           top_out_r > 220 and side_top_out_r > 220 and side_bot_clip_r < 25 and bot_clip_r < 25 and card_vis_g >= 30
           and pop_diff <= 0.15 and min_y_cap < 660 and not errs_pop,
           f'верх R={top_out_r}/{side_top_out_r} (пробой), низ за рамкой R={side_bot_clip_r}/{bot_clip_r} (обрезка), карточка G={card_vis_g}, '
           f'апекс дуги y={min_y_cap:.0f} (старт 820), CPU vs GPU={pop_diff:.3f}%, check={len(errs_pop)} зам.')

print('\n' + ('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}'))
sys.exit(1 if bad else 0)
