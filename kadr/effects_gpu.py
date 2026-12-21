"""Effects of several GPU passes: each is a function of the layer's picture on the GPU (a kadr_core Img: rgb 0..255,
alpha) that calls shader passes (kadr/shaders/_*.wgsl) and the blur kernels — fn(im, pv, fx) → (Img, px it grew by).
The CPU renderer calls the same function (shader.apply_numpy), so both renderers show the same picture."""
import copy, math, os, threading
import numpy as np
from . import shader
from .plugins import effect

_tl = threading.local()                                        # tables on the GPU belong to the thread's device


def gpu_effect(name, params, grow=None, takes_map=False, timed=False):
    def deco(fn):
        fn.kadr_gpu, fn.takes_map, fn.kadr_timed = True, takes_map, timed
        return effect(name, params=params, grow=grow)(fn)
    return deco


def _with(fx, **kw):
    out = copy.copy(fx)
    for k, v in kw.items():
        setattr(out, k, v)
    return out


@gpu_effect('bloom', {'radius': 24.0, 'threshold': 0.6, 'knee': 0.2, 'strength': 1.0, 'tint': (255, 255, 255)},
            grow=lambda p, s: 6 * p['radius'] * s)
def bloom(im, pv, fx):
    """Свечение ярких мест: всё ярче threshold (плавно на ширине knee) размывается в три радиуса (radius/2, radius, 2·radius px слоя) и ложится экраном поверх. AE: Glow с порогом, Deep Glow, Optical Glow"""
    import kadr_core as kc
    sig = max(pv['radius'] * fx.scale, 0.3)
    R = int(math.ceil(6 * sig)) + 1
    pre, _ = shader.run(shader.internal('bloom_pre'), im, {'threshold': pv['threshold'], 'knee': pv['knee'], 'tint': pv['tint']}, fx, grow=0)
    pm = kc.padded(kc.pm(pre, 0), im.w + 2 * R, im.h + 2 * R, R, R)
    acc = kc.new_img(im.w + 2 * R, im.h + 2 * R, [0.0, 0, 0, 0])
    for m in (0.5, 1.0, 2.0):
        kc.accumulate(acc, kc.gauss(pm, sig * m, sig * m), 0, 0, True)
    fx2 = _with(fx, map=acc, map_origin=(fx.origin[0] - R, fx.origin[1] - R))
    return shader.run(shader.internal('bloom_mix'), im, {'strength': pv['strength']}, fx2, grow=R)


def _cube(path):
    """a .cube 3D LUT → (size, its table on this thread's GPU), read once"""
    import kadr_core as kc
    cache = _tl.__dict__.setdefault('luts', {})
    key = (path, os.path.getmtime(path))
    if key not in cache:
        n, rows = 0, []
        for line in open(path, encoding='utf-8', errors='replace'):
            t = line.split()
            if not t or t[0].startswith('#'):
                continue
            if t[0] == 'LUT_3D_SIZE':
                n = int(t[1])
            elif t[0] == 'LUT_1D_SIZE':
                raise shader.ShaderError(f'{path}: это 1D LUT, нужен 3D (.cube с LUT_3D_SIZE)')
            elif t[0][0].isdigit() or t[0][0] in '-.':
                rows.append([float(v) for v in t[:3]])
        if n < 2 or len(rows) != n ** 3:
            raise shader.ShaderError(f'{path}: в файле LUT {len(rows)} строк, для размера {n} нужно {n ** 3}')
        cache.clear()
        cache[key] = (n, kc.upload_plane(np.ascontiguousarray(np.array(rows, np.float32).reshape(n * n * n, 3))))
    return cache[key]


@gpu_effect('lut', {'file': '', 'amount': 1.0})
def lut(im, pv, fx):
    """Цветовая таблица из файла .cube (3D LUT): file — путь рядом с фильмом, amount — сила от 0 до 1. AE: Apply Color LUT, Lumetri"""
    if not pv['file']:
        return im, 0
    n, table = _cube(pv['file'])
    return shader.run(shader.internal('lut'), im, {'size': float(n), 'amount': pv['amount']}, fx, data=table, grow=0)


@gpu_effect('light_wrap', {'radius': 12.0, 'strength': 0.6}, takes_map=True)
def light_wrap(im, pv, fx):
    """Свет фона по краю вырезанного слоя: map — слой фона; его размытый цвет ложится экраном на кромку шириной radius px слоя. AE: Light Wrap после кеинга"""
    import kadr_core as kc
    bg = getattr(fx, 'map', None)
    if bg is None or pv['strength'] <= 0:
        return im, 0
    sig = max(pv['radius'] * fx.scale, 0.3)
    soft = kc.gauss(kc.pm(im, 0), sig, sig)                    # the layer's blurred alpha: 1 inside, falling to the edge
    wrap, _ = shader.run(shader.internal('wrap_edge'), soft, {}, _with(fx, map=kc.gauss(bg, sig, sig), map_origin=(0.0, 0.0)), grow=0, half=False)
    return shader.run(shader.internal('wrap_mix'), im, {'strength': pv['strength']}, _with(fx, map=wrap, map_origin=fx.origin), grow=0)


@gpu_effect('halation', {'radius': 16.0, 'threshold': 0.76, 'knee': 0.16, 'strength': 0.35, 'tint': (255, 76, 28)},
            grow=lambda p, s: 4 * p['radius'] * s)
def halation(im, pv, fx):
    """Тёплый плёночный ореол эмульсии вокруг ярких контрастных мест (красно-оранжевое рассеяние в слое плёнки). AE: Dehancer Halation, FilmConvert"""
    import kadr_core as kc
    if pv['strength'] <= 0:
        return im, 0
    sig = max(pv['radius'] * fx.scale, 0.3)
    R = int(math.ceil(4 * sig)) + 1
    pre, _ = shader.run(shader.internal('bloom_pre'), im, {'threshold': pv['threshold'], 'knee': pv['knee'], 'tint': pv['tint']}, fx, grow=0)
    pm = kc.padded(kc.pm(pre, 0), im.w + 2 * R, im.h + 2 * R, R, R)
    acc = kc.new_img(im.w + 2 * R, im.h + 2 * R, [0.0, 0, 0, 0])
    for m in (0.5, 1.4):
        kc.accumulate(acc, kc.gauss(pm, sig * m, sig * m), 0, 0, True)
    fx2 = _with(fx, map=acc, map_origin=(fx.origin[0] - R, fx.origin[1] - R))
    return shader.run(shader.internal('bloom_mix'), im, {'strength': pv['strength']}, fx2, grow=R)


@gpu_effect('color_match', {'amount': 0.7, 'warmth': 1.0, 'shadow_lift': 0.55, 'radius': 48.0}, takes_map=True)
def color_match(im, pv, fx):
    """Авто-посадка предмета или вырезки по свету и температуре в фоновый кадр (`map: фоновый_слой`): подтягивает уровень чёрного и оттенок освещения комнаты. AE: Lumetri Color Match"""
    import kadr_core as kc
    bg = getattr(fx, 'map', None)
    if bg is None or pv['amount'] <= 0:
        return im, 0
    sig = max(pv['radius'] * fx.k, 2.0)
    amb = kc.gauss(bg, sig, sig)
    return shader.run(shader.internal('color_match'), im, {'amount': pv['amount'], 'warmth': pv['warmth'], 'shadow_lift': pv['shadow_lift']},
                      _with(fx, map=amb, map_origin=(0.0, 0.0)), grow=0)


@gpu_effect('contact_shadow', {'contact': 5.0, 'ambient': 28.0, 'offset': [0.0, 14.0], 'opacity': 0.65, 'color': (0, 0, 0)},
            grow=lambda p, s: int(math.ceil((3 * max(p['contact'], p['ambient']) + max(abs(p['offset'][0]), abs(p['offset'][1]))) * s)) + 4)
def contact_shadow(im, pv, fx):
    """Двухкомпонентная физическая тень предмета: плотная узкая контактная тень у точки опоры (`contact` px) + мягкая широкая рассеянная (`ambient` px со сдвигом `offset`). Убирает эффект парящего стикера"""
    import kadr_core as kc
    if pv['opacity'] <= 0:
        return im, 0
    cs = max(pv['contact'] * fx.scale, 0.4)
    as_ = max(pv['ambient'] * fx.scale, 0.8)
    dx, dy = pv['offset'][0] * fx.scale, pv['offset'][1] * fx.scale
    R = int(math.ceil(3 * max(cs, as_) + max(abs(dx), abs(dy)))) + 4
    pm = kc.padded(kc.pm(im, 0), im.w + 2 * R, im.h + 2 * R, R, R)
    sh = kc.new_img(im.w + 2 * R, im.h + 2 * R, [0.0, 0, 0, 0])
    kc.accumulate(sh, kc.gauss(pm, cs, cs, dx * 0.2, dy * 0.2), 0, 0, True)
    kc.accumulate(sh, kc.gauss(pm, as_, as_, dx, dy), 0, 0, True)
    fx2 = _with(fx, map=sh, map_origin=(fx.origin[0] - R, fx.origin[1] - R))
    return shader.run(shader.internal('contact_mix'), im, {'color': pv['color'], 'opacity': pv['opacity'] * 0.6}, fx2, grow=R)


@gpu_effect('rim_light', {'angle': -35.0, 'width': 8.0, 'softness': 10.0, 'strength': 0.85, 'color': (255, 255, 255)})
def rim_light(im, pv, fx):
    """Направленный студийный контровой свет по внутренней кромке вырезки (`cutout: true`), предмета или текста: сажает слой в освещение сцены без вылета за его альфу. AE: Layer Style Inner Glow (Edge) / Rim Light"""
    import kadr_core as kc
    if pv['strength'] <= 0 or (pv['width'] <= 0 and pv['softness'] <= 0):
        return im, 0
    rad = math.radians(pv['angle'])
    dx = -math.cos(rad) * pv['width'] * fx.scale
    dy = -math.sin(rad) * pv['width'] * fx.scale
    sig = max(pv['softness'] * fx.scale * 0.5, 0.4)
    shifted = kc.gauss(kc.pm(im, 0), sig, sig, dx, dy)
    fx2 = _with(fx, map=shifted, map_origin=fx.origin)
    return shader.run(shader.internal('rim_mix'), im, {'color': pv['color'], 'strength': pv['strength']}, fx2, grow=0)


@gpu_effect('alpha_stroke', {'width': 6.0, 'color': (255, 255, 255), 'opacity': 1.0, 'softness': 0.0},
            grow=lambda p, s: int(math.ceil((max(0.0, p['width']) + 3 * max(0.0, p['softness'])) * s)) + 3)
def alpha_stroke(im, pv, fx):
    """Контурная обводка вокруг альфа-канала любого слоя (вырезанный человек, PNG-предмет, коллаж, штамп, титр) с точным сглаживанием углов. AE: Layer Style Stroke"""
    import kadr_core as kc
    w_px = max(0.0, pv['width'] * fx.scale)
    if pv['opacity'] <= 0 or w_px <= 1e-4:
        return im, 0
    pm0 = kc.pm(im, 0)
    grown = kc.spread(pm0, float(w_px))
    g_sp = int(math.ceil(w_px)) + 1
    soft_px = max(0.0, pv['softness'] * fx.scale)
    R_blur = int(math.ceil(3 * soft_px)) + 1 if soft_px > 0.25 else 0
    if R_blur > 0:
        grown = kc.gauss(kc.padded(grown, grown.w + 2 * R_blur, grown.h + 2 * R_blur, R_blur, R_blur), soft_px, soft_px)
    R = g_sp + R_blur
    fx2 = _with(fx, map=grown, map_origin=(fx.origin[0] - R, fx.origin[1] - R))
    return shader.run(shader.internal('stroke_mix'), im, {'color': pv['color'], 'opacity': pv['opacity']}, fx2, grow=R)


@gpu_effect('inner_shadow', {'blur': 12.0, 'offset': [0.0, 5.0], 'choke': 0.0, 'opacity': 0.65, 'color': (0, 0, 0)})
def inner_shadow(im, pv, fx):
    """Внутренняя физическая тень внутри альфа-канала слоя: создаёт глубину утопленного окна, выреза в бумаге или вдавленной плашки. AE: Layer Style Inner Shadow"""
    import kadr_core as kc
    if pv['opacity'] <= 0:
        return im, 0
    choke_px = max(0.0, pv['choke'] * fx.scale)
    base = kc.pm(im, 0)
    g_sp = 0
    if choke_px >= 1e-4:
        base = kc.spread(base, float(-choke_px))
        g_sp = int(math.ceil(choke_px)) + 1
    sig = max(pv['blur'] * fx.scale * 0.5, 0.35)
    dx, dy = pv['offset'][0] * fx.scale, pv['offset'][1] * fx.scale
    blurred = kc.gauss(base, sig, sig, dx, dy)
    fx2 = _with(fx, map=blurred, map_origin=(fx.origin[0] - g_sp, fx.origin[1] - g_sp))
    return shader.run(shader.internal('inner_shadow'), im, {'color': pv['color'], 'opacity': pv['opacity']}, fx2, grow=0)


@gpu_effect('bevel', {'depth': 4.0, 'softness': 3.0, 'angle': -45.0, 'highlight': 0.55, 'shadow': 0.50,
                      'highlight_color': (255, 255, 255), 'shadow_color': (0, 0, 0)})
def bevel(im, pv, fx):
    """Физическая микро-фаска и рельеф по кромке любого слоя (светлая грань со стороны источника света `angle` и теневая с обратной): даёт плоским объектам материальную толщину. AE: Layer Style Bevel & Emboss"""
    import kadr_core as kc
    if (pv['highlight'] <= 0 and pv['shadow'] <= 0) or pv['depth'] <= 0:
        return im, 0
    rad = math.radians(pv['angle'])
    sig = max((pv['depth'] * 0.55 + pv['softness'] * 0.5) * fx.scale, 0.6)
    hmap = kc.gauss(kc.pm(im, 0), sig, sig)
    step_px = max(0.75, pv['depth'] * fx.scale * 0.5)
    fx2 = _with(fx, map=hmap, map_origin=fx.origin)
    return shader.run(shader.internal('bevel'), im, {
        'step_px': step_px, 'dir_x': math.cos(rad), 'dir_y': math.sin(rad),
        'highlight': pv['highlight'], 'shadow': pv['shadow'],
        'highlight_color': pv['highlight_color'], 'shadow_color': pv['shadow_color'],
    }, fx2, grow=0)


@gpu_effect('unsharp_mask', {'amount': 0.8, 'radius': 2.0, 'threshold': 0.03})
def unsharp_mask(im, pv, fx):
    """Оптическая резкость и микроконтраст деталей (глаза, волосы, фактура бумаги/предметов) с порогом защиты гладкой кожи и шума threshold. AE: Unsharp Mask / DaVinci Midtone Detail"""
    import kadr_core as kc
    if pv['amount'] <= 0 or pv['radius'] <= 0:
        return im, 0
    sig = max(pv['radius'] * fx.scale, 0.35)
    soft = kc.gauss(kc.pm(im, 0), sig, sig)
    fx2 = _with(fx, map=soft, map_origin=fx.origin)
    return shader.run(shader.internal('unsharp'), im, {'amount': pv['amount'], 'threshold': pv['threshold']}, fx2, grow=0)


@gpu_effect('directional_blur', {'angle': 0.0, 'length': 20.0},
            grow=lambda p, s: int(math.ceil(3 * max(0.0, p['length']) * 0.5 * s)) + 3)
def directional_blur(im, pv, fx):
    """Хлёсткий направленный смаз движения строго вдоль любого угла angle (в градусах: 0 — вправо, 90 — вниз) на длину length px слоя. AE: Directional Blur"""
    import kadr_core as kc
    sig = max(0.0, pv['length']) * 0.5 * fx.scale
    if sig <= 0.25:
        return im, 0
    R = int(math.ceil(3 * sig)) + 2
    rad = math.radians(pv['angle'])
    pm = kc.padded(kc.pm(im, 0), im.w + 2 * R, im.h + 2 * R, R, R)
    blurred = kc.gauss_dir(pm, float(sig), float(math.cos(rad)), float(math.sin(rad)), 0.0, 0.0, False)
    return kc.pm(blurred, 1), R
