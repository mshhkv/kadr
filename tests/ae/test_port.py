"""What the arsenal of 21–29.12.2026 broke when it came and must not break again: finished films keep their sound and colour,
a frame does not depend on the frames drawn before it, nothing steps, pops or flickers.  python tests/ae/test_port.py"""
import math, os, shutil, sys, tempfile, wave
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from kadr.doc import Film, DocError
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer
from kadr import audio, avatar, check, puppet

D, bad = tempfile.mkdtemp(prefix='kadr_port_'), []


def ok(name, cond, note=''):
    print(('OK   ' if cond else 'FAIL ') + name + (f': {note}' if note else ''))
    if not cond:
        bad.append(name)


def said(d):
    try:
        Film(data=d)
        return ''
    except DocError as e:
        return str(e)


def wav(name, x):
    p = os.path.join(D, name)
    with wave.open(p, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return p


db = lambda x: 10 * math.log10(float((x ** 2).mean()) + 1e-12)
FILM = {'size': [320, 320], 'fps': 25, 'duration': 2.0, 'background': '#203040', 'root': D}

# ---- sound
n = np.random.default_rng(1).normal(0, .1, 48000 * 8)
take = wav('take.wav', np.concatenate([n, n * .1]))
two = lambda **kw: audio.mix(Film(data={'film': {**FILM, 'duration': 12, 'audio': [
    {'src': take, 'role': 'voice', 'from': 9, 'to': 15, 'at': 0, 'loudness': -16, **kw}, {'src': take, 'role': 'voice', 'from': 1, 'to': 7, 'at': 6, 'loudness': -16, **kw}]}, 'layers': []}))
a, b = two(), two(loudness_of='part')
gap = lambda x: db(x[7 * 48000:11 * 48000]) - db(x[48000:5 * 48000])
ok('громкость считается по всему файлу: куски одного дубля держат свой баланс', abs(gap(a) - 20) < .5, f'тихий кусок тише на {gap(a):.1f} дБ')
ok('loudness_of: part — по звучащему куску', abs(gap(b)) < .5, f'{gap(b):.1f} дБ')
hit = np.zeros(48000 * 2); hit[48000:48200] = .9
F = Film(data={'film': {**FILM, 'loudness': None, 'audio': [{'src': wav('hit.wav', hit), 'role': 'fx', 'peak_at': 1.5, 'speed': 2, 'loudness': None}]}, 'layers': []})
at = float(np.argmax(np.abs(audio.mix(F)[:, 0])) / 48000)
ok('peak_at учитывает speed', abs(at - 1.5) < .02, f'пик на {at:.3f} с')
F = Film(data={'film': {**FILM, 'duration': 4}, 'layers': [{'id': 'v', 'type': 'video', 'src': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clip.mp4'), 'time': {0: {'v': 0, 'arc': .2}, 1: .5}}]})
ok('клип с дугой на Time Remap не роняет звук', isinstance(audio.remap_audio_segments(F.layers[0], 5.0), list))

# ---- a puppet
im = Image.new('RGBA', (240, 300), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
d.rounded_rectangle([80, 90, 160, 290], 20, fill=(30, 120, 90, 255)); d.ellipse([85, 10, 155, 90], fill=(230, 180, 150, 255)); d.line([(150, 120), (230, 120)], fill=(235, 90, 70, 255), width=22)
for k in range(8):
    d.line([(82, 100 + 22 * k), (158, 100 + 22 * k)], fill=(250, 250, 250, 255), width=3)
im.save(os.path.join(D, 'man.png'))
PINS = {'head': {'at': [120, 50], 'to': {0: [120, 50], 20: [140, 50]}}, 'hip': {'at': [120, 280]}, 'shoulder': {'at': [150, 120]}, 'wrist': {'at': [225, 120], 'to': {0: [225, 120], 20: [215, 160]}}}
man = lambda **kw: {'id': 'm', 'type': 'puppet', 'src': 'man.png', 'position': [160, 160], 'pins': PINS, **kw}
for name, kw in (('rigid', {'rigid': [{'pins': ['head'], 'radius': 40}]}), ('limbs', {'limbs': [{'id': 'arm', 'pins': ['shoulder', 'wrist'], 'pivot': 'shoulder', 'width': 30}]})):
    doc = {'film': {**FILM, 'duration': 20, 'motion_blur': True}, 'layers': [man(**kw)]}
    walk = GpuRenderer(Film(data=doc))
    seq = [walk.frame_u8(5 + k / 25).astype(int) for k in range(12)]
    alone = GpuRenderer(Film(data=doc)).frame_u8(5 + 11 / 25).astype(int)
    ok(f'{name}: кадр не зависит от того, какие кадры рисовались до него', np.array_equal(seq[-1], alone), f'разница {np.abs(seq[-1] - alone).max()}')
    mv = [float(np.abs(y - x).mean()) for x, y in zip(seq, seq[1:])]
    ok(f'{name}: медленное движение идёт в каждом кадре, а не ступеньками', min(mv) > 0 and max(mv) < 4 * min(mv), f'{min(mv):.4f}…{max(mv):.4f}')
F = Film(data={'film': FILM, 'layers': [man(limbs=[{'id': 'arm', 'pins': ['shoulder', 'wrist'], 'pivot': 'shoulder', 'width': 30}], rigid=[{'pins': ['wrist'], 'radius': 18}])]})
ok('жёсткая зона на булавке отрезанной руки действует на руку', bool(avatar.limb_rig_of(F.layers[0])['limbs'][0]['L']['rigid']))
F = Film(data={'film': {**FILM, 'duration': 60}, 'layers': [man(chains=[{'id': 'c', 'pins': ['shoulder', 'wrist'], 'stiffness': 60, 'damping': 4}])]})
L = F.layers[0]
p1 = puppet.targets(L, 50.0, F)
puppet.targets(L, 55.0, F)
kept = len(L['_chain_snaps'])
p2 = puppet.targets(L, 50.0, F)
G = Film(data={'film': {**FILM, 'duration': 60}, 'layers': [man(chains=[{'id': 'c', 'pins': ['shoulder', 'wrist'], 'stiffness': 60, 'damping': 4}])]})
ok('цепочка через 50 с: шаг назад не пересчитывает её заново и даёт то же самое', kept > 700 and np.array_equal(p1, p2) and np.array_equal(p1, puppet.targets(G.layers[0], 50.0, G)), f'снимков {kept}')

# ---- shapes, svg, glass
sq = {'film': FILM, 'layers': [{'id': 's', 'type': 'shape', 'shape': 'rect', 'size': [80, 80], 'radius': 12, 'fill': '#ffffff', 'position': [160, 160], 'anchor': {0: [0, 0], 1: [80, 80]}}]}
g, c = GpuRenderer(Film(data=sq)), Renderer(Film(data=sq))
g.frame_u8(0.0); c.frame(0.0)
ok('анимированный anchor фигуры живёт на обоих рендерерах', np.abs(g.frame_u8(0.8).astype(int) - to_u8(c.frame(0.8)).astype(int)).max() <= 3 and not np.array_equal(g.frame_u8(0.0), g.frame_u8(0.8)))
open(os.path.join(D, 'i.svg'), 'w').write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="a"><stop stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient></defs><rect x="10" y="10" width="80" height="80" rx="14" fill="url(#a)"/></svg>')
F = Film(data={'film': FILM, 'layers': [{'id': 'i', 'type': 'svg', 'src': 'i.svg', 'size': [200, 200], 'position': [160, 160], 'trim': {0: [0, 0], 1: [0, 1], 'ease': 'linear'}}]})
r = Renderer(F)
fr = [to_u8(r.frame(t)).astype(int) for t in (.92, .96, .999, 1.04)]
st = [float(np.abs(y - x).mean()) for x, y in zip(fr, fr[1:])]
ok('рисунок SVG с градиентом дорисовывается без скачка в последнем кадре', st[-1] < 1.0 and st[-1] < max(st[0], st[1]) + .5, ' '.join(f'{v:.2f}' for v in st))
dots = Image.new('RGB', (320, 320), (0, 0, 0)); dd = ImageDraw.Draw(dots)
for x in range(20, 320, 40):
    for y in range(20, 320, 40):
        dd.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255))
dots.save(os.path.join(D, 'dots.png'))
F = Film(data={'film': {**FILM, 'fps': 50}, 'layers': [{'id': 'p', 'type': 'image', 'src': 'dots.png', 'size': [320, 320], 'position': [160, 160], 'effects': [{'type': 'lens_blur', 'radius': {0: 8, 2: 14, 'ease': 'linear'}}]}]})
g = GpuRenderer(F)
fr = [g.frame_u8(.2 + k / 50).astype(int) for k in range(40)]
st = [float(np.abs(y - x).mean()) for x, y in zip(fr, fr[1:])]
ok('lens_blur с растущим радиусом не мерцает: каждый кадр меняется одинаково мало', max(st) < 2.5 * float(np.median(st)), f'середина {np.median(st):.3f}, наибольший {max(st):.3f}')
from kadr import shatter
F = Film(data={'film': {**FILM, 'size': [640, 640]}, 'layers': [{'id': 'p', 'type': 'image', 'src': 'dots.png', 'size': [320, 320], 'scale': 1.6, 'position': [320, 320], 'shatter': {'at': .5, 'pieces': 12}}]})
made, build = [], shatter._build_shatter_plan
shatter._build_shatter_plan = lambda *a, **k: made.append(1) or build(*a, **k)
r = Renderer(F)
for k in range(5):
    r.frame(.6 + k / 25)
shatter._build_shatter_plan = build
ok('осколки считаются один раз на масштаб, а не каждый кадр', len(made) <= 2, f'построений {len(made)} за 5 кадров')

# ---- words said when something cannot be done
json_ = os.path.join(D, 'w.json'); open(json_, 'w').write('[{"word": "раз", "start": 0.1, "end": 0.4}, {"word": "два", "start": 2.1, "end": 2.4}]')
clip = {'id': 'v', 'type': 'video', 'src': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clip.mp4')}
ok('words_of со временем, которого он не понимает, — ошибка, а не съехавшие субтитры', 'words_of' in said({'film': {**FILM, 'words': json_, 'words_of': 'v'}, 'layers': [{**clip, 'in': 'word:раз'}]}))
F = Film(data={'film': {**FILM, 'words': json_, 'words_of': 'v'}, 'layers': [{**clip, 'in': 1.0, 'segments': [[0, .5], [2, 2.5]]}]})
ok('words_of переносит слова на склейку', [round(w[1], 2) for w in F.words] == [1.1, 1.6], str([w[1] for w in F.words]))
ok('event: в film.duration — сказано почему нельзя', 'раньше событий' in said({'film': {**FILM, 'duration': 'event:x', 'events': {'x': 1}}, 'layers': []}))
T = lambda **kw: {'film': FILM, 'layers': [{'id': 't', 'type': 'text', 'font': 'Inter-Bold', 'size': 30, 'color': '#ffffff', 'text': 'первое слово и второе слово', 'position': [160, 160], **kw}]}
ok('box и max_width вместе — ошибка', 'max_width' in said(T(max_width=200, box=[200, 'auto'])))
g = GpuRenderer(Film(data=T(max_width=200, spans=[{'match': 'слово и второе', 'color': '#ff3030', 'underline': True}]))).frame_u8(.5).astype(int)
ok('spans находит часть текста и через перенос строки max_width', int(((g[..., 0] > 200) & (g[..., 1] < 90)).sum()) > 200)

shutil.rmtree(D, ignore_errors=True)
print()
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
