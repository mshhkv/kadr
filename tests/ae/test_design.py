"""Design frames rebuilt by Figma's numbers: a paragraph text box (wrapping, vertical alignment, Figma's line box),
spans of a text (underline with skip-ink, colour), Figma's Star, and exact colours with the dither off.
python tests/ae/test_design.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from kadr.doc import Film, DocError
from kadr.render import Renderer, to_u8, content_size, text_layout, text_lines, text_wrapped, face, underline_metrics
from kadr.gpu import GpuRenderer

bad = []
BG, INK = (245, 241, 238), (79, 0, 20)


def film(layers, **f):
    return Film(data={'film': dict({'size': [480, 320], 'fps': 25, 'duration': 1, 'background': '#f5f1ee', 'dither': False}, **f), 'layers': layers})


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


def refused(layers, word, **f):
    try:
        film(layers, **f)
        return False, 'документ принят'
    except DocError as e:
        return word in str(e), str(e).splitlines()[0][:110]


def frames(f, t=0.0):
    return to_u8(Renderer(f).frame(t), f.dither).astype(int), GpuRenderer(f).frame_u8(t).astype(int)


TEXT = 'Typography gently quietly jumps over the lazy grey dog'
f0 = face('Inter')
asc, desc = f0.ascender / f0.units_per_EM * 30, -f0.descender / f0.units_per_EM * 30

# 1. without a box the layout is what it always was
g, (w, h) = text_layout('Inter', 30, 'one\ntwo lines', 'center', 1.2)
ok('без box: высота — от верха первой строки до низа последней', abs(h - (asc + desc + 36)) < 1e-9, f'{h:.3f}')
ok('без box: базовые линии там же, где всегда', abs(g[0][2] - asc) < 1e-9 and abs(g[-1][2] - (asc + 36)) < 1e-9)

# 2. wrapping: every line fits the box, a word wider than it stays whole, a line break still breaks, indices are kept
wr = text_wrapped('Inter', 30, TEXT + '\nnext', 0.0, '', 240.0)
runs, lines, (bw, bh) = text_lines('Inter', 30, TEXT + '\nnext', 'center', 1.2, 0.0, '', (240.0, None), 'top')
ok('перенос: та же длина текста (индексы букв не сдвигаются)', len(wr) == len(TEXT) + 5 and wr.replace('\n', ' ') == (TEXT + ' next'))
ok('перенос: каждая строка входит в ширину рамки', all(lw <= 240 + 1e-6 for _, lw, _ in lines), str([round(lw) for _, lw, _ in lines]))
ok('перенос: строк больше одной, явный перенос остался', len(lines) >= 4 and wr.endswith('\nnext'), repr(wr))
long = text_wrapped('Inter', 30, 'a Typographically b', 0.0, '', 60.0)
ok('слово шире рамки стоит целым на своей строке', long.split('\n') == ['a', 'Typographically', 'b'], repr(long))
ok('рамка без высоты — по строкам: n × line_height × size', abs(bh - len(lines) * 36) < 1e-9)

# 3. Figma's line box and vertical alignment
for va, top in (('top', 0.0), ('middle', (200 - 2 * 43) / 2), ('bottom', 200 - 2 * 43)):
    _, ln, wh = text_lines('Inter', 40, 'ab\ncd', 'left', 43 / 40, 0.0, '', (300.0, 200.0), va)
    want = [top + i * 43 + (43 - (asc + desc) * 4 / 3) / 2 + asc * 4 / 3 for i in range(2)]
    ok(f'valign {va}: базовые линии по модели строк Figma/CSS', all(abs(b - x) < 1e-9 for (_, _, b), x in zip(ln, want)) and wh == (300.0, 200.0),
       str([round(b, 2) for _, _, b in ln]))
f = film([dict(id='p', type='text', text=TEXT, font='Inter', size=30, line_height='36px', box=[240, 200], valign='middle')])
L = f.layers[0]
ok('line_height «36px» — это 36 / size', abs(L['line_height'] - 1.2) < 1e-12)
ok('размер слоя с рамкой — сама рамка', content_size(f, L) == (240.0, 200.0))
ok('line_height «90%» — это 0.9', abs(film([dict(id='p', type='text', text='a', font='Inter', size=30, line_height='90%')]).layers[0]['line_height'] - 0.9) < 1e-12)
for what, lay, word in (('line_height словом', dict(line_height='tall'), 'line_height'), ('box одним числом', dict(box=240), 'box'),
                        ('valign не из списка', dict(box=[240, 100], valign='center'), 'valign'),
                        ('span, которого нет в тексте', dict(spans=[{'match': 'nothing'}]), 'нет в тексте'),
                        ('nth больше, чем вхождений', dict(spans=[{'match': 'gently', 'nth': 2}]), 'nth'),
                        ('шрифт у части текста (пока не умеет)', dict(spans=[{'match': 'gently', 'font': 'Inter-Bold'}]), 'пока не умеет'),
                        ('лишнее поле подчёркивания', dict(spans=[{'match': 'gently', 'underline': {'width': 2}}]), 'underline')):
    r, note = refused([dict(id='p', type='text', text=TEXT, font='Inter', size=30, **lay)], word)
    ok(f'ошибка словами: {what}', r, note)

# 3b. a box lower than its wrapped lines: check names it (the lines below the box are cut, Figma would let them spill)
from kadr.check import run as check_run
low = film([dict(id='low', type='text', text=TEXT, font='Inter', size=30, line_height='36px', box=[240, 36])])
msgs = [x for x in check_run(low) if 'не влез в рамку' in str(getattr(x, 'msg', x))]
ok('check: текст не влез в рамку box — ошибка с числом строк', len(msgs) == 1 and getattr(msgs[0], 'level', '') == 'error', str(msgs[:1])[:160])
fits = film([dict(id='fit', type='text', text=TEXT, font='Inter', size=30, line_height='36px', box=[240, 200])])
ok('check: влезло — молчит', not [x for x in check_run(fits) if 'не влез в рамку' in str(getattr(x, 'msg', x))])

# 4. the placement: anchor [0, 0] puts the box's top left corner at `position`, as Figma's X and Y
f = film([dict(id='p', type='text', text='Hamburg', font='Inter', size=40, line_height='48px', box=[300, 48], align='left', anchor=[0, 0], position=[50, 100], color='#4f0014')])
a, b = frames(f)
ink = np.where((a != BG).any(2))
_, ln, _ = text_lines('Inter', 40, 'Hamburg', 'left', 1.2, 0.0, '', (300.0, 48.0), 'top')
ok('рамка встала левым верхним углом в position', abs(ink[1].min() - 50) <= 3 and ink[0].min() >= 100 and ink[0].max() <= 100 + 48, f'чернила x {ink[1].min()}, y {ink[0].min()}…{ink[0].max()}')
ok('ровный фон без шума: один цвет на обоих движках (dither: false)', len(np.unique(a[250:].reshape(-1, 3), axis=0)) == 1 and (a[250:] == BG).all() and (b[250:] == BG).all())
d = film([dict(id='s', type='solid', color='#f5f1ee', size=[480, 320])], dither=True)
ok('по умолчанию шум остался (видео без полос)', len(np.unique(frames(d)[0].reshape(-1, 3), axis=0)) > 1)
ok('dither — да или нет, словами', refused([], 'dither', dither='no')[0])

# 5. an underline: the font's thickness rounded, centred where the font puts it, snapped to pixels, cut around descenders
lay = dict(id='u', type='text', text='gently jumpy', font='Inter', size=40, line_height='48px', box=[400, 48], align='left', anchor=[0, 0],
           position=[40, 100], color='#4f0014', spans=[{'match': 'gently jumpy', 'underline': True}])
a, b = frames(film([lay]))
top, th = underline_metrics('Inter', 40, {'thickness': None, 'offset': None})
base = 100 + (48 - (asc + desc) * 4 / 3) / 2 + asc * 4 / 3
want = round(base + top)
rows = [y for y in range(140, 170) if ((a[y, 40:440] == INK).all(1)).sum() > 100]
ok('толщина — из шрифта, округлена до пикселя (Inter 40: 3 px)', th == 3.0 and len(rows) == 3, f'строки {rows}')
ok('линия на месте шрифта, прижата к пикселям', rows and rows[0] == want, f'{rows[:1]} при ожидаемой {want}')
row = (a[rows[1], 40:440] == INK).all(1) if rows else np.zeros(400, bool)
runs_ = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
ok('пропуски у нижних выносных (g, j, y, p): линия прервана не меньше пяти раз', len(runs_) // 2 >= 6, f'{len(runs_) // 2} кусков')
glyph = a[rows[1], 40:440].copy() if rows else None
ok('подчёркивание одинаково на обоих движках', np.abs(a - b).max() <= 1, f'разница до {np.abs(a - b).max()}')
plain = dict(lay, spans=[{'match': 'gently jumpy', 'underline': {'skip_ink': False}}])
c = frames(film([plain]))[0]
ok('skip_ink: false — линия сплошная', rows and ((c[rows[1], 40:440] == INK).all(1) | (c[rows[1], 40:440] != BG).any(1)).sum() > row.sum())
tk = frames(film([dict(lay, spans=[{'match': 'gently', 'underline': {'thickness': 5, 'offset': 8}}])]))[0]
rows5 = [y for y in range(140, 175) if ((tk[y, 40:440] == INK).all(1)).sum() > 60]
ok('свои thickness и offset', rows5 == list(range(round(base + 8), round(base + 8) + 5)), f'{rows5}')

# 6. it is the text's own coverage: turned, faded, animated — it goes with the letters, the same on both renderers
for what, extra in (('повёрнутый', dict(rotation=12)), ('полупрозрачный', dict(opacity=0.5)), ('в 3D-наклоне', dict(rotation_y=35)),
                    ('с аниматором по буквам', dict(animate={'by': 'letters', 'stagger': 0.02, 'from': {'y': 30, 'opacity': 0}, 'dur': 0.3}))):
    f = film([dict(lay, **extra)])
    a, b = frames(f, 0.2)
    ok(f'подчёркивание у текста: {what} — движки сходятся', (np.abs(a - b) > 3).mean() < 0.005, f'{(np.abs(a - b) > 3).mean() * 100:.2f} %')
a = frames(film([dict(lay, animate={'by': 'letters', 'stagger': 0.02, 'from': {'y': 30, 'opacity': 0}, 'dur': 0.3})]), 0.9)[0]
r0, _, _ = text_lines('Inter', 40, 'gently jumpy', 'left', 1.2, 0.0, '', (400.0, 48.0), 'top')
sx0, sx1 = (40 + r0[0][j][1] for j in (6, 7))                 # the space between the words (its right part: skip-ink of «j»)
ok("после аниматора линия целая и под пробелом", ((a[143:148, int(sx0) + 1:int(sx0) + 6] != BG).any(2).sum(0) >= 3).all(), f'x {sx0:.1f}…{sx1:.1f}')
col = frames(film([dict(lay, spans=[{'match': 'jumpy', 'color': '#c0392b', 'underline': True}])]))[0]
ok('часть текста своим цветом, линия тем же цветом', ((col == (192, 57, 43)).all(2)).sum() > 300)

# 7. Figma's Star fills its box: a 4-point one reaches all four sides; ratio makes the rays thicker
for n, ratio in ((4, 0.15), (5, 0.382), (6, 0.5)):
    a, b = frames(film([dict(id='s', type='shape', shape='star', count=n, ratio=ratio, size=[100, 80], position=[100, 100], fill='#4f0014')]))
    m = (a != BG).any(2)
    ys, xs = np.where(m)
    ok(f'звезда {n} лучей встаёт в свою рамку 100×80', abs(xs.min() - 100) <= 1 and abs(xs.max() - 199) <= 1 and abs(ys.min() - 100) <= 1 and abs(ys.max() - 179) <= 1,
       f'x {xs.min()}…{xs.max()}, y {ys.min()}…{ys.max()}')
    ok(f'звезда {n} лучей одинакова на обоих движках', np.abs(a - b).max() <= 1)
thin = (frames(film([dict(id='s', type='shape', shape='star', count=4, ratio=0.1, size=[60, 60], position=[100, 100], fill='#4f0014')]))[0] != BG).any(2).sum()
fat = (frames(film([dict(id='s', type='shape', shape='star', count=4, ratio=0.4, size=[60, 60], position=[100, 100], fill='#4f0014')]))[0] != BG).any(2).sum()
ok('ratio толще — лучи толще', fat > 2 * thin, f'{thin} → {fat} точек')
ok('ratio вне 0…1 назван ошибкой', refused([dict(id='s', type='shape', shape='star', ratio=1.5)], 'ratio')[0])
ok('count у звезды — целое от 3', refused([dict(id='s', type='shape', shape='star', count=2)], 'count')[0])

print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
