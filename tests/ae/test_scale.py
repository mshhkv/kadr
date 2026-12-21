"""Known answers for a frame drawn at a scale (render --scale 0.5, the draft): the half-size frame is the full frame made
smaller — with nested comps too (a comp used to come out twice as large at k ≠ 1: s / k in draw_comp), on both renderers.
python tests/ae/test_scale.py"""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import yaml
from PIL import Image
from kadr.doc import Film
from kadr.render import Renderer, to_u8
from kadr.gpu import GpuRenderer

bad = []
D = tempfile.mkdtemp()
inner = [dict(id='card', type='shape', shape='rect', size=[300, 180], radius=24, anchor='center', position={0: [200, 300], 1: [440, 300]}, fill='#e3141c'),
         dict(id='word', type='text', text='KADR', font='Inter-Bold', size=90, color='#ffffff', position=[320, 120])]
DOC = {'film': {'size': [640, 480], 'fps': 25, 'duration': 1.2, 'background': '#101418'}, 'layers': [
    dict(id='ground', type='solid', color='#203050', size=[640, 480], position=[320, 240]),
    dict(id='grain', type='noise', opacity=0.08),                                   # a noise layer at k = 0.5 once failed: float sizes
    dict(id='scene', type='comp', size=[640, 480], position=[320, 240], scale={0: 1.0, 1.2: 1.06}, layers=inner),
    dict(id='turned', type='comp', size=[640, 480], position=[330, 250], scale=0.4, rotation=12, layers=[dict(inner[0], id='c2'), dict(inner[1], id='w2')])]}
Y = os.path.join(D, 'f.yaml')
yaml.safe_dump(DOC, open(Y, 'w'), allow_unicode=True)


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


for name, full, half in (('эталонный рендер', lambda: to_u8(Renderer(Film(Y)).frame(0.6)), lambda: to_u8(Renderer(Film(Y), 0.5).frame(0.6))),
                         ('видеокарта', lambda: GpuRenderer(Film(Y)).frame_u8(0.6), lambda: GpuRenderer(Film(Y), 0.5).frame_u8(0.6))):
    F, h = full(), half().astype(int)
    small = np.asarray(Image.fromarray(F).resize((h.shape[1], h.shape[0]), Image.LANCZOS)).astype(int)
    d = np.abs(h - small).mean()
    ok(f'кадр в половину размера = полный кадр, уменьшенный ({name})', h.shape == (240, 320, 3) and d < 3,
       f'{h.shape[1]}×{h.shape[0]}, средняя разница {d:.2f} из 255 (вложенная сцена вдвое больше дала бы десятки)')

print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
