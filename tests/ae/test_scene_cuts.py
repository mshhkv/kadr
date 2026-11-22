"""A camera cut inside one scene3d layer: the frame a cut falls into shows one shot, never both. The camera's last key
of the old shot is held 2 ms before the cut and the new shot starts on the cut. Before
the fix every sample of that frame past c − 0.6 ms read the new shot's keys (a key reads 0.6 ms late), and the frame came
out as both shots laid over each other — a ghost frame. A cut within 0.6 ms of a frame's own time still belongs to that
frame. python tests/ae/test_scene_cuts.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from kadr.doc import Film
from kadr.gpu import GpuRenderer

bad = []


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


FPS = 60
RED, BLUE = [-200, 0, 0], [200, 0, 0]          # shot A looks at a red wall, shot B at a blue one


def film(cut):
    cam = lambda at: [at[0], 0, 120]
    keys = lambda a, b: {0: {'v': a, 'ease': 'hold'}, round(cut - .002, 3): {'v': a, 'ease': 'hold'}, cut: {'v': b, 'ease': 'hold'}}
    scene = dict(camera=dict(position=cam(RED), look_at=RED, fov=30), lights=[], look={'raw': True, 'glow': 0, 'shutter': .5},
                 nodes=[{'id': 'r', 'shape': 'plane', 'size': [150, 150], 'position': RED, 'color': '#ff0000', 'unlit': True},
                        {'id': 'b', 'shape': 'plane', 'size': [150, 150], 'position': BLUE, 'color': '#0000ff', 'unlit': True}])
    camera = dict(position=keys(cam(RED), cam(BLUE)), look_at=keys(RED, BLUE))     # the layer's own camera, as a film moves it
    return Film(data={'film': {'size': [64, 64], 'fps': FPS, 'duration': 2, 'background': '#000000'},
                      'layers': [dict(id='s', type='scene3d', scene=scene, samples=16, camera=camera, cuts=[cut])]})


def share(img):
    """the frame's red and blue: (share of red among red + blue)"""
    c = img[16:48, 16:48].reshape(-1, 3).astype(float)
    r, b = c[:, 0].sum(), c[:, 2].sum()
    return r / max(r + b, 1)


# a cut 4 ms into frame 60: the frame's shutter (8.3 ms) crosses it
f = film(1.004)
g = GpuRenderer(f)
s59, s60, s61 = (share(g.frame_u8(i / FPS + 1e-3)) for i in (59, 60, 61))
ok('кадр, в который попала склейка, — целиком старый план', s60 > .97, f'красного {s60:.3f}')
ok('следующий кадр — целиком новый план', s61 < .03, f'красного {s61:.3f}')
ok('кадр до склейки — старый план', s59 > .97, f'красного {s59:.3f}')

# a cut written on frame 60 and rounded to 1 ms just after it: the frame itself is the new shot
f = film(1.0003)
g = GpuRenderer(f)
s59, s60 = (share(g.frame_u8(i / FPS + 1e-3)) for i in (59, 60))
ok('склейка на самом кадре (округлена на 0,3 мс позже) — кадр уже новый план', s60 < .03, f'красного {s60:.3f}')
ok('кадр перед ней — старый план', s59 > .97, f'красного {s59:.3f}')

print('ВСЁ СХОДИТСЯ' if not bad else f'ПРОВАЛЕНО {len(bad)}: {bad}')
sys.exit(1 if bad else 0)
