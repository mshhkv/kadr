"""Known answers for named curves: the Back family (overshoot, like AE's «Back» / easings.net) and that a curve name
written on one key is checked like the default one. python tests/ae/test_ease.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import yaml
from kadr.doc import Film, DocError, ease

bad = []


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


def near(a, b, e=1e-3): return abs(a - b) < e


# easings.net values (c1 = 1.70158)
ok('outBack ends', near(ease(0, 'outBack'), 0) and near(ease(1, 'outBack'), 1))
ok('outBack overshoots ~10 %', near(max(ease(i / 200, 'outBack') for i in range(201)), 1.1, 2e-3))
ok('outBack(0.5)', near(ease(0.5, 'outBack'), 1.0877, 1e-3), f'{ease(0.5, "outBack"):.4f}')
ok('inBack pulls back first', ease(0.3, 'inBack') < 0 and near(ease(1, 'inBack'), 1))
ok('inBack mirrors outBack', all(near(ease(u, 'inBack'), 1 - ease(1 - u, 'outBack')) for u in (0.1, 0.4, 0.8)))
ok('inOutBack symmetric', near(ease(0.5, 'inOutBack'), 0.5) and near(ease(0.25, 'inOutBack') + ease(0.75, 'inOutBack'), 1))


def film(layers):
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'f.yaml')
    yaml.safe_dump({'film': {'size': [320, 180], 'fps': 25, 'duration': 2, 'background': '#000000'}, 'layers': layers}, open(p, 'w'))
    return Film(p)


f = film([{'id': 'a', 'type': 'solid', 'color': '#ffffff', 'size': [40, 40],
           'position': {0: [0, 90], 1: {'v': [100, 90], 'ease': 'outBack'}, 2: [200, 90]}}])
x = f.layers[0]['position'].at(1.5)[0]
ok('outBack on a key drives the segment from it', x > 150 and x < 220, f'x(1.5) = {x:.1f}')
try:
    film([{'id': 'a', 'type': 'solid', 'color': '#ffffff', 'size': [40, 40],
           'position': {0: [0, 90], 1: {'v': [100, 90], 'ease': 'outBounce'}, 2: [200, 90]}}])
    ok('an unknown curve on a key is an error', False, 'no error')
except DocError as e:
    ok('an unknown curve on a key is an error', 'outBounce' in str(e))

print('OK' if not bad else f'FAIL {len(bad)}')
sys.exit(1 if bad else 0)
