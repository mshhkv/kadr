"""Known answers for `kadr render --patch` (kadr/patch.py): one picture of a finished film is changed (a new file under the
same name, like a detail blurred over), and the film is corrected by redrawing only the blocks that picture is on.
The patched file must be the whole new render byte for byte — the copied part packet for packet the old file, the
redrawn part what a whole render makes — with as many frames at the same times, the old sound as it was; a window
named too small is caught; a change of the whole film is refused. python tests/ae/test_patch.py"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
import yaml
from PIL import Image
from kadr.doc import Film
from kadr import patch

bad = []
D = tempfile.mkdtemp()


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


def picture(path, rgb):
    a = np.zeros((60, 90, 3), np.uint8)
    a[:] = rgb
    a[20:40, 10:80] = (255, 255, 255)                          # a «line of text» on it
    Image.fromarray(a).save(path)


shutil.copy(os.path.join(HERE, 'beat.wav'), os.path.join(D, 'beat.wav'))
shutil.copy(os.path.join(HERE, 'man.png'), os.path.join(D, 'photo.png'))
picture(os.path.join(D, 'doc.png'), (200, 40, 40))
FPS, DUR = 25, 7.0                                              # 175 frames: blocks 0, 50, 100, 150
DOC = {'film': {'size': [320, 180], 'fps': FPS, 'duration': DUR, 'background': '#203050', 'motion_blur': True,
                'audio': [{'src': 'beat.wav', 'at': 0, 'role': 'music'}]},
       'layers': [
           dict(id='sky', type='shape', shape='rect', size=[320, 180], position=[160, 90], fill='#507090', opacity={0: 0.2, 7: 1}),
           # a picture in a group that grows, shrinks and sways across blocks: the renderer keeps it resized while it fits —
           # what it kept from the blocks before must not change a block (it did: up to 24 of 255)
           dict(id='rig', type='group', position='=[160 + wiggle(0.35, 2.2, 1), 120]', rotation='=wiggle(0.25, 0.12, 4)', scale={0: 0.3, 2.5: 0.9, 7: 0.5}),
           dict(id='photo', type='image', src='photo.png', parent='rig', position=[0, 0]),
           dict(id='ball', type='shape', shape='ellipse', size=[30, 30], fill='#ffd60a', position={0: [20, 40], 7: [300, 140], 'ease': 'inOut'}),
           dict(id='hand', type='group', position={3: [140, 90], 4.2: [180, 90]}, **{'in': 3.0, 'out': 4.2}),
           dict(id='doc', type='image', src='doc.png', parent='hand', position=[0, 0], **{'in': 3.0, 'out': 4.2}),
           dict(id='title', type='text', text='KADR', font='Arial', size=24, color='#ffffff', position=[160, 30])]}
Y = os.path.join(D, 'film.yaml')
yaml.safe_dump(DOC, open(Y, 'w'), allow_unicode=True)
run = lambda *a: subprocess.run([sys.executable, '-m', 'kadr', *a], capture_output=True, text=True, cwd=ROOT)
md5 = lambda p, s='v:0': [ln.split(',')[-1].strip() for ln in subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-map', '0:' + s, '-c', 'copy', '-f', 'framemd5', '-'],
                                                                              capture_output=True, text=True).stdout.splitlines() if ln and not ln.startswith('#')]
OLD, NEW, PAT = (os.path.join(D, n) for n in ('old.mp4', 'new.mp4', 'patched.mp4'))

# a layer's fingerprint: times and the word `ease` stand in one dict (a film with such keys once got no manifest at all),
# the order they are written in means nothing, and dicts of one kind of key keep the fingerprints of files already made
ease = {'position': {0: [1, 2], 0.5: [3, 4], 'word:Привет': [5, 6], 'ease': 'inOut'}, 'layers': [{'opacity': {0: 0, 10: 1, 2.5: 0.5, 'ease': 'linear'}}]}
back = {'layers': [{'opacity': {'ease': 'linear', 2.5: 0.5, 10: 1, 0: 0}}], 'position': {'ease': 'inOut', 'word:Привет': [5, 6], 0.5: [3, 4], 0: [1, 2]}}
ok('отпечаток слоя с ключами и ease: считается и не зависит от порядка записи', patch._dig(ease, {}) == patch._dig(back, {}))
slow = json.loads(json.dumps(ease))
slow['position']['ease'] = 'linear'
ok('другой ease — другой отпечаток', patch._dig(slow, {}) != patch._dig(ease, {}))
plain = {'b': 1, 'a': {10: 'x', 2: 'y', 0.5: [1, {'d': 1, 'c': 2}]}}
ok('отпечатки прежних файлов не изменились', patch._dig(plain, {}) == hashlib.sha1((json.dumps(plain, sort_keys=True, ensure_ascii=False) + '{}').encode()).hexdigest()[:16])

r = run('render', Y, '--gpu', '-o', OLD)
if r.returncode:
    print(f'FAIL рендер: {r.stderr.strip()[-600:]}')
    sys.exit(1)
info = patch.probe(OLD)
ok('рендер пишет в файл опись слоёв (для --patch)', r.returncode == 0 and info['manifest'] is not None and len(info['manifest']['layers']) == 7,
   (r.stderr.strip()[-200:] if r.returncode else f'{len(json.dumps(info["manifest"]))} знаков описи'))
ok('ключевой кадр в начале каждого блока', all(k in info['keys'] for k in (0, 50, 100, 150)), f'ключевые кадры {info["keys"][:8]}')

picture(os.path.join(D, 'doc.png'), (40, 160, 40))              # the same name, a new picture
t0 = time.time()
r = run('render', Y, '--gpu', '--jobs', '1', '-o', NEW)   # one worker draws every block after the one before: what it keeps must not change a block
t_full = time.time() - t0
t0 = time.time()
r = run('render', Y, '--gpu', '--patch', OLD, '-o', PAT)
t_patch = time.time() - t0
print(r.stderr.strip())
ok('заплатка собралась', r.returncode == 0, r.stderr.strip()[-300:])
ok('окно найдено само: изменилась картинка (файл с тем же именем), перерисованы только её блоки 50–149',
   'doc: изменился' in r.stderr and 'перерисовано 100 кадров из 175 (50–149' in r.stderr, r.stderr.strip().splitlines()[0][:200] if r.stderr else '')
mo, mn, mp = md5(OLD), md5(NEW), md5(PAT)
ok('заплатка = полный новый рендер, пакет в пакет', mp == mn, f'совпало {sum(x == y for x, y in zip(mp, mn))} из {len(mn)}')
ok('вне перерисованных блоков — прежний файл пакет в пакет', mp[:50] == mo[:50] and mp[150:] == mo[150:])
ok('внутри — правка есть: кадры картинки другие', mp[75:105] != mo[75:105])
p = patch.probe(PAT)
ok('столько же кадров, в те же времена', p['n'] == info['n'] == 175 and p['pts'] == info['pts'])
ok('звук — из готового файла, как был', md5(PAT, 'a:0') == md5(OLD, 'a:0'))
ok('в заплатке — новая опись (по ней можно латать дальше)', p['manifest'] is not None and p['manifest']['layers'] == patch.manifest(Film(Y))['layers'])
print(f'     полный рендер {t_full:.1f} с, заплатка {t_patch:.1f} с')

# nothing changed since: nothing to draw, the file stays what it was
r = run('render', Y, '--gpu', '--patch', PAT, '-o', os.path.join(D, 'again.mp4'))
ok('ничего не изменилось — ничего не перерисовано', r.returncode == 0 and 'перерисовано 0 кадров' in r.stderr and md5(os.path.join(D, 'again.mp4')) == mp, r.stderr.strip()[-200:])

# a window named by hand, too small: the change reaches past it — said, not handed over as done
picture(os.path.join(D, 'doc.png'), (40, 40, 200))
r = run('render', Y, '--gpu', '--patch', NEW, '--from', '2.0', '--to', '2.5', '-o', os.path.join(D, 'small.mp4'))
ok('окно вручную мало — сказано, что изменились кадры вне окна', r.returncode == 2 and 'вне окна' in r.stderr, r.stderr.strip()[-200:])
r = run('render', Y, '--gpu', '--patch', NEW, '--from', '2.9', '--to', '4.3', '-o', os.path.join(D, 'hand.mp4'))
ok('окно вручную по месту — заплатка проходит', r.returncode == 0 and 'перерисовано 100 кадров' in r.stderr, r.stderr.strip()[-200:])

# a file with no manifest (rendered before Kadr wrote one): the old document names what was
bare = os.path.join(D, 'bare.mp4')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', NEW, '-map_metadata', '-1', '-c', 'copy', bare], check=True)
r = run('render', Y, '--gpu', '--patch', bare, '-o', os.path.join(D, 'x.mp4'))
ok('без описи и без окна — отказ с подсказкой', r.returncode == 1 and '--was' in r.stderr, r.stderr.strip()[-160:])
d2 = json.loads(json.dumps(DOC))
next(L for L in d2['layers'] if L['id'] == 'doc')['src'] = 'doc_old.png'
picture(os.path.join(D, 'doc_old.png'), (40, 160, 40))
yaml.safe_dump(d2, open(os.path.join(D, 'was.yaml'), 'w'), allow_unicode=True)
r = run('render', Y, '--gpu', '--patch', bare, '--was', os.path.join(D, 'was.yaml'), '-o', os.path.join(D, 'was.mp4'))
ok('--was старый.yaml: окно по разнице документов', r.returncode == 0 and 'перерисовано 100 кадров' in r.stderr, r.stderr.strip()[-200:])

# a change of the whole film: no patch
d3 = json.loads(json.dumps(DOC))
d3['film']['background'] = '#000000'
yaml.safe_dump(d3, open(Y, 'w'), allow_unicode=True)
r = run('render', Y, '--gpu', '--patch', NEW, '-o', os.path.join(D, 'y.mp4'))
ok('изменился весь фильм — отказ, нужен полный рендер', r.returncode == 1 and 'полный рендер' in r.stderr, r.stderr.strip()[-160:])
r = run('render', Y, '--gpu', '--patch', NEW, '-o', NEW)
ok('готовый файл не перезаписывается', r.returncode == 1 and 'новым файлом' in r.stderr)

shutil.rmtree(D, ignore_errors=True)
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
