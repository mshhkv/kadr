"""Known-answer tests for Kadr's universal engine upgrades:
  1A: Windows sound-cache lock, relative font paths + missing-font check, accurate BT.709 colour
  1B: short-clip active-RMS loudness, `peak_at` transient sync, `duck_music` insert ducking, `duck_eq` voice-band carve
  2:  `type: adjustment`, `clip_effects: false`, 2.5D camera DOF (`focus` + `aperture`), cinema optics (`lens_blur`,
      `film_grain`, `frosted_glass`, `halation`, `color_match`, `contact_shadow`) — CPU vs GPU parity
  3:  Rich-Text `spans`, `max_width` (with hanging-preposition glue) + `fit_width`, `.top`/`.bottom`/`.left`/`.right`
      ink-bounds, `group.layout` auto-stacking, `kadr check` (`--safe reels`, `avoid`, `contrast`, `comp` time trap,
      flash-frame gap), `kadr serve` reload.
python tests/ae/test_upgrades.py"""
import math, os, shutil, subprocess, sys, tempfile, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

from kadr.doc import Film, DocError
from kadr.render import Renderer, to_u8, OWN_FONTS, wrap_text
from kadr.gpu import GpuRenderer
from kadr.check import run as check
from kadr import audio, sound

bad = []
D = tempfile.mkdtemp(prefix='kadr_upg_')


def ok(what, cond, note=''):
    print(f'{"OK  " if cond else "FAIL"} {what}{(": " + note) if note else ""}')
    if not cond:
        bad.append(what)


def make_wav(path, samples, sr=48000):
    s16 = np.clip(np.round(samples * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1 if s16.ndim == 1 else s16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(s16.tobytes())
    return path


# ---- 1A. Relative font path & missing font check + accurate BT.709 colour
sub_fonts = os.path.join(D, 'fonts')
os.makedirs(sub_fonts, exist_ok=True)
shutil.copyfile(os.path.join(OWN_FONTS, 'Inter-Bold.ttf'), os.path.join(sub_fonts, 'MyLocal.ttf'))
import yaml
f_rel_p = os.path.join(D, 'rel_font.yaml')
yaml.safe_dump({
    'film': {'size': [320, 180], 'fps': 25, 'duration': 1.0, 'background': '#2468ac'},
    'layers': [
        {'id': 'g', 'type': 'gradient', 'kind': 'linear', 'angle': 125, 'stops': [[0, '#183456'], [0.5, '#6a8caf'], [1, '#e8c49a']]},
        {'id': 't', 'type': 'text', 'text': 'Привет', 'font': 'fonts/MyLocal.ttf', 'size': 42, 'color': '#f0c850'},
    ]
}, open(f_rel_p, 'w', encoding='utf-8'), allow_unicode=True)
F_rel = Film(f_rel_p)
ok('относительный путь к шрифту от папки фильма работает', not F_rel.issues and GpuRenderer(F_rel).frame_u8(0.2)[90, 160].max() > 0)

try:
    Film(data={'film': {'size': [320, 180], 'fps': 25, 'duration': 1}, 'layers': [{'id': 't', 'type': 'text', 'text': 'А', 'font': 'NoSuchFontEver123'}]})
    ok('несуществующий шрифт ловится сразу при загрузке документа', False)
except DocError as e:
    ok('несуществующий шрифт ловится сразу при загрузке документа', 'шрифт' in str(e))

mp4_out = os.path.join(D, 'color_bt709.mp4')
png_dec = os.path.join(D, 'color_dec.png')
subprocess.run([sys.executable, '-m', 'kadr', 'render', f_rel_p, '--gpu', '--to', '0.4', '-o', mp4_out], check=True, capture_output=True)
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', mp4_out, '-vf', 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgb24', '-frames:v', '1', png_dec], check=True)
from PIL import Image
ref_f = GpuRenderer(F_rel).frame_u8(0.001).astype(np.float32)
dec_f = np.asarray(Image.open(png_dec).convert('RGB'), np.float32)
ch_bias = np.abs((ref_f - dec_f).mean(axis=(0, 1)))
ok('точный цвет BT.709: систематический сдвиг каждого канала < 0.5 / 255', float(ch_bias.max()) < 0.5,
   f'сдвиг RGB = {[round(float(x), 3) for x in ch_bias]}')

# ---- 1B. Audio: short-clip active-RMS, peak_at transient sync, duck_music, duck_eq
sr = 48000
# A 0.45 s whoosh-hit whose peak sits at 0.310 s
t_sfx = np.arange(int(0.45 * sr)) / sr
env_sfx = np.exp(-0.5 * ((t_sfx - 0.310) / 0.012) ** 2)
sfx_wav = make_wav(os.path.join(D, 'whoosh.wav'), 0.25 * env_sfx * np.sin(2 * np.pi * 220 * t_sfx), sr)
off = sound.peak_offset(sfx_wav)
ok('peak_offset находит пик вжуха с точностью ±5 мс', abs(off - 0.310) < 0.006, f'{off:.4f} с (ждали 0.310)')

# Music: steady sum of 110 Hz bass + 1850 Hz midrange tone (3 s)
t_mus = np.arange(int(3.0 * sr)) / sr
mus_sig = 0.2 * np.sin(2 * np.pi * 110 * t_mus) + 0.2 * np.sin(2 * np.pi * 1850 * t_mus)
mus_wav = make_wav(os.path.join(D, 'music.wav'), mus_sig, sr)
# Voice active on 0.2..1.0 s; insert clip with duck_music active on 1.5..2.2 s; short SFX with peak_at: 2.6 and loudness: -14
t_vo = np.arange(int(0.8 * sr)) / sr
vo_wav = make_wav(os.path.join(D, 'vo.wav'), 0.3 * np.sin(2 * np.pi * 320 * t_vo), sr)
ins_wav = make_wav(os.path.join(D, 'insert.wav'), 0.02 * np.sin(2 * np.pi * 500 * np.arange(int(0.5 * sr)) / sr), sr)   # quiet 0.5 s clip boosted by active-RMS!

F_aud = Film(data={
    'film': {
        'size': [320, 180], 'fps': 25, 'duration': 3.0, 'loudness': None,
        'audio': [
            {'src': vo_wav, 'role': 'voice', 'at': 0.2, 'loudness': None},
            {'src': mus_wav, 'role': 'music', 'at': 0.0, 'loudness': None, 'duck': 0, 'duck_eq': -9.0},
            {'src': ins_wav, 'role': 'fx', 'at': 1.5, 'loudness': -14.0, 'duck_music': True},
            {'src': sfx_wav, 'role': 'fx', 'peak_at': 2.6, 'loudness': None},
        ]
    },
    'layers': []
})
mx = audio.mix(F_aud)
# 1) peak_at: around 2.6 s (music is still playing at ~0.28 peak; the whoosh peak adds on top at 2.600 s)
F_sfx_only = Film(data={'film': {'size': [320, 180], 'fps': 25, 'duration': 3.0, 'loudness': None,
                                 'audio': [{'src': sfx_wav, 'role': 'fx', 'peak_at': 2.6, 'loudness': -14.0}]}, 'layers': []})
mx_sfx = audio.mix(F_sfx_only)
pk_t = float(np.argmax(np.abs(mx_sfx[:, 0])) / sr)
ok('peak_at ставит пик SFX ровно в заданную секунду (±6 мс) и нормализует клип < 0.5 с по active-RMS',
   abs(pk_t - 2.6) < 0.006 and float(np.abs(mx_sfx).max()) > 0.35, f'пик в {pk_t:.3f} с, амплитуда {float(np.abs(mx_sfx).max()):.2f}')

# 2) duck_music: during 1.65..2.05 s, music (110 Hz + 1850 Hz) must be muted to ~0 while the 500 Hz insert plays loudly
seg_ins = mx[int(1.7 * sr):int(1.95 * sr), 0]
spec_ins = np.abs(np.fft.rfft(seg_ins * np.hanning(len(seg_ins))))
freqs_ins = np.fft.rfftfreq(len(seg_ins), 1 / sr)
e_110_ins = float(spec_ins[np.argmin(np.abs(freqs_ins - 110))])
e_500_ins = float(spec_ins[np.argmin(np.abs(freqs_ins - 500))])
ok('duck_music гасит фоновую музыку в ноль на время врезки и поднимает тихий короткий клип', e_110_ins < 2.0 and e_500_ins > 200.0,
   f'музыка 110 Гц: {e_110_ins:.2f}, врезка 500 Гц: {e_500_ins:.1f}')

# 3) duck_eq: compare 1850 Hz / 110 Hz ratio during voice (0.45..0.75 s) vs after voice+insert release (2.25..2.45 s)
def ratio_1850_110(t0_, t1_):
    seg = mx[int(t0_ * sr):int(t1_ * sr), 0]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1 / sr)
    return float(sp[np.argmin(np.abs(fr - 1850))] / max(sp[np.argmin(np.abs(fr - 110))], 1e-6))
r_voice, r_solo = ratio_1850_110(0.45, 0.75), ratio_1850_110(2.25, 2.45)
ok('duck_eq динамически вырезает речевую полосу 1.85 кГц у музыки под голосом, сохраняя бас', r_voice < r_solo * 0.45,
   f'отношение 1850/110 Гц: под голосом {r_voice:.2f}, без голоса {r_solo:.2f}')

# ---- 2. Stage 2: adjustment layer, clip_effects: false, 2.5D camera DOF, cinema shaders (CPU vs GPU parity)
F_adj = Film(data={
    'film': {'size': [320, 200], 'fps': 25, 'duration': 1.0, 'background': '#10141c'},
    'layers': [
        {'id': 'bar', 'type': 'solid', 'color': '#ff4020', 'size': [80, 180], 'position': [160, 100]},
        # Adjustment layer blurs & inverts ONLY the bottom half (y: 100..200)
        {'id': 'adj', 'type': 'adjustment', 'mask': [0, 100, 320, 200], 'blur': 10, 'effects': [{'type': 'invert', 'amount': 1.0}]},
    ]
})
c_adj, g_adj = to_u8(Renderer(F_adj).frame(0.2)).astype(int), GpuRenderer(F_adj).frame_u8(0.2).astype(int)
ok('type: adjustment действует только под своей маской (верх красный, низ инвертирован и размыт)',
   g_adj[40, 160, 0] > 240 and g_adj[40, 160, 2] < 40 and g_adj[160, 160, 2] > 180 and g_adj[160, 115, 2] > 30)
ok('type: adjustment совпадает на CPU и GPU', np.abs(c_adj - g_adj).max() <= 3, f'max Δ = {np.abs(c_adj - g_adj).max()}')

# clip_effects: false — a solid clipped to x <= 140 whose glow/bloom radiates past x = 140 (vs clip_effects: true which chops at x = 140)
def glow_past_mask(clip_fx):
    F_ = Film(data={
        'film': {'size': [280, 140], 'fps': 25, 'duration': 1.0, 'background': '#000000'},
        'layers': [{'id': 's', 'type': 'solid', 'color': '#ffffff', 'size': [160, 80], 'position': [140, 70],
                    'mask': [40, 20, 140, 120], 'clip_effects': clip_fx,
                    'effects': [{'type': 'bloom', 'radius': 20, 'threshold': 0.2, 'strength': 1.5}]}]
    })
    ca, ga = to_u8(Renderer(F_).frame(0.1)).astype(int), GpuRenderer(F_).frame_u8(0.1).astype(int)
    return ga, int(np.abs(ca - ga).max())
g_chopped, _ = glow_past_mask(True)
g_free, diff_cf = glow_past_mask(False)
ok('clip_effects: false выпускает свечение за край маски без прямоугольного обруба (и CPU == GPU)',
   g_chopped[70, 152, 0] == 0 and g_free[70, 152, 0] > 35 and diff_cf <= 3,
   f'за краем маски x=152: было {g_chopped[70, 152, 0]}, стало {g_free[70, 152, 0]}, CPU/GPU max Δ={diff_cf}')

# 2.5D camera DOF
F_dof = Film(data={
    'film': {'size': [320, 160], 'fps': 25, 'duration': 1.0, 'background': '#000000'},
    'layers': [
        {'id': 'cam', 'type': 'camera', 'zoom': 1000, 'focus': 1000, 'aperture': 24},
        {'id': 'near_sharp', 'type': 'solid', 'color': '#ffffff', 'size': [40, 80], 'position': [-70, 0], 'z': 1000},
        {'id': 'far_blur',   'type': 'solid', 'color': '#ffffff', 'size': [80, 160], 'position': [140, 0], 'z': 2000},
    ]
})
c_dof, g_dof = to_u8(Renderer(F_dof).frame(0.1)).astype(int), GpuRenderer(F_dof).frame_u8(0.1).astype(int)
sharp_edge = int(((g_dof[80, :160, 0] > 15) & (g_dof[80, :160, 0] < 240)).sum())
blur_edge = int(((g_dof[80, 160:, 0] > 15) & (g_dof[80, 160:, 0] < 240)).sum())
ok('2.5D DOF камеры: слой в фокусе резкий, далёкий слой размыт по дистанции (CPU == GPU)',
   sharp_edge <= 3 and blur_edge >= 18 and np.abs(c_dof - g_dof).max() <= 2, f'ширина кромки: в фокусе {sharp_edge} px, вдали {blur_edge} px')

# All new cinema & compositing effects compile, run, and match CPU vs GPU
F_fx = Film(data={
    'film': {'size': [260, 180], 'fps': 25, 'duration': 1.0, 'background': '#1b140e'},
    'layers': [
        {'id': 'bg', 'type': 'gradient', 'kind': 'linear', 'angle': 135, 'stops': [[0, '#ffb060'], [1, '#24160e']]},
        {'id': 'prop', 'type': 'solid', 'color': '#121212', 'size': [90, 90], 'position': [90, 90],
         'effects': [{'type': 'color_match', 'map': 'bg', 'amount': 0.8},
                     {'type': 'contact_shadow', 'contact': 4, 'ambient': 20, 'offset': [0, 10], 'opacity': 0.7}]},
        {'id': 'spark', 'type': 'solid', 'color': '#ffffff', 'size': [16, 16], 'position': [190, 60],
         'effects': [{'type': 'halation', 'radius': 10, 'strength': 0.8}, {'type': 'lens_blur', 'radius': 6, 'highlights': 2.0}]},
        {'id': 'glass', 'type': 'adjustment', 'mask': [130, 95, 245, 165],
         'effects': [{'type': 'frosted_glass', 'blur': 8, 'refract': 6, 'shine': 0.25},
                     {'type': 'film_grain', 'amount': 0.05, 'animate': 0}]},
    ]
})
c_fx, g_fx = to_u8(Renderer(F_fx).frame(0.2)).astype(int), GpuRenderer(F_fx).frame_u8(0.2).astype(int)
ok('новые кино-эффекты (color_match, contact_shadow, halation, lens_blur, frosted_glass, film_grain): CPU == GPU',
   float((np.abs(c_fx - g_fx) > 3).mean()) < 0.005, f'max Δ = {np.abs(c_fx - g_fx).max()}')

# ---- 3. Stage 3: Rich-Text spans, max_width (no hanging prepositions), ink bounds & group.layout, new kadr check
wrapped = wrap_text('Inter-Bold', 32, 'Система контроля в салоне и на работе каждый день', 310)
dangling = [ln for ln in wrapped.splitlines() if ln.split()[-1].lower() in ('в', 'и', 'на')]
ok('max_width переносит строки без висячих предлогов («в», «и», «на»)', '\n' in wrapped and not dangling, repr(wrapped))

F_lay = Film(data={
    'film': {'size': [540, 540], 'fps': 25, 'duration': 1.0, 'background': '#0d1117'},
    'layers': [
        {'id': 'stk', 'type': 'group', 'position': [270, 240], 'layout': {'dir': 'column', 'gap': 20, 'align': 'center'}},
        {'id': 'kicker', 'type': 'text', 'parent': 'stk', 'font': 'Inter-Bold', 'size': 22, 'color': '#8b949e', 'text': 'МОДУЛЬ 01'},
        {'id': 'head', 'type': 'text', 'parent': 'stk', 'font': 'Inter-Bold', 'size': 44, 'color': '#f0f6fc',
         'max_width': 420, 'text': 'Точная вёрстка в одном слое',
         'spans': [{'text': 'одном', 'color': '#ff7b72'}]},
        {'id': 'line_under', 'type': 'solid', 'color': '#58a6ff', 'size': ['=layer("head").w', 4],
         'position': [270, '=layer("head").bottom + 16']},
    ]
})
c_lay, g_lay = to_u8(Renderer(F_lay).frame(0.2)).astype(int), GpuRenderer(F_lay).frame_u8(0.2).astype(int)
has_accent = ((g_lay[..., 0] > 220) & (g_lay[..., 1] < 150) & (g_lay[..., 2] < 140)).sum()
has_white = ((g_lay[..., 0] > 220) & (g_lay[..., 1] > 220) & (g_lay[..., 2] > 220)).sum()
ok('group.layout + spans + layer().bottom: авто-стек без наложений, акцентное слово окрашено, CPU == GPU',
   not check(F_lay) and has_accent > 50 and has_white > 150 and np.abs(c_lay - g_lay).max() <= 3,
   f'красных px акцента: {int(has_accent)}, белых px: {int(has_white)}')

# kadr check: --safe reels, avoid, low contrast, comp time trap, flash-frame gap
F_bad = Film(data={
    'film': {'size': [1080, 1920], 'fps': 25, 'duration': 6.0, 'background': '#e8e8e8', 'avoid': [[100, 320, 980, 420]]},
    'layers': [
        {'id': 'base', 'type': 'solid', 'color': '#e8e8e8', 'size': [1080, 1920]},
        # 1) sits in bottom Reels UI chrome (y=1700 > 1920-450=1470) AND low contrast (#dcdcdc on #e8e8e8)
        {'id': 'low_ui', 'type': 'text', 'font': 'Inter-Bold', 'size': 48, 'color': '#dcdcdc', 'text': 'ПОД ИНТЕРФЕЙСОМ', 'position': [540, 1720]},
        # 2) sits under right-hand Reels like/comment icon column (x > 960, y = 1300)
        {'id': 'right_btns', 'type': 'text', 'font': 'Inter-Bold', 'size': 40, 'color': '#111111', 'text': 'СПРАВА', 'position': [950, 1300]},
        # 3) collides with film.avoid burned-subtitle zone
        {'id': 'on_subs', 'type': 'text', 'font': 'Inter-Bold', 'size': 44, 'color': '#111111', 'text': 'ПОВЕРХ САБОВ', 'position': [540, 360]},
        # 4) nested comp with in: 3.0 whose inner keyframe was mistakenly written at 3.2..4.0 instead of 0..0.8
        {'id': 'c_trap', 'type': 'comp', 'in': 3.0, 'out': 4.0, 'layers': [
            {'id': 'inner', 'type': 'solid', 'color': '#111111', 'size': [1080, 1920], 'opacity': {3.2: 0, 3.8: 1}}
        ]},
        # 5) two full-frame inserts with a 3-frame flash gap between 1.00 and 1.12 s
        {'id': 'sc1', 'type': 'solid', 'color': '#222222', 'size': [1080, 1920], 'in': 0.2, 'out': 1.0},
        {'id': 'sc2', 'type': 'solid', 'color': '#222222', 'size': [1080, 1920], 'in': 1.12, 'out': 2.0},
    ]
})
issues = [str(x) for x in check(F_bad, safe='reels', contrast=True)]
joined = '\n'.join(issues)
ok('check --safe reels ловит нижний UI Reels', 'безопасной зоны снизу' in joined)
ok('check --safe reels ловит правую колонку кнопок интерфейса', 'правую колонку кнопок' in joined)
ok('check ловит наезд на защищённую зону film.avoid', 'film.avoid' in joined)
ok('check --contrast ловит нечитаемый текст с низким контрастом', 'низкий контраст' in joined)
ok('check ловит ловушку локального времени внутри comp с in > 0', 'внутри comp' in joined)
ok('check ловит паразитную щель 1–6 кадров между полноэкранными сценами', 'щель 3 кадр' in joined)

from kadr import serve
ok('MCP kadr serve: горячая перезагрузка модулей работает', 'перезагружено модулей' in serve.reload())

shutil.rmtree(D, ignore_errors=True)
print()
print('ВСЁ СХОДИТСЯ' if not bad else f'НЕ ПРОШЛИ: {bad}')
sys.exit(1 if bad else 0)
