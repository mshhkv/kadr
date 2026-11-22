//! doc: "Плёночное зерно, живое: рисунок меняется rate раз в секунду, зёрна size px кадра (не растут, когда слой увеличен), amount — сила, color — доля цветного зерна, gamma > 1 прячет его в тенях и светах (как у плёнки), seed — другой рисунок. AE: Add Grain, Noise; `noise` — неподвижная фактура"
//! params: {amount: 0.06, size: 1.6, rate: 24, color: 0.25, gamma: 1.0, seed: 0}
//! grow: 0
// Grain lives in frame px (xy + fx_origin()), so a scaled or moving layer keeps grains of the same size and the
// pattern does not slide with the picture — film grain sits in the emulsion, not on the subject. A new random offset
// each tick gives a new pattern; two octaves of value noise make it clumpy rather than per-pixel digital noise.
fn grain_at(q: vec2<f32>, k: f32) -> f32 {
    let n = fx_noise(q) * 0.72 + fx_noise(q * 2.13 + vec2<f32>(5.2, 1.3)) * 0.28;
    return (n - 0.5) * 3.3;                                        // value noise is narrow: about ±1 after this
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c = src_at(xy);
    if (c.a <= 0.0) { return c; }
    let tick = floor(fx_time() * max(p.rate, 0.01)) + p.seed * 31.0;
    let off = vec2<f32>(fx_hash(vec2<f32>(tick, 1.7)), fx_hash(vec2<f32>(tick, 8.3))) * 977.0;
    let q = (xy + fx_origin()) / max(p.size, 0.3) + off;
    let m = grain_at(q, 0.0);
    let cr = vec3<f32>(grain_at(q + vec2<f32>(31.7, 0.0), 1.0), grain_at(q + vec2<f32>(0.0, 47.3), 2.0),
                       grain_at(q + vec2<f32>(63.1, 19.9), 3.0));
    let g = mix(vec3<f32>(m), cr, clamp(p.color, 0.0, 1.0));
    var rgb = c.rgb / c.a;
    let l = clamp(fx_luma(rgb), 0.0, 1.0);
    let w = pow(4.0 * l * (1.0 - l), max(p.gamma, 0.0) * 0.5);    // gamma 0: even; higher: mostly in the mids
    rgb = clamp(rgb + g * p.amount * mix(1.0, w, select(0.0, 1.0, p.gamma > 0.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * c.a, c.a);
}
