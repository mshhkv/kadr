//! doc: "Живое плёночное зерно с кривой от яркости (сильнее в полутонах, чисто в глубоких тенях и светах): amount — сила 0..0.3, size — размер зерна в px, chroma — доля цветного зерна эмульсии, animate — 1 (живое от кадра к кадру) или 0. AE: Add Grain, Dehancer Grain"
//! params: {amount: 0.05, size: 1.35, chroma: 0.22, animate: 1}
//! grow: "0"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5 || p.amount <= 0.0) { return s; }
    let rgb = s.rgb / s.a;
    let lum = clamp(fx_luma(rgb), 0.0, 1.0);
    // Film emulsion response: bell curve peaking in midtones, tapering cleanly to 0 at pure black and pure white
    let resp = 4.0 * lum * (1.0 - lum) * 0.85 + 0.15 * smoothstep(0.0, 0.18, lum) * (1.0 - smoothstep(0.85, 1.0, lum));
    let step_t = select(0.0, floor(fx_time() * 24.0 + 0.5), p.animate > 0.5);
    let seed = vec2<f32>(step_t * 37.17, step_t * 91.73);
    let q = (xy + fx_origin()) / max(p.size * fx_scale(), 0.5) + seed;
    // Box-Muller-like zero-mean organic grain from two decorrelated smooth noise octaves
    let g0 = (fx_noise(q) + fx_noise(q * 2.13 + vec2<f32>(11.7, 5.3)) * 0.5) / 1.5 - 0.5;
    let gr = (fx_noise(q + vec2<f32>(43.1, 19.7)) - 0.5) * p.chroma;
    let gb = (fx_noise(q + vec2<f32>(71.3, 83.9)) - 0.5) * p.chroma;
    let delta = (vec3<f32>(g0 + gr, g0 - (gr + gb) * 0.35, g0 + gb)) * (p.amount * 2.2 * resp);
    return vec4<f32>(clamp(rgb + delta, vec3<f32>(0.0), vec3<f32>(1.0)) * s.a, s.a);
}
