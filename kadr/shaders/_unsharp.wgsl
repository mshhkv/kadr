//! params: {amount: 0.85, threshold: 0.03}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5 || p.amount <= 0.0) { return s; }
    let b = map_here(xy);
    let orig = s.rgb / max(s.a, 1e-5);
    let blur_c = select(orig, b.rgb / max(b.a, 1e-4), b.a > 1e-4);
    let diff = orig - blur_c;
    let dl = abs(fx_luma(diff));
    var gate = 1.0;
    if (p.threshold > 1e-5) {
        gate = smoothstep(p.threshold, p.threshold * 1.6 + 1e-4, dl);
    }
    let sharp = clamp(orig + diff * (p.amount * gate), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(sharp * s.a, s.a);
}
