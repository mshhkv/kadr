//! params: {dir: 0.0}
fn _to_lin(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}
fn _to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    let lo = v * 12.92;
    let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, v <= vec3<f32>(0.0031308));
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-6) { return s; }
    let straight = clamp(s.rgb / s.a, vec3<f32>(0.0), vec3<f32>(1.0));
    let mapped = select(_to_srgb(straight), _to_lin(straight), p.dir < 0.5);
    return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)) * s.a, s.a);
}
