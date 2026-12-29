//! params: {exposure: 1.0, contrast: 1.05, rolloff: 0.85, saturation: 1.02, is_linear: 0.0}
fn _srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}
fn _lin_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = v * 12.92;
    let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, v <= vec3<f32>(0.0031308));
}
fn _filmic_curve(x: vec3<f32>, contrast: f32, rolloff: f32) -> vec3<f32> {
    // Mid-grey (0.18) anchored cinema S-curve + smooth Reinhard/ACES highlight shoulder
    let piv = 0.18;
    let c = pow(max(x, vec3<f32>(1e-6)) / piv, vec3<f32>(contrast)) * piv;
    let k = clamp(rolloff, 0.0, 1.0);
    let shoulder = c / (vec3<f32>(1.0) + k * max(c - vec3<f32>(piv), vec3<f32>(0.0)) * 0.85);
    // Rescale so white (1.0) reaches soft 0.992 film peak while mid-grey 0.18 stays exact
    let w1 = pow(1.0 / piv, contrast) * piv;
    let s1 = w1 / (1.0 + k * max(w1 - piv, 0.0) * 0.85);
    return mix(c, shoulder / max(s1, 1e-4) * 0.992, k);
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-6) { return s; }
    let str_c = clamp(s.rgb / s.a, vec3<f32>(0.0), vec3<f32>(1.0));
    var lin = select(_srgb_to_lin(str_c), str_c, p.is_linear > 0.5) * max(0.0, p.exposure);
    var mapped = _filmic_curve(lin, max(0.5, p.contrast), p.rolloff);
    let lum = fx_luma(mapped);
    mapped = mix(vec3<f32>(lum), mapped, max(0.0, p.saturation));
    return vec4<f32>(_lin_to_srgb(mapped) * s.a, s.a);
}
