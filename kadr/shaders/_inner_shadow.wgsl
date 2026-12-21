//! params: {color: "#000000", opacity: 0.65}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5) { return s; }
    let inner_a = clamp(map_here(xy).a, 0.0, 1.0);
    let sh_m = clamp((1.0 - inner_a) * p.opacity, 0.0, 1.0);
    let straight = s.rgb / max(s.a, 1e-5);
    let mixed = mix(straight, p.color, sh_m);
    return vec4<f32>(clamp(mixed * s.a, vec3<f32>(0.0), vec3<f32>(s.a)), s.a);
}
