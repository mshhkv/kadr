//! params: {color: "#ffffff", strength: 0.85}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5) { return s; }
    let sh_a = clamp(map_here(xy).a, 0.0, 1.0);
    let rim_m = clamp(s.a - sh_a, 0.0, 1.0) * p.strength;
    let light = p.color * rim_m * s.a;
    let base = s.rgb;
    // Studio screen + additive wrap strictly inside the cutout's own alpha
    let out_rgb = clamp(base + light * (vec3<f32>(1.0) - (base / max(s.a, 1e-5)) * 0.55), vec3<f32>(0.0), vec3<f32>(s.a));
    return vec4<f32>(out_rgb, s.a);
}
