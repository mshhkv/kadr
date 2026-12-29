//! params: {color: "#ffffff", opacity: 1.0}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    let st_a = clamp(map_here(xy).a * p.opacity, 0.0, 1.0);
    let out_a = s.a + st_a * (1.0 - s.a);
    let out_rgb = s.rgb + p.color * st_a * (1.0 - s.a);
    return vec4<f32>(out_rgb, out_a);
}
