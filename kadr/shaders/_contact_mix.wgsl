//! params: {color: "#000000", opacity: 0.65}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    let sh_a = clamp(map_here(xy).a * p.opacity, 0.0, 1.0);
    // Composite premultiplied layer `s` OVER premultiplied shadow `(p.color * sh_a, sh_a)`
    let out_a = s.a + sh_a * (1.0 - s.a);
    let out_rgb = s.rgb + p.color * sh_a * (1.0 - s.a);
    return vec4<f32>(out_rgb, out_a);
}
