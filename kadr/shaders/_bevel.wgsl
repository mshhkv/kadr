//! params: {step_px: 2.0, dir_x: 0.7071, dir_y: -0.7071, highlight: 0.55, shadow: 0.50, highlight_color: "#ffffff", shadow_color: "#000000"}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5) { return s; }
    let d = vec2<f32>(p.dir_x, p.dir_y) * max(p.step_px, 0.5);
    let h_lit = map_at(xy + fx_origin() - d).a;
    let h_shd = map_at(xy + fx_origin() + d).a;
    // Slope > 0 when edge faces the light source (towards +d where exterior alpha is lower? Let's check:
    // Light sits in direction `d` from center: point `xy + d` is closer to light (outside -> lower alpha),
    // point `xy - d` is deeper inside (higher alpha), so `h_in - h_out = map(xy - d) - map(xy + d) > 0` on the lit rim!)
    let slope = clamp((h_lit - h_shd) * 1.8, -1.0, 1.0);
    var col = s.rgb / max(s.a, 1e-5);
    if (slope > 0.0) {
        let hi = clamp(slope * p.highlight, 0.0, 1.0);
        col = col + p.highlight_color * hi * (vec3<f32>(1.0) - col * 0.55);
    } else if (slope < 0.0) {
        let sh = clamp(-slope * p.shadow, 0.0, 1.0);
        col = mix(col, p.shadow_color, sh);
    }
    return vec4<f32>(clamp(col * s.a, vec3<f32>(0.0), vec3<f32>(s.a)), s.a);
}
