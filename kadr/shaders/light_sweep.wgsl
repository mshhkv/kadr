//! doc: "Узкий физический блик света с подсветкой кромки строго по альфе слоя (текст, карточка, вырезка, предмет), без вылета на пустой фон. AE: CC Light Sweep"
//! params: {center: pivot, angle: -25.0, width: 60.0, intensity: 0.85, edge: 1.4, edge_thickness: 2.5, color: "#ffffff"}
//! grow: 0
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (c0.a <= 1e-5 || p.intensity <= 0.0) { return c0; }
    let l = fx_layer_xy(xy);
    let rad = radians(p.angle);
    let dir_v = vec2<f32>(cos(rad), sin(rad));
    let dist = dot(l - p.center, dir_v);
    let w = max(p.width, 0.5);
    let u = clamp(1.0 - abs(dist) / w, 0.0, 1.0);
    let beam = u * u * (3.0 - 2.0 * u);

    var rim_v = 0.0;
    if (p.edge > 0.0) {
        let step_xy = fx_px(dir_v * max(p.edge_thickness, 0.5), xy);
        let a_front = src_at(xy - step_xy).a;
        let a_back = src_at(xy + step_xy).a;
        let edge_catch = clamp(c0.a - a_front, 0.0, 1.0) + 0.35 * clamp(c0.a - a_back, 0.0, 1.0);
        let band = clamp(1.0 - abs(dist) / (w * 1.45), 0.0, 1.0);
        rim_v = p.edge * edge_catch * band * band;
    }

    let glow = p.color * c0.a * (p.intensity * (beam + rim_v));
    let out_rgb = clamp(c0.rgb + glow * (vec3<f32>(1.0) - c0.rgb / max(c0.a, 1e-5) * 0.45), vec3<f32>(0.0), vec3<f32>(c0.a));
    return vec4<f32>(out_rgb, c0.a);
}
