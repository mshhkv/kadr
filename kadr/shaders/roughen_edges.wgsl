//! doc: "Живой органический край бумаги, кисти или чернильного штампа: искажает и подрезает контур фрактальным шумом в координатах самого слоя (текстура приклеена к объекту при движении). AE: Roughen Edges"
//! params: {border: 8.0, scale: 28.0, sharpness: 1.8, seed: 1.0}
//! grow: "border + 2"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    if (p.border <= 0.0) { return src_at(xy); }
    let l = fx_layer_xy(xy);
    let sc = max(p.scale, 1.5);
    let off_s = vec2<f32>(p.seed * 13.7, p.seed * 7.3);
    let nx = fx_fbm(l / sc + off_s) - 0.5;
    let ny = fx_fbm(l / sc + off_s + vec2<f32>(37.2, 61.9)) - 0.5;
    let disp = vec2<f32>(nx, ny) * (2.0 * p.border);
    let c0 = src_at(xy + fx_px(disp, xy));
    if (c0.a <= 1e-5) { return vec4<f32>(0.0); }
    let sh = max(p.sharpness, 0.25);
    let new_a = clamp((c0.a - 0.5) * sh + 0.5, 0.0, 1.0);
    let rgb = c0.rgb * (new_a / max(c0.a, 1e-5));
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(new_a)), new_a);
}
