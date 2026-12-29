//! doc: "Трёхзонная тонировка по яркости (тени shadows -> средние тона midtones -> света highlights с точкой перегиба midpoint): приводит разношёрстные исходники к единой палитре. AE: Colorama / Gradient Map"
//! params: {shadows: "#0b1320", midtones: "#2c6e7a", highlights: "#f5efe6", midpoint: 0.5, amount: 1.0}
//! grow: 0
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (c0.a <= 1e-5 || p.amount <= 0.0) { return c0; }
    let rgb = c0.rgb / max(c0.a, 1e-5);
    let y = clamp(fx_luma(rgb), 0.0, 1.0);
    let mid = clamp(p.midpoint, 0.05, 0.95);
    var mapped: vec3<f32>;
    if (y < mid) {
        let u = clamp(y / mid, 0.0, 1.0);
        mapped = mix(p.shadows, p.midtones, u * u * (3.0 - 2.0 * u));
    } else {
        let u = clamp((y - mid) / (1.0 - mid), 0.0, 1.0);
        mapped = mix(p.midtones, p.highlights, u * u * (3.0 - 2.0 * u));
    }
    let out_rgb = mix(rgb, mapped, clamp(p.amount, 0.0, 1.0)) * c0.a;
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(c0.a)), c0.a);
}
