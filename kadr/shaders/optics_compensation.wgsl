//! doc: "Оптическая дисторсия широкоугольного объектива вокруг center (reverse: 1 растягивает периферию кадра наружу на быстрых переездах и зумах камеры). AE: Optics Compensation"
//! params: {fov: 0.0, reverse: 0.0, center: pivot}
//! grow: 0
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    if (abs(p.fov) <= 1e-3) { return src_at(xy); }
    let l = fx_layer_xy(xy);
    let d = l - p.center;
    let diag = max(length(vec2<f32>(f32(U(2u)), f32(U(3u)))) * 0.5 / max(fx_scale(), 1e-4), 32.0);
    let r2 = dot(d, d) / (diag * diag);
    let k = clamp(p.fov / 100.0, -0.95, 1.8) * 0.75;
    let fwd_d = d * max(1.0 + k * r2, 0.08);
    let rev_d = d / max(1.0 + k * r2, 0.12);
    let src_d = mix(fwd_d, rev_d, clamp(p.reverse, 0.0, 1.0));
    return src_edge(xy + fx_px(src_d - d, xy));
}
