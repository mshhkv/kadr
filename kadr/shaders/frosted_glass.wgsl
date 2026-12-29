//! doc: "Матовое стекло с преломлением краёв и бликом фаски: работает на корректирующем слое (type: adjustment с mask) или на фигуре/плашке с map: фоновый_слой. blur — матирование, refract — преломление у грани в px, tint — оттенок стекла, tint_amount — плотность тона, shine — тонкий блик грани"
//! params: {blur: 16, refract: 10, tint: "#ffffff", tint_amount: 0.10, shine: 0.22}
//! grow: "0"
//! map: true
fn sample_bg(xy: vec2<f32>, off: vec2<f32>) -> vec4<f32> {
    if (fx_has_map()) { return map_here(xy + off); }
    return src_edge(xy + off);
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let base = src_at(xy);
    if (base.a <= 1e-5) { return base; }
    // Measure alpha gradient to bend background light inward near the glass rim and add a crisp specular bevel
    let step_px = max(2.0 * fx_scale(), 1.5);
    let ax = src_at(xy + vec2<f32>(step_px, 0.0)).a - src_at(xy - vec2<f32>(step_px, 0.0)).a;
    let ay = src_at(xy + vec2<f32>(0.0, step_px)).a - src_at(xy - vec2<f32>(0.0, step_px)).a;
    let grad = vec2<f32>(ax, ay);
    let rim = clamp(length(grad) * 1.6, 0.0, 1.0);
    let bend = -grad * p.refract * fx_scale();

    let r = max(0.0, p.blur) * fx_scale();
    var acc = vec4<f32>(0.0);
    // always the same points: a number that grew with the radius gave another pattern at each step — highlights flickered
    let n = select(1, 48, r > 0.3);
    let ga = 2.39996323;
    for (var i = 0; i < n; i = i + 1) {
        let u = select(0.0, (f32(i) + 0.5) / f32(n), n > 1);
        let rad = sqrt(u) * r;
        let ang = f32(i) * ga;
        acc = acc + sample_bg(xy, bend + vec2<f32>(cos(ang), sin(ang)) * rad);
    }
    let bg = acc / f32(n);
    var rgb = bg.rgb / max(bg.a, 1e-4);
    rgb = mix(rgb, p.tint, clamp(p.tint_amount, 0.0, 1.0));
    // Top-left directional bevel highlight along the rim
    let light_dir = normalize(vec2<f32>(0.6, 0.8));
    let spec = max(0.0, dot(grad, light_dir)) * p.shine * 1.8 + rim * p.shine * 0.35;
    rgb = clamp(rgb + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * base.a, base.a);
}
