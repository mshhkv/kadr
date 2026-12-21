//! doc: "Оптическое боке объектива по карте глубины (map: слой .depth.png/.mp4): держит в фокусе плоскость focus (0..1) и размывает передний/задний план диском диафрагмы без ореолов на переднем крае. AE: Camera Lens Blur"
//! params: {focus: 0.75, radius: 18.0, gamma: 1.5, invert_map: 0.0}
//! map: true
//! grow: "radius + 2"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (!fx_has_map() || p.radius <= 0.15) { return c0; }
    let sc = fx_scale();
    let max_r = p.radius * sc;
    var d0 = clamp(fx_luma(map_here(xy).rgb), 0.0, 1.0);
    if (p.invert_map >= 0.5) { d0 = 1.0 - d0; }
    let r0 = abs(d0 - p.focus) * max_r;

    let g_pow = max(p.gamma - 1.0, 0.0);
    let lum0 = fx_luma(c0.rgb / max(c0.a, 1e-4));
    let b0 = 1.0 + g_pow * pow(clamp(lum0, 0.0, 1.0), 2.4);
    var acc = c0 * b0;
    var wsum = b0;

    let n_taps = 28;
    for (var i = 1; i <= n_taps; i = i + 1) {
        let frac = sqrt(f32(i) / f32(n_taps));
        let ang = f32(i) * 2.3999632;
        let dist = frac * max_r;
        let sp = xy + vec2<f32>(cos(ang), sin(ang)) * dist;
        var ds = clamp(fx_luma(map_here(sp).rgb), 0.0, 1.0);
        if (p.invert_map >= 0.5) { ds = 1.0 - ds; }
        let rs = abs(ds - p.focus) * max_r;
        let reach = select(r0, max(r0, rs), ds > d0 + 0.04);
        let w_coc = clamp(reach + 0.75 - dist, 0.0, 1.0);
        if (w_coc > 0.0) {
            let cs = src_edge(sp);
            let lum_s = fx_luma(cs.rgb / max(cs.a, 1e-4));
            let w = w_coc * (1.0 + g_pow * pow(clamp(lum_s, 0.0, 1.0), 2.4));
            acc = acc + cs * w;
            wsum = wsum + w;
        }
    }
    return acc / max(wsum, 1e-5);
}
