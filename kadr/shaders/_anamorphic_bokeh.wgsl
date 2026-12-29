//! params: {radius: 12.0, anamorphic: 1.33, highlights: 1.6, threshold: 0.68}
fn _to_lin(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}
fn _to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let r = max(0.0, p.radius);
    if (r < 0.35) { return src_at(xy); }
    let ana = max(0.5, p.anamorphic);
    // always the same points: a number that grew with the radius gave another pattern at each step — highlights flickered
    let n = 84;
    let ga = 2.39996323;
    var acc_lin = vec3<f32>(0.0);
    var acc_a = 0.0;
    var wsum = 0.0;
    for (var i = 0; i < n; i = i + 1) {
        let u = (f32(i) + 0.5) / f32(n);
        let rad = sqrt(u) * r;
        let ang = f32(i) * ga;
        // Anamorphic squeeze produces classic vertical oval cinema bokeh discs (narrower in X by 1/ana, full height in Y)
        let off = vec2<f32>(cos(ang) * rad / ana, sin(ang) * rad);
        let s = src_at(xy + off);
        var w = 1.0;
        var slin = vec3<f32>(0.0);
        if (s.a > 1e-4) {
            let str_c = clamp(s.rgb / s.a, vec3<f32>(0.0), vec3<f32>(1.0));
            slin = _to_lin(str_c);
            if (p.highlights > 0.0) {
                let lum = fx_luma(str_c);
                let boost = max(0.0, lum - p.threshold) / max(1.0 - p.threshold, 1e-3);
                w = 1.0 + p.highlights * boost * boost * 5.0;
            }
        }
        acc_lin = acc_lin + slin * (s.a * w);
        acc_a = acc_a + s.a * w;
        wsum = wsum + w;
    }
    let out_a = clamp(acc_a / max(wsum, 1e-6), 0.0, 1.0);
    if (out_a <= 1e-6) { return vec4<f32>(0.0); }
    let mean_lin = acc_lin / max(acc_a, 1e-6);
    return vec4<f32>(clamp(_to_srgb(mean_lin), vec3<f32>(0.0), vec3<f32>(1.0)) * out_a, out_a);
}
