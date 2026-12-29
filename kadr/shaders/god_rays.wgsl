//! doc: "Объёмные световые лучи из точки center сквозь яркие участки или контуры слоя (length — длина лучей, threshold — порог яркости, decay — затухание). AE: CC Radial Fast Blur / Shine"
//! params: {center: pivot, length: 0.45, threshold: 0.55, exposure: 0.75, decay: 0.94, color: "#ffffff"}
//! grow: "max(0.0, length) * 220 + 8"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (p.exposure <= 0.0 || p.length <= 1e-4) { return c0; }
    let l = fx_layer_xy(xy);
    let c_xy = xy + fx_px(p.center - l, xy);
    let steps = 28;
    let delta = (c_xy - xy) * (clamp(p.length, 0.0, 1.5) / f32(steps));
    let dec = clamp(p.decay, 0.5, 1.0);
    let thr_d = max(1.0 - p.threshold, 0.05);

    var ray = vec3<f32>(0.0);
    var w = 1.0;
    var wsum = 0.0;
    var pos = xy;
    for (var i = 1; i <= steps; i = i + 1) {
        pos = pos + delta;
        w = w * dec;
        let cs = src_at(pos);
        let lum = fx_luma(cs.rgb / max(cs.a, 1e-4)) * cs.a;
        let br = clamp((lum - p.threshold) / thr_d, 0.0, 1.0);
        ray = ray + cs.rgb * (br * w);
        wsum = wsum + w;
    }
    let beam = clamp((ray / max(wsum, 1.0)) * p.color * (p.exposure * 2.4), vec3<f32>(0.0), vec3<f32>(1.0));
    let ba = max(beam.r, max(beam.g, beam.b));
    let out_a = clamp(c0.a + ba * (1.0 - c0.a), 0.0, 1.0);
    let out_rgb = clamp(c0.rgb + beam * (vec3<f32>(1.0) - c0.rgb), vec3<f32>(0.0), vec3<f32>(out_a));
    return vec4<f32>(out_rgb, out_a);
}
