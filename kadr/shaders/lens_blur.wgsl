//! doc: "Оптическое боке объектива (кружок рассеяния по золотому углу вместо мыльного Гаусса): radius — радиус боке в px слоя, highlights — усиление ярких бликов (раскрываются кружками боке), threshold — порог бликов 0..1. AE: Camera Lens Blur, Frischluft Out of Focus"
//! params: {radius: 14, highlights: 1.5, threshold: 0.72}
//! grow: "radius"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let r = max(0.0, p.radius);
    if (r < 0.25) { return src_at(xy); }
    let r_scr = length(fx_px(vec2<f32>(r, 0.0), xy));
    // always the same points: a number that grew with the radius gave another pattern at each step — highlights flickered
    let n = 96;
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    let ga = 2.39996323;                                       // golden angle: uniform Vogel disc sampling without rings
    for (var i = 0; i < n; i = i + 1) {
        let u = (f32(i) + 0.5) / f32(n);
        let rad = sqrt(u) * r;
        let ang = f32(i) * ga;
        let off = fx_px(vec2<f32>(cos(ang), sin(ang)) * rad, xy);
        let s = src_at(xy + off);
        var w = 1.0;
        if (p.highlights > 0.0 && s.a > 1e-4) {
            let lum = fx_luma(s.rgb / s.a);
            let boost = max(0.0, lum - p.threshold) / max(1.0 - p.threshold, 1e-3);
            w = 1.0 + p.highlights * boost * boost * 4.0;
        }
        acc = acc + s * w;
        wsum = wsum + w;
    }
    return acc / max(wsum, 1e-6);
}
