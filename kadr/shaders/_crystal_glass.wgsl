//! params: {refract: 22.0, dispersion: 0.35, roughness: 5.0, tint: "#eafff6", tint_amount: 0.08, shine: 0.55, light_xy: [220.0, 180.0], light_col: "#ffffff", has_light: 0.0, step_px: 3.0}
//! map: true
fn _bg_at(fxy: vec2<f32>) -> vec3<f32> {
    let c = map_at(fxy);
    if (c.a <= 1e-4) { return c.rgb; }
    return c.rgb / c.a;
}
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5 || !fx_has_map()) { return s; }

    let fxy = xy + fx_origin();
    let st = max(1.5, p.step_px);
    let a_xp = src_at(xy + vec2<f32>(st, 0.0)).a;
    let a_xm = src_at(xy - vec2<f32>(st, 0.0)).a;
    let a_yp = src_at(xy + vec2<f32>(0.0, st)).a;
    let a_ym = src_at(xy - vec2<f32>(0.0, st)).a;
    // Wide bevel profile across 3.5 * st so thick inner bevel bends light smoothly well inside the rim
    let w_st = st * 3.5;
    let b_xp = src_at(xy + vec2<f32>(w_st, 0.0)).a;
    let b_xm = src_at(xy - vec2<f32>(w_st, 0.0)).a;
    let b_yp = src_at(xy + vec2<f32>(0.0, w_st)).a;
    let b_ym = src_at(xy - vec2<f32>(0.0, w_st)).a;

    let grad = vec2<f32>((a_xp - a_xm) * 0.45 + (b_xp - b_xm) * 0.55,
                         (a_yp - a_ym) * 0.45 + (b_yp - b_ym) * 0.55);
    let rim = clamp(length(grad) * 1.45, 0.0, 1.0);
    let bend_g = -grad * p.refract;
    // Cauchy chromatic dispersion: red bends less, green medium, blue bends strongest along the bevel normal
    let disp = clamp(p.dispersion, 0.0, 2.0);
    let bend_r = bend_g * (1.0 - 0.36 * disp);
    let bend_b = bend_g * (1.0 + 0.40 * disp);

    let r_blur = max(0.0, p.roughness);
    // always the same points: a number that grew with the radius gave another pattern at each step — highlights flickered
    let n = select(1, 32, r_blur > 0.35);
    let ga = 2.39996323;
    var col_acc = vec3<f32>(0.0);
    for (var i = 0; i < n; i = i + 1) {
        let u = select(0.0, (f32(i) + 0.5) / f32(n), n > 1);
        let rad = sqrt(u) * r_blur;
        let ang = f32(i) * ga;
        let j = vec2<f32>(cos(ang), sin(ang)) * rad;
        let cr = _bg_at(fxy + bend_r + j).r;
        let cg = _bg_at(fxy + bend_g + j).g;
        let cb = _bg_at(fxy + bend_b + j).b;
        col_acc = col_acc + vec3<f32>(cr, cg, cb);
    }
    var rgb = col_acc / f32(n);
    rgb = mix(rgb, p.tint, clamp(p.tint_amount, 0.0, 1.0));

    // Specular rim reflection aimed toward `film.lights` (or top-left studio key) + Fresnel edge glint
    var ldir = normalize(vec2<f32>(0.62, 0.78));
    if (p.has_light > 0.5) {
        let to_l = fxy - p.light_xy;
        if (length(to_l) > 1e-3) {
            ldir = normalize(to_l);
        }
    }
    let ndotl = max(0.0, dot(grad, ldir));
    let fresnel = pow(rim, 1.6) * 0.24;
    let spec = pow(ndotl, 2.2) * 2.4 * p.shine;
    let prism = vec3<f32>(1.0 + 0.12 * disp, 1.0, 1.0 + 0.18 * disp);
    rgb = clamp(rgb + prism * (spec * p.light_col + fresnel * min(p.shine + 0.35, 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * s.a, s.a);
}
