//! doc: "Селективная колористика по выбранному оттенку key (сдвиг тона hue_shift в градусах, насыщенность saturation, светлота lightness, либо keep_only: 1 — оставить в цвете только этот объект, обесцветив остальной кадр, не трогая чужие оттенки). AE: Change to Color / Leave Color / DaVinci HSL Qualifier"
//! params: {key: "#3a86ff", tolerance: 0.12, softness: 0.10, hue_shift: 0.0, saturation: 1.0, lightness: 0.0, keep_only: 0.0}
//! grow: 0

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let l = 0.5 * (mx + mn);
    let d = mx - mn;
    if (d <= 1e-5) {
        return vec3<f32>(0.0, 0.0, l);
    }
    let s = d / max(1.0 - abs(2.0 * l - 1.0), 1e-5);
    var h = 0.0;
    if (mx == c.r) {
        h = (c.g - c.b) / d + select(0.0, 6.0, c.g < c.b);
    } else if (mx == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return vec3<f32>(h / 6.0, clamp(s, 0.0, 1.0), clamp(l, 0.0, 1.0));
}

fn hue2rgb(p_: f32, q_: f32, t_in: f32) -> f32 {
    let t = fract(t_in + 10.0);
    if (t < 1.0 / 6.0) { return p_ + (q_ - p_) * 6.0 * t; }
    if (t < 0.5) { return q_; }
    if (t < 2.0 / 3.0) { return p_ + (q_ - p_) * (2.0 / 3.0 - t) * 6.0; }
    return p_;
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = hsl.x;
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    if (s <= 1e-5) {
        return vec3<f32>(l, l, l);
    }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p_ = 2.0 * l - q;
    return vec3<f32>(hue2rgb(p_, q, h + 1.0 / 3.0), hue2rgb(p_, q, h), hue2rgb(p_, q, h - 1.0 / 3.0));
}

fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (c0.a <= 1e-5) { return c0; }
    let rgb = clamp(c0.rgb / max(c0.a, 1e-5), vec3<f32>(0.0), vec3<f32>(1.0));
    let hsl = rgb_to_hsl(rgb);
    let thsl = rgb_to_hsl(clamp(p.key, vec3<f32>(0.0), vec3<f32>(1.0)));

    let dh = abs(fract(hsl.x - thsl.x + 0.5) - 0.5);
    let tol = max(p.tolerance, 0.0);
    let soft = max(p.softness, 1e-4);
    let sat_gate = smoothstep(0.05, 0.18, hsl.y);
    let lum_gate = smoothstep(0.02, 0.08, hsl.z) * (1.0 - smoothstep(0.92, 0.99, hsl.z));
    let m = clamp((1.0 - smoothstep(tol, tol + soft, dh)) * sat_gate * lum_gate, 0.0, 1.0);

    let new_h = fract(hsl.x + p.hue_shift / 360.0 + 10.0);
    let new_s = clamp(hsl.y * max(p.saturation, 0.0), 0.0, 1.0);
    let new_l = clamp(hsl.z + p.lightness * (1.0 - 0.5 * abs(2.0 * hsl.z - 1.0)), 0.0, 1.0);
    let rgb_sel = hsl_to_rgb(vec3<f32>(new_h, new_s, new_l));

    let gray = vec3<f32>(fx_luma(rgb));
    let rgb_bg = mix(rgb, gray, clamp(p.keep_only, 0.0, 1.0));
    let out_rgb = clamp(mix(rgb_bg, rgb_sel, m) * c0.a, vec3<f32>(0.0), vec3<f32>(c0.a));
    return vec4<f32>(out_rgb, c0.a);
}
