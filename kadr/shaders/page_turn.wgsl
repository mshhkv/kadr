//! doc: "Физический загиб угла или края листа, договора или фото через линию сгиба fold под углом angle: показывает оборотную сторону бумаги back_color и живую тень под складкой. AE: CC Page Turn"
//! params: {fold: pivot, angle: 135.0, radius: 56.0, back_color: "#e8e1d5", back_opacity: 0.94, shadow: 0.42}
//! grow: "radius + 16"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let l = fx_layer_xy(xy);
    let rad = radians(p.angle);
    let n_v = vec2<f32>(cos(rad), sin(rad));
    let R = max(p.radius, 3.0);
    let pi_v = 3.14159265;
    let d = dot(l - p.fold, n_v);

    if (d > R) {
        return vec4<f32>(0.0);
    }
    let bop = clamp(p.back_opacity, 0.0, 1.0);

    if (d >= 0.0) {
        let th = asin(clamp(d / R, 0.0, 1.0));
        let l_front = l + n_v * (R * th - d);
        let c_front = src_at(xy + fx_px(l_front - l, xy));
        let sh_front = 0.86 + 0.18 * sin(th);
        var res = vec4<f32>(clamp(c_front.rgb * sh_front, vec3<f32>(0.0), vec3<f32>(c_front.a)), c_front.a);

        let l_back = l + n_v * (R * (pi_v - th) - d);
        let c_back = src_at(xy + fx_px(l_back - l, xy));
        if (c_back.a > 1e-5) {
            let straight_b = c_back.rgb / max(c_back.a, 1e-5);
            let cyl_shade = 0.82 + 0.26 * sin(th);
            let paper_rgb = clamp(mix(straight_b, p.back_color, bop) * cyl_shade, vec3<f32>(0.0), vec3<f32>(1.0)) * c_back.a;
            let out_a = c_back.a + res.a * (1.0 - c_back.a);
            res = vec4<f32>(clamp(paper_rgb + res.rgb * (1.0 - c_back.a), vec3<f32>(0.0), vec3<f32>(out_a)), out_a);
        }
        return res;
    }

    var base_c = src_at(xy);
    let l_flap = l + n_v * (pi_v * R - 2.0 * d);
    let c_flap = src_at(xy + fx_px(l_flap - l, xy));

    if (base_c.a > 1e-5 && p.shadow > 0.0) {
        let s1 = src_at(xy + fx_px(l_flap - n_v * (R * 0.14) - l, xy)).a;
        let s2 = src_at(xy + fx_px(l_flap - n_v * (R * 0.36) - l, xy)).a;
        let s3 = src_at(xy + fx_px(l_flap - n_v * (R * 0.65) - l, xy)).a;
        let sh_a = (s1 + s2 + s3) / 3.0;
        let crease_fall = exp(d / max(R * 1.4, 1.0));
        let dark_k = clamp(p.shadow * sh_a * (0.45 + 0.55 * crease_fall), 0.0, 0.92);
        base_c = vec4<f32>(base_c.rgb * (1.0 - dark_k), base_c.a);
    }

    if (c_flap.a > 1e-5) {
        let straight_f = c_flap.rgb / max(c_flap.a, 1e-5);
        let flap_shade = 0.97 - 0.12 * exp(d / max(R * 0.45, 1.0));
        let flap_rgb = clamp(mix(straight_f, p.back_color, bop) * flap_shade, vec3<f32>(0.0), vec3<f32>(1.0)) * c_flap.a;
        let out_a = c_flap.a + base_c.a * (1.0 - c_flap.a);
        base_c = vec4<f32>(clamp(flap_rgb + base_c.rgb * (1.0 - c_flap.a), vec3<f32>(0.0), vec3<f32>(out_a)), out_a);
    }
    return base_c;
}
