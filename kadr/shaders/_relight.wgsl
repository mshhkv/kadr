//! params: {light_xy: [540.0, 960.0], light_z: 140.0, color: "#22ff99", intensity: 1.2, radius: 360.0, bump: 28.0, specular: 0.30, shininess: 22.0, occlusion: 0.45, ambient: 1.0, mode: 0.0, step_px: 3.0}
//! map: true
fn _height_at(fxy: vec2<f32>, local_xy: vec2<f32>, mode: f32) -> f32 {
    if (mode > 0.5) {
        let m = map_at(fxy);
        return fx_luma(m.rgb / max(m.a, 1e-4)) * m.a;
    }
    let dm = map_at(fxy);
    let sp = src_at(local_xy);
    let lum = select(0.0, fx_luma(sp.rgb / max(sp.a, 1e-4)), sp.a > 1e-4);
    return dm.a * 0.80 + lum * 0.20 * sp.a;
}

fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5) { return s; }
    let fg = s.rgb / s.a;
    if (p.intensity <= 1e-5 && abs(p.ambient - 1.0) <= 1e-5) { return s; }

    let fxy = xy + fx_origin();
    let st = max(1.0, p.step_px);
    var N = vec3<f32>(0.0, 0.0, 1.0);
    var h0 = 0.5;

    if (p.mode > 1.5 && fx_has_map()) {
        // Explicit RGB normal map (0..1 -> -1..1)
        let nm = map_here(xy);
        if (nm.a > 1e-4) {
            let nr = nm.rgb / nm.a;
            N = normalize(vec3<f32>(nr.x * 2.0 - 1.0, nr.y * 2.0 - 1.0, max(0.12, nr.z * 2.0 - 1.0)));
            h0 = nr.z;
        }
    } else if (fx_has_map()) {
        h0 = _height_at(fxy, xy, p.mode);
        let hx1 = _height_at(fxy + vec2<f32>(st, 0.0), xy + vec2<f32>(st, 0.0), p.mode);
        let hx0 = _height_at(fxy - vec2<f32>(st, 0.0), xy - vec2<f32>(st, 0.0), p.mode);
        let hy1 = _height_at(fxy + vec2<f32>(0.0, st), xy + vec2<f32>(0.0, st), p.mode);
        let hy0 = _height_at(fxy - vec2<f32>(0.0, st), xy - vec2<f32>(0.0, st), p.mode);
        let dx = (hx1 - hx0) * p.bump / (2.0 * st);
        let dy = (hy1 - hy0) * p.bump / (2.0 * st);
        N = normalize(vec3<f32>(-dx, -dy, 1.0));
    }

    let surf_z = h0 * p.bump;
    let lv = vec3<f32>(p.light_xy.x - fxy.x, p.light_xy.y - fxy.y, p.light_z - surf_z);
    let dist = length(lv);
    let rad = max(1.0, p.radius);
    let ur = dist / rad;
    if (ur >= 1.0 || p.intensity <= 1e-5) {
        return vec4<f32>(clamp(fg * p.ambient, vec3<f32>(0.0), vec3<f32>(1.0)) * s.a, s.a);
    }

    let ldir = lv / max(dist, 1e-4);
    let win = clamp(1.0 - ur * ur, 0.0, 1.0);
    let falloff = (win * win) / (1.0 + 2.2 * ur * ur);

    // 4-tap screen-space horizon occlusion toward the light source
    var occ = 1.0;
    if (p.occlusion > 1e-4 && fx_has_map()) {
        let to_xy = p.light_xy - fxy;
        let len2d = length(to_xy);
        if (len2d > st * 1.5) {
            let max_march = min(len2d, st * 16.0);
            let dir2d = to_xy / len2d;
            var blocked = 0.0;
            for (var i = 1; i <= 4; i = i + 1) {
                let frac = f32(i) * 0.25;
                let d_step = max_march * frac;
                let hs = _height_at(fxy + dir2d * d_step, xy + dir2d * d_step, p.mode) * p.bump;
                let ray_z = surf_z + (p.light_z - surf_z) * (d_step / max(len2d, 1.0));
                if (hs > ray_z + 1.0) {
                    blocked = max(blocked, clamp((hs - ray_z) / max(p.bump * 0.65, 4.0), 0.0, 1.0));
                }
            }
            occ = 1.0 - clamp(p.occlusion, 0.0, 1.0) * blocked;
        }
    }

    // Soft skin/cloth subsurface wrap + Blinn-Phong specular highlight
    let ndotl = dot(N, ldir);
    let diff = clamp(ndotl * 0.82 + 0.18, 0.0, 1.0);
    let H = normalize(ldir + vec3<f32>(0.0, 0.0, 1.0));
    let spec = p.specular * pow(max(dot(N, H), 0.0), max(1.0, p.shininess));

    let energy = p.intensity * falloff * occ;
    let lit = fg * p.ambient + p.color * (fg * (0.45 + 0.80 * diff) + vec3<f32>(0.26 * diff + spec)) * energy;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)) * s.a, s.a);
}
