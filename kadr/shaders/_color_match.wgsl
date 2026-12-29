//! params: {amount: 0.7, warmth: 1.0, shadow_lift: 0.55}
//! map: true
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let s = src_at(xy);
    if (s.a <= 1e-5 || !fx_has_map() || p.amount <= 0.0) { return s; }
    let bg = map_here(xy);
    if (bg.a <= 1e-4) { return s; }
    let fg_rgb = s.rgb / s.a;
    let bg_rgb = bg.rgb / bg.a;
    let bg_lum = clamp(fx_luma(bg_rgb), 0.02, 0.98);
    let fg_lum = clamp(fx_luma(fg_rgb), 0.0, 1.0);

    // 1. Chroma cast of the surrounding environment light (normalised around neutral grey)
    let tint_cast = bg_rgb / max(bg_lum, 0.08);
    let tinted = clamp(fg_rgb * mix(vec3<f32>(1.0), tint_cast, clamp(p.warmth, 0.0, 1.5) * 0.45), vec3<f32>(0.0), vec3<f32>(1.0));

    // 2. Lift deep black floor toward the room's ambient shadow floor so pasted props don't have artificial #000000 blacks
    let shadow_w = (1.0 - smoothstep(0.0, 0.45, fg_lum)) * clamp(p.shadow_lift, 0.0, 1.0);
    let floor_col = bg_rgb * 0.28;
    let matched = mix(tinted, max(tinted, floor_col), shadow_w);

    let out_rgb = mix(fg_rgb, matched, clamp(p.amount, 0.0, 1.0));
    return vec4<f32>(out_rgb * s.a, s.a);
}
