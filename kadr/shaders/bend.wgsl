//! doc: "Упругий физический изгиб листа, документа или карточки по дуге от точки опоры start вдоль угла angle (amount в радианах: > 0 вправо, < 0 влево). AE: CC Bend It"
//! params: {amount: 0.35, angle: 0.0, start: pivot, radius: 320.0, shade: 0.18}
//! grow: "abs(amount) * radius * 0.65 + 24"
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    if (abs(p.amount) <= 1e-4) { return src_at(xy); }
    let l = fx_layer_xy(xy);
    let rad = radians(p.angle);
    let u_axis = vec2<f32>(sin(rad), -cos(rad));
    let u_perp = vec2<f32>(-u_axis.y, u_axis.x);
    let rel = l - p.start;
    let along = dot(rel, u_axis);
    if (along <= 0.0) { return src_at(xy); }

    let across = dot(rel, u_perp);
    let sgn = select(-1.0, 1.0, p.amount >= 0.0);
    let ac = across * sgn;
    let rc = max(p.radius, 16.0) / max(abs(p.amount), 1e-4);
    let dx = rc - ac;
    if (dx <= 1e-3) { return vec4<f32>(0.0); }
    let phi = atan2(along, dx);
    if (phi < 0.0 || phi > 2.85) { return vec4<f32>(0.0); }
    let rho = sqrt(dx * dx + along * along);
    let src_along = phi * rc;
    let src_across = (rc - rho) * sgn;
    let src_l = p.start + u_axis * src_along + u_perp * src_across;
    let c0 = src_at(xy + fx_px(src_l - l, xy));
    if (c0.a <= 1e-5 || p.shade <= 0.0) { return c0; }
    let sh_f = 1.0 - p.shade * (1.0 - cos(min(phi, 1.5708))) + p.shade * 0.35 * sin(min(phi * 2.0, 3.14159));
    return vec4<f32>(clamp(c0.rgb * sh_f, vec3<f32>(0.0), vec3<f32>(c0.a)), c0.a);
}
