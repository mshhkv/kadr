//! doc: "Оптическая виньетка объектива (amount > 0 мягко притемняет края к color без грязного выцветания, < 0 осветляет; roundness от прямоугольника -1 до круга 1). AE: Lumetri Vignette"
//! params: {amount: 0.45, midpoint: 0.55, roundness: 0.35, feather: 0.45, color: "#000000"}
//! grow: 0
fn effect(xy: vec2<f32>, p: FxP) -> vec4<f32> {
    let c0 = src_at(xy);
    if (c0.a <= 1e-5 || abs(p.amount) <= 1e-4) { return c0; }
    let sz = max(vec2<f32>(f32(U(2u)), f32(U(3u))), vec2<f32>(1.0));
    let uv = (xy - vec2<f32>(f32(U(6u)))) / sz * 2.0 - vec2<f32>(1.0);
    let asp = sz.x / sz.y;
    var q = abs(uv);
    if (p.roundness > 0.0) {
        let circ = vec2<f32>(q.x * max(asp, 1.0), q.y * max(1.0 / max(asp, 1e-4), 1.0)) / max(asp, 1.0 / max(asp, 1e-4));
        q = mix(q, circ, clamp(p.roundness, 0.0, 1.0));
    }
    let exp_p = mix(2.0, 5.0, clamp(-p.roundness, 0.0, 1.0));
    let r = pow(pow(q.x, exp_p) + pow(q.y, exp_p), 1.0 / exp_p);
    let fth = max(p.feather, 0.02);
    let edge = smoothstep(p.midpoint - fth * 0.5, p.midpoint + fth * 0.85, r);
    var rgb = c0.rgb / max(c0.a, 1e-5);
    if (p.amount >= 0.0) {
        let k = clamp(edge * p.amount, 0.0, 1.0);
        // Multiply-curved optical falloff preserves rich color saturation in skin & shadows
        let dark = rgb * (1.0 - k) + p.color * k;
        rgb = mix(dark, rgb * (1.0 - k * 0.88) + p.color * k, 0.5);
    } else {
        let k = clamp(edge * (-p.amount), 0.0, 1.0);
        rgb = rgb + (vec3<f32>(1.0) - rgb) * k;
    }
    return vec4<f32>(clamp(rgb * c0.a, vec3<f32>(0.0), vec3<f32>(c0.a)), c0.a);
}
