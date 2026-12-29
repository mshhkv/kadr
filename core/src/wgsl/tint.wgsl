// the effects «tint» and «fill» on the GPU (effects.py tint / fill — the same arithmetic, the picture never leaves the card)
// on straight colour 0..255:   tint: x + (black + (white − black)·luma(x)/255 − x)·amount     fill: x + (color − x)·amount
// u: 0 n 1 mode (0 tint, 1 fill)   f: 0..2 black | color, 3..5 white, 6 amount
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x + g.y * 65535u * 256u;
    if (i >= U(0u)) { return; }
    let s = S(i);
    let x = s.xyz;
    let a = vec3<f32>(F(0u), F(1u), F(2u));
    var target_ = a;
    if (U(1u) == 0u) {
        let y = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722)) / 255.0;
        target_ = a + (vec3<f32>(F(3u), F(4u), F(5u)) - a) * y;
    }
    dst[i] = vec4<f32>(x + (target_ - x) * F(6u), s.w);
}
