"""`shatter:` — a layer breaks into Voronoi shards from the point it is hit at. The flight is closed-form (ballistics and a
3D tumble of `t − t_hit`), so any frame can be asked for in any order; the shards carry the layer as it looked at the
hit, their side walls are lit. Both renderers draw them with the same Skia code (`renderer._skia_out`)."""
import math
import numpy as np


def is_shattered_at(L, t):
    sh = L.get('shatter')
    if sh is None or L.get('_shatter_capturing'):
        return False
    return float(t) >= float(sh['at']) - 1e-7


def _clip_poly_halfplane(poly, nx, ny, c_val):
    """Clip 2D convex polygon `poly` to `x*nx + y*ny <= c_val`."""
    out = []
    m = len(poly)
    if m < 3:
        return out
    for i in range(m):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % m]
        da = ax * nx + ay * ny - c_val
        db = bx * nx + by * ny - c_val
        if da <= 0.0:
            out.append((ax, ay))
        if (da < 0.0 and db > 0.0) or (da > 0.0 and db < 0.0):
            u = da / (da - db)
            out.append((ax + (bx - ax) * u, ay + (by - ay) * u))
    return out


def _poly_area_centroid(poly):
    m = len(poly)
    if m < 3:
        return 0.0, (0.0, 0.0)
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(m):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % m]
        cr = x0 * y1 - x1 * y0
        a2 += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    if abs(a2) <= 1e-6:
        mx = sum(p[0] for p in poly) / m
        my = sum(p[1] for p in poly) / m
        return 0.0, (mx, my)
    inv = 1.0 / (3.0 * a2)
    return 0.5 * abs(a2), (cx * inv, cy * inv)


def _resolve_impact_local(film, L, sh, w, h, box_x0, box_y0, t_hit):
    """Resolve `shatter.point` into local box coordinates `(ix, iy)` inside `(0..w, 0..h)`."""
    from . import render
    if sh.get('point_layer'):
        T = film._by_id.get(sh['point_layer'])
        if T is not None:
            wx, wy = render._pre_cam_world_xy(film, T, t_hit)
            M = render.world_mat(film, L, t_hit)
            if M is not None:
                try:
                    v = np.linalg.inv(M) @ np.array([wx, wy, 1.0])
                    if abs(v[2]) > 1e-6:
                        return (
                            max(0.0, min(w, float(v[0] / v[2]) - box_x0)),
                            max(0.0, min(h, float(v[1] / v[2]) - box_y0)),
                        )
                except np.linalg.LinAlgError:
                    pass
    pt = sh['point'].at(t_hit) if sh.get('point') is not None else (0.5, 0.5)
    px, py = float(pt[0]), float(pt[1])
    sp = sh.get('space', 'auto')
    if sp == 'world':
        M = render.world_mat(film, L, t_hit)
        if M is not None:
            try:
                v = np.linalg.inv(M) @ np.array([px, py, 1.0])
                if abs(v[2]) > 1e-6:
                    return (
                        max(0.0, min(w, float(v[0] / v[2]) - box_x0)),
                        max(0.0, min(h, float(v[1] / v[2]) - box_y0)),
                    )
            except np.linalg.LinAlgError:
                pass
        return 0.5 * w, 0.5 * h
    if sp == 'uv' or (sp == 'auto' and -0.25 <= px <= 1.25 and -0.25 <= py <= 1.25 and max(w, h) > 4.0):
        return max(0.0, min(w, px * w)), max(0.0, min(h, py * h))
    return max(0.0, min(w, px - box_x0)), max(0.0, min(h, py - box_y0))


def _build_shatter_plan(film, L, cap_scale=1.0):
    """Capture intact layer texture at `t_snap` and generate deterministic Voronoi shard cells + 3D blast kinematics."""
    import skia
    from . import render
    from .doc import Prop

    sh = L['shatter']
    t_hit = float(sh['at'])
    t_snap = min(max(float(L['in']), t_hit - 1e-4), max(float(L['in']), float(L['out']) - 1e-4))

    if L['type'] == 'shape':
        b = render.shape_path(L, t_snap).computeTightBounds()
        g = (L['stroke']['width'] * 1.5 + 2.0) if L.get('stroke') else 0.0
        box_x0, box_y0 = float(b.left()) - g, float(b.top()) - g
        w = max(4.0, float(b.width()) + 2.0 * g)
        h = max(4.0, float(b.height()) + 2.0 * g)
        ax, ay = render.shape_anchor(L, t_snap)
        pos_x, pos_y = ax - box_x0, ay - box_y0
    else:
        box_x0, box_y0 = 0.0, 0.0
        cw, ch = render.content_size(film, L, t_snap)
        w, h = max(4.0, float(cw)), max(4.0, float(ch))
        fx, fy = render.anchor(L, (w, h), t_snap)
        pos_x, pos_y = fx * w, fy * h

    cap_k = max(0.5, min(3.0, float(cap_scale)))
    # Cap capture dimensions so huge layers remain crisp and compact
    if (w * cap_k) * (h * cap_k) > 4_000_000:
        cap_k = math.sqrt(4_000_000.0 / (w * h))
    W_loc = max(2, int(round(w * cap_k)))
    H_loc = max(2, int(round(h * cap_k)))
    kx, ky = W_loc / w, H_loc / h

    # Capture un-shattered local RGBA via a lightweight local CPU Renderer
    L_flat = dict(L)
    L_flat['_shatter_capturing'] = True
    for k_clear in ('shatter', 'blur', 'effects', 'shadow', 'matte', 'popout', 'filter',
                    'z', 'parent_layer', 'rotation', 'rotation_x', 'rotation_y', 'skew', 'corner_pin',
                    'shift', 'wipe_in', 'wipe_out', 'echo', 'posterize'):
        L_flat[k_clear] = None
    L_flat['mattes'] = []
    L_flat['fade_in'] = 0.0
    L_flat['fade_out'] = 0.0
    L_flat['scale'] = Prop(1.0)
    L_flat['position'] = Prop((pos_x, pos_y))

    r_cap = render.Renderer(film, 1.0)
    r_cap.W, r_cap.H, r_cap.ox, r_cap.oy, r_cap._pad = W_loc, H_loc, 0, 0, 0
    ras = r_cap._draw_at(L_flat, t_snap, render.Place((pos_x * kx, pos_y * ky, kx, 0.0)))

    rgba_pm = np.zeros((H_loc, W_loc, 4), np.uint8)
    rgb_full = np.zeros((H_loc, W_loc, 3), np.float32)
    a_full = np.zeros((H_loc, W_loc), np.float32)
    if ras is not None:
        rx0, ry0, r_rgb, r_a, _ = ras
        r_a = np.asarray(r_a, np.float32)
        if r_a.ndim == 3:
            r_a2 = r_a[..., 0]
        else:
            r_a2 = r_a
        r_rgb = np.broadcast_to(np.asarray(r_rgb, np.float32), r_a2.shape + (3,))
        rh, rw = r_a2.shape
        x0, y0 = max(0, int(rx0)), max(0, int(ry0))
        x1, y1 = min(W_loc, int(rx0) + rw), min(H_loc, int(ry0) + rh)
        if x0 < x1 and y0 < y1:
            sa = np.clip(r_a2[y0 - int(ry0):y1 - int(ry0), x0 - int(rx0):x1 - int(rx0)], 0.0, 1.0)
            scol = np.clip(r_rgb[y0 - int(ry0):y1 - int(ry0), x0 - int(rx0):x1 - int(rx0)], 0.0, 255.0)
            rgb_full[y0:y1, x0:x1] = scol
            a_full[y0:y1, x0:x1] = sa
            rgba_pm[y0:y1, x0:x1, :3] = np.clip(np.round(scol * sa[..., None]), 0, 255).astype(np.uint8)
            rgba_pm[y0:y1, x0:x1, 3] = np.clip(np.round(sa * 255.0), 0, 255).astype(np.uint8)

    sk_tex = skia.Image.fromarray(np.ascontiguousarray(rgba_pm),
                                  colorType=skia.kRGBA_8888_ColorType,
                                  alphaType=skia.kPremul_AlphaType)

    ix, iy = _resolve_impact_local(film, L, sh, w, h, box_x0, box_y0, t_hit)
    n_pieces = max(4, min(160, int(sh['pieces'])))
    rng = np.random.default_rng(int(sh['seed']) & 0xFFFFFFFF)

    # 55% impact-clustered radial seeds + 45% stratified grid seeds
    n_rad = max(2, int(round(n_pieces * 0.55)))
    n_grid = max(2, n_pieces - n_rad)
    rmax = math.hypot(max(ix, w - ix), max(iy, h - iy))
    seeds = []
    for k in range(n_rad):
        ang = (2.0 * math.pi * k / n_rad) + float(rng.uniform(-0.35, 0.35))
        rad = max(3.0, rmax * (float(rng.uniform(0.04, 0.92)) ** 1.7))
        sx_ = max(1.0, min(w - 1.0, ix + math.cos(ang) * rad))
        sy_ = max(1.0, min(h - 1.0, iy + math.sin(ang) * rad))
        seeds.append((sx_, sy_))

    cols = max(1, int(round(math.sqrt(n_grid * w / max(h, 1.0)))))
    rows = max(1, int(math.ceil(n_grid / cols)))
    added_g = 0
    for r_ in range(rows):
        for c_ in range(cols):
            if added_g >= n_grid:
                break
            sx_ = (c_ + float(rng.uniform(0.18, 0.82))) * w / cols
            sy_ = (r_ + float(rng.uniform(0.18, 0.82))) * h / rows
            seeds.append((max(1.0, min(w - 1.0, sx_)), max(1.0, min(h - 1.0, sy_))))
            added_g += 1

    # Deduplicate near-coincident seeds
    clean_seeds = []
    for sx_, sy_ in seeds:
        if all((sx_ - qx) ** 2 + (sy_ - qy) ** 2 > 4.0 for qx, qy in clean_seeds):
            clean_seeds.append((sx_, sy_))

    shards = []
    diag = max(10.0, math.hypot(w, h))
    imp = float(sh['impulse'])
    spin_max = float(sh['spin'])
    tumble_max = float(sh['tumble'])
    side_col_fixed = sh.get('side_color')

    ns = len(clean_seeds)
    for i in range(ns):
        six, siy = clean_seeds[i]
        poly = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        # Sort neighbors by distance so outer seeds prune early
        order = sorted(range(ns), key=lambda j: (clean_seeds[j][0] - six) ** 2 + (clean_seeds[j][1] - siy) ** 2)
        for j in order:
            if j == i:
                continue
            sjx, sjy = clean_seeds[j]
            nx_, ny_ = sjx - six, sjy - siy
            d2 = nx_ * nx_ + ny_ * ny_
            if d2 <= 1e-8:
                continue
            # Early prune if half-distance exceeds farthest polygon vertex from seed i
            max_v2 = max((vx_ - six) ** 2 + (vy_ - siy) ** 2 for vx_, vy_ in poly)
            if 0.25 * d2 > max_v2 + 1e-3:
                break
            mx_, my_ = 0.5 * (six + sjx), 0.5 * (siy + sjy)
            c_val = mx_ * nx_ + my_ * ny_
            poly = _clip_poly_halfplane(poly, nx_, ny_, c_val)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        area, (cx_s, cy_s) = _poly_area_centroid(poly)
        if area < 2.0:
            continue

        # Check opacity & sample mean color inside shard bbox
        px0 = max(0, min(W_loc - 1, int(math.floor(min(p[0] for p in poly) * kx))))
        px1 = max(px0 + 1, min(W_loc, int(math.ceil(max(p[0] for p in poly) * kx))))
        py0 = max(0, min(H_loc - 1, int(math.floor(min(p[1] for p in poly) * ky))))
        py1 = max(py0 + 1, min(H_loc, int(math.ceil(max(p[1] for p in poly) * ky))))
        a_patch = a_full[py0:py1, px0:px1]
        if float(a_patch.max()) < 0.015:
            continue
        if side_col_fixed is not None:
            base_col = side_col_fixed
        else:
            w_mask = a_patch > 0.05
            if w_mask.any():
                mc = rgb_full[py0:py1, px0:px1][w_mask].mean(axis=0)
                base_col = (float(mc[0]), float(mc[1]), float(mc[2]))
            else:
                base_col = (200.0, 210.0, 220.0)

        dx_i, dy_i = cx_s - ix, cy_s - iy
        dist_i = math.hypot(dx_i, dy_i)
        base_ang = math.atan2(dy_i, dx_i) if dist_i > 1.0 else float(rng.uniform(0.0, 2.0 * math.pi))
        ang = base_ang + float(rng.uniform(-0.28, 0.28))
        falloff = 0.42 + 0.88 / (1.0 + dist_i / (0.30 * diag))
        spd = imp * falloff * float(rng.uniform(0.82, 1.20))
        vx_i = math.cos(ang) * spd
        vy_i = math.sin(ang) * spd - 0.16 * imp * float(rng.uniform(0.5, 1.1))

        size_factor = max(0.5, min(2.2, (0.18 * diag) / max(math.sqrt(area), 4.0)))
        omega_deg = float(rng.uniform(-1.0, 1.0)) * spin_max * size_factor
        if abs(omega_deg) < 0.2 * spin_max and spin_max > 0:
            omega_deg = math.copysign(0.35 * spin_max, omega_deg if omega_deg != 0 else 1.0)
        tumble_axis = float(rng.uniform(0.0, 2.0 * math.pi))
        tumble_rate = float(rng.uniform(0.45, 1.15)) * tumble_max * (1.0 if rng.random() > 0.5 else -1.0)

        # Store local polygon vertices relative to (0..w, 0..h) + prebuilt Skia local path around centroid
        rel_pts = [(vx_ - cx_s, vy_ - cy_s) for vx_, vy_ in poly]
        shards.append({
            'poly': poly,
            'rel': rel_pts,
            'cx': cx_s,
            'cy': cy_s,
            'dist': dist_i,
            'vx': vx_i,
            'vy': vy_i,
            'omega': math.radians(omega_deg),
            'phi': tumble_axis,
            'eta': tumble_rate,
            'col': base_col,
            'rad': max(math.hypot(rx_, ry_) for rx_, ry_ in rel_pts),
        })

    return {
        'sk_tex': sk_tex,
        'kx': kx,
        'ky': ky,
        'w': w,
        'h': h,
        'box_x0': box_x0,
        'box_y0': box_y0,
        'shards': shards,
    }


def _get_plan(film, L, cap_scale=None):
    """the shards of the layer (their places do not depend on the scale the texture is taken at). The bounding box asks for
    any plan there is, the drawing for one at its own scale: two are kept, else a 4K render built both every frame"""
    have = L.get('_shatter_plans')
    if have is None or have[0] != id(film):
        have = L['_shatter_plans'] = (id(film), {})
    plans = have[1]
    if cap_scale is None:
        return next(iter(plans.values())) if plans else _get_plan(film, L, 1.0)
    q_sc = round(max(0.5, min(3.0, float(cap_scale))) * 2.0) / 2.0
    if q_sc not in plans:
        if len(plans) > 2:
            plans.pop(next(iter(plans)))
        plans[q_sc] = _build_shatter_plan(film, L, q_sc)
    return plans[q_sc]


def _base_content_to_world(film, L, p, t):
    """3×3 matrix mapping layer content px -> frame/world px (scale 1) for placement `p`."""
    from . import render
    if getattr(p, 'mat', None) is not None:
        return p.mat
    cx, cy, s, _ = p
    rot = p.rot if getattr(p, 'rot', None) is not None else (L['rotation'].at(t) if L.get('rotation') else 0.0)
    if L['type'] == 'shape':
        ax, ay = render.shape_anchor(L, t)
    else:
        w, h = render.content_size(film, L, t)
        fx, fy = render.anchor(L, (w, h), t)
        ax, ay = fx * w, fy * h
    th = math.radians(rot)
    c, si = math.cos(th), math.sin(th)
    return np.array([[s * c, -s * si, cx], [s * si, s * c, cy], [0.0, 0.0, 1.0]]) @ \
        np.array([[1.0, 0.0, -ax], [0.0, 1.0, -ay], [0.0, 0.0, 1.0]])


def shatter_bbox_world(film, L, p, t):
    """Conservative screen-space bounding box `(x0, y0, x1, y1)` of all flying shards at `t >= shatter.at`."""
    sh = L['shatter']
    dt = max(0.0, float(t) - float(sh['at']))
    plan = _get_plan(film, L)
    shards = plan['shards']
    if not shards:
        return None
    M_w = _base_content_to_world(film, L, p, t)
    bx0, by0 = plan['box_x0'], plan['box_y0']
    gx, gy = float(sh['gravity'][0]), float(sh['gravity'][1])
    depth = float(sh['depth'])
    s_lin = float(p[2])

    xs, ys = [], []
    for sd in shards:
        v = M_w @ np.array([bx0 + sd['cx'], by0 + sd['cy'], 1.0])
        if abs(v[2]) <= 1e-6:
            continue
        wcx = float(v[0] / v[2]) + sd['vx'] * s_lin * dt + 0.5 * gx * dt * dt
        wcy = float(v[1] / v[2]) + sd['vy'] * s_lin * dt + 0.5 * gy * dt * dt
        r_pad = (sd['rad'] + depth + 2.0) * s_lin
        xs.extend((wcx - r_pad, wcx + r_pad))
        ys.extend((wcy - r_pad, wcy + r_pad))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def draw_shatter(renderer, L, t, p):
    """Rasterize textured 3D-extruded Voronoi shards at `t >= shatter.at` through `renderer._skia_out`."""
    import skia
    from .render import skia_buf, skia_matrix

    sh = L['shatter']
    dt = max(0.0, float(t) - float(sh['at']))
    fade_dur = float(sh.get('fade', 0.0))
    fade_mul = 1.0
    if fade_dur > 1e-6:
        fade_mul = max(0.0, 1.0 - dt / fade_dur)
        if fade_mul <= 1e-4:
            return None

    k = renderer.k
    ox, oy = renderer.ox, renderer.oy
    sk = float(p[2]) * k
    plan = _get_plan(renderer.f, L, sk)
    shards = plan['shards']
    if not shards:
        return None

    M_w = _base_content_to_world(renderer.f, L, p, t)
    V_ras = np.array([[k, 0.0, -ox], [0.0, k, -oy], [0.0, 0.0, 1.0]])
    M_base = V_ras @ M_w @ np.array([[1.0, 0.0, plan['box_x0']], [0.0, 1.0, plan['box_y0']], [0.0, 0.0, 1.0]])

    gx, gy = float(sh['gravity'][0]) * k, float(sh['gravity'][1]) * k
    s_world = float(p[2])
    depth_px = float(sh['depth']) * sk
    kx, ky = plan['kx'], plan['ky']
    inv_tex = np.array([[1.0 / kx, 0.0, 0.0], [0.0, 1.0 / ky, 0.0], [0.0, 0.0, 1.0]])

    prepared = []
    min_x, min_y = 1e18, 1e18
    max_x, max_y = -1e18, -1e18

    for sd in shards:
        cx_s, cy_s = sd['cx'], sd['cy']
        # Local 3D tumble + 2D spin around shard centroid (cx_s, cy_s)
        psi = sd['eta'] * dt
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        # Preserve thin sliver at 90 deg edge-on so 3D bevel edge glints cleanly instead of singular matrix
        tau = math.copysign(max(abs(cos_psi), 0.07), cos_psi if cos_psi != 0 else 1.0)
        cp, sp = math.cos(sd['phi']), math.sin(sd['phi'])
        R_phi = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
        R_phi_T = np.array([[cp, sp, 0.0], [-sp, cp, 0.0], [0.0, 0.0, 1.0]])
        S_tumble = np.array([[1.0, 0.0, 0.0], [0.0, tau, 0.0], [0.0, 0.0, 1.0]])

        ang2d = sd['omega'] * dt
        ca, sa = math.cos(ang2d), math.sin(ang2d)
        R_spin = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])

        T_to = np.array([[1.0, 0.0, cx_s], [0.0, 1.0, cy_s], [0.0, 0.0, 1.0]])
        T_from = np.array([[1.0, 0.0, -cx_s], [0.0, 1.0, -cy_s], [0.0, 0.0, 1.0]])

        dx_ras = sd['vx'] * s_world * k * dt + 0.5 * gx * dt * dt
        dy_ras = sd['vy'] * s_world * k * dt + 0.5 * gy * dt * dt
        T_blast = np.array([[1.0, 0.0, dx_ras], [0.0, 1.0, dy_ras], [0.0, 0.0, 1.0]])

        # Shard local (0..w, 0..h) -> raster px
        M_shard = T_blast @ M_base @ T_to @ R_spin @ R_phi @ S_tumble @ R_phi_T @ T_from

        pts_scr = []
        valid = True
        for vx_, vy_ in sd['poly']:
            h_ = M_shard @ np.array([vx_, vy_, 1.0])
            if abs(h_[2]) <= 1e-6:
                valid = False
                break
            sx_, sy_ = float(h_[0] / h_[2]), float(h_[1] / h_[2])
            pts_scr.append((sx_, sy_))
        if not valid:
            continue

        # 3D thickness extrusion vector in raster px
        # Tumble axis normal rotated by spin + slight outward radial depth parallax when dt > 0
        enx = -sp * ca - cp * sa
        eny = -sp * sa + cp * ca
        mag_e = depth_px * (sin_psi if abs(sin_psi) > 0.18 or dt <= 1e-5 else math.copysign(0.18, sin_psi or 1.0))
        ex, ey = enx * mag_e, eny * mag_e

        for sx_, sy_ in pts_scr:
            min_x = min(min_x, sx_, sx_ + ex)
            min_y = min(min_y, sy_, sy_ + ey)
            max_x = max(max_x, sx_, sx_ + ex)
            max_y = max(max_y, sy_, sy_ + ey)

        z_order = -sin_psi * 100.0 - sd['dist'] * 0.01
        prepared.append((z_order, sd, M_shard, pts_scr, ex, ey, cos_psi, abs(sin_psi)))

    if not prepared:
        return None

    pad = getattr(renderer, '_pad', 0) + 8
    X0 = max(-pad - 64, int(math.floor(min_x)) - 2)
    Y0 = max(-pad - 64, int(math.floor(min_y)) - 2)
    X1 = min(renderer.W + pad + 64, int(math.ceil(max_x)) + 2)
    Y1 = min(renderer.H + pad + 64, int(math.ceil(max_y)) + 2)
    if X0 >= X1 or Y0 >= Y1:
        return None

    ss = 1
    surf, buf = skia_buf((X1 - X0) * ss, (Y1 - Y0) * ss)
    c = surf.getCanvas()
    c.translate(-X0, -Y0)

    sk_tex = plan['sk_tex']
    samp = skia.SamplingOptions(skia.CubicResampler.Mitchell())
    a_byte = int(round(255.0 * fade_mul))
    tex_paint = skia.Paint(AntiAlias=True, Alphaf=fade_mul)
    back_shade_paint = skia.Paint(AntiAlias=True)
    side_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)

    # Sort back-to-front in 3D tumble depth
    prepared.sort(key=lambda item: item[0])
    lx_dir, ly_dir = -0.60, -0.80  # Studio key light from top-left

    for _, sd, M_shard, pts_scr, ex, ey, cos_psi, abs_sin in prepared:
        m = len(pts_scr)
        # Signed screen area determines winding so outward edge normals are exact even when flipped
        area2 = sum(pts_scr[i][0] * pts_scr[(i + 1) % m][1] - pts_scr[(i + 1) % m][0] * pts_scr[i][1] for i in range(m))
        wind = 1.0 if area2 >= 0.0 else -1.0

        # 1. Extruded 3D side-wall bevel quads
        if depth_px > 0.25 and (ex * ex + ey * ey) > 0.08:
            br, bg, bb = sd['col']
            spec = 55.0 * (abs_sin ** 4)
            for i in range(m):
                x0, y0 = pts_scr[i]
                x1, y1 = pts_scr[(i + 1) % m]
                edx, edy = x1 - x0, y1 - y0
                elen = math.hypot(edx, edy)
                if elen <= 0.25:
                    continue
                # Outward normal for clockwise/CCW screen polygon
                nx_e = (edy / elen) * wind
                ny_e = (-edx / elen) * wind
                if nx_e * ex + ny_e * ey <= 0.0:
                    continue
                ndotl = max(0.0, nx_e * lx_dir + ny_e * ly_dir)
                shade = 0.42 + 0.58 * ndotl
                cr = min(255, int(round(br * shade + spec)))
                cg = min(255, int(round(bg * shade + spec)))
                cb = min(255, int(round(bb * shade + spec)))
                side_paint.setARGB(a_byte, cr, cg, cb)
                qp = skia.Path()
                qp.moveTo(x0, y0)
                qp.lineTo(x1, y1)
                qp.lineTo(x1 + ex, y1 + ey)
                qp.lineTo(x0 + ex, y0 + ey)
                qp.close()
                c.drawPath(qp, side_paint)

        # 2. Textured shard face
        fp = skia.Path()
        fp.moveTo(pts_scr[0][0], pts_scr[0][1])
        for sx_, sy_ in pts_scr[1:]:
            fp.lineTo(sx_, sy_)
        fp.close()

        c.save()
        c.clipPath(fp, doAntiAlias=True)
        c.concat(skia_matrix(M_shard @ inv_tex))
        c.drawImage(sk_tex, 0.0, 0.0, samp, tex_paint)
        if cos_psi < 0.0:
            # Subtle rear-side shading when shard flips past 90 degrees
            back_shade_paint.setARGB(int(round(65 * fade_mul)), 12, 16, 24)
            c.drawPaint(back_shade_paint)
        c.restore()

    return renderer._skia_out(buf, X0, Y0, ss)
