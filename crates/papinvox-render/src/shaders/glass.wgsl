// Walking through glass, for the sun map (trace.wgsl sun_depth) and the
// finish pass (finish.wgsl), and flames in a mirror, for that pass and for
// water (trace.wgsl reflect_ssr).

fn land_mat(c: vec3<i32>, lvl: i32) -> u32 {
    if (lvl >= 0) { return lod_mat(lvl, c); }
    return mat_at(c, P.grid_dims.xyz, 0u);
}

// A point in the cells of the land's grid `lvl` (-1 = the fine grid).
fn land_frame(p: vec3<f32>, lvl: i32) -> vec3<f32> {
    if (lvl >= 0) { return p / lod_scale(lvl) - lod_corner(lvl); }
    return p;
}

// How far a ray goes on in glass `m` of the land from the cell it entered
// at `p` (both in the cells of grid `lvl`; so is the result).
fn land_glass(p: vec3<f32>, d: vec3<f32>, cell: vec3<i32>, m: u32, lvl: i32) -> f32 {
    let zero = d == vec3<f32>(0.0);
    let inv = select(vec3<f32>(1.0) / select(d, vec3<f32>(1.0), zero), vec3<f32>(INF), zero);
    let step = vec3<i32>(sign(d));
    var c = cell;
    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let tm = next_t(c, 1, step, p, inv);
        t = min(tm.x, min(tm.y, tm.z));
        c += step * select(vec3<i32>(0), vec3<i32>(1), tm == vec3<f32>(t));
        if (land_mat(c, lvl) != m) { break; }
    }
    return max(t, 0.0);
}

// What `through` cells of glass `m` leave of the light.
fn glass_clear(m: u32, through: f32) -> vec3<f32> {
    let five_cm = 0.5 * f32(max(P.resolution.w, 1u));
    return pow(max(palette[256u + m].rgb, vec3<f32>(1e-4)), vec3<f32>(through / five_cm));
}

// What the land's glass leaves of light along d from o up to `t_end`, and in
// w where it meets the first of it (INF: none).
fn glass_path(o: vec3<f32>, d: vec3<f32>, t_end: f32, max_steps: u32) -> vec4<f32> {
    var tint = vec3<f32>(1.0);
    var first = INF;
    var from_t = 0.0;
    pass_glass = false;
    for (var i = 0; i < 4; i++) {
        let r = trace_landscape(o + d * from_t, d, INF, max_steps, 0.0, INF);
        let t = from_t + r.h.t;
        if (!r.h.hit || t >= t_end || !is_glass(r.h.mat)) { break; }
        first = min(first, t);
        var scale = 1.0;
        if (r.k >= 0) { scale = lod_scale(r.k); }
        let through = land_glass(land_frame(o + d * t, r.k), d, r.h.cell, r.h.mat, r.k) * scale;
        // (frosted glass scatters part of the beam, and every pane mirrors a little)
        tint *= glass_clear(r.h.mat, through) * (0.94 - 0.3 * palette[256u + r.h.mat].w);
        from_t = t + through + 0.01;
    }
    pass_glass = true;
    return vec4<f32>(tint, first);
}

// The flames a mirror ray passes before it ends (they are drawn, not traced).
fn mirror_flames(p: vec3<f32>, d: vec3<f32>, t_end: f32, rough: f32) -> vec3<f32> {
    if (P.lights.w <= 0) { return vec3<f32>(0.0); }
    let g = vec3<i32>(floor((p - P.lights_o.xyz) / P.lights_f.x));
    if (any(g < vec3<i32>(0)) || any(g >= P.lights.xyz)) { return vec3<f32>(0.0); }
    let head = light_grid[u32(g.x + g.y * P.lights.x + g.z * P.lights.x * P.lights.y)];
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < min(head & 0xFFu, 16u); i++) {
        let raw = lights[light_grid[(head >> 8u) + i]];
        if (raw.col.w >= 0.0) { continue; }
        let l = flame_light(raw);
        let v = l.pos.xyz - p;
        let flat2 = dot(d.xz, d.xz);
        // where the ray passes the flame's upright middle
        let along = select(dot(v, d), dot(v.xz, d.xz) / max(flat2, 1e-4), flat2 > 0.05);
        if (along <= 0.0 || along > t_end + 2.0 * l.col.w) { continue; }
        // from its foot a little under the light's middle up to the tip
        let at = p + d * along;
        let tall = 4.0 * l.col.w;
        let off = floor(at - l.pos.xyz) + 0.5;
        let h = off.y / tall + 0.3;
        if (h < -0.5 || h > 1.6) { continue; }
        let wide = l.col.w * (1.15 - 0.95 * h) + rough * along * 0.35;
        let side = length(off.xz) / max(wide, 0.5);
        let soft = clamp(l.col.w / (l.col.w + rough * along * 0.35), 0.0, 1.0);
        let k = (1.0 - smoothstep(1.0 - 0.9 * (1.0 - soft) - 0.2, 1.05, side)) * smoothstep(-0.1 - (1.0 - soft), 0.02, h) * (1.0 - smoothstep(0.75, 1.05 + (1.0 - soft), h)) * soft * soft;
        sum += fire_colour(clamp(0.9 - 0.35 * side - 0.45 * h, 0.1, 1.0)) * k;
    }
    return sum;
}
