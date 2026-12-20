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

// After the 512 page masks: the occupied region, the page span in world cells
// and an open-addressed table from signed page coordinates to atlas ids.
fn fire_slot(key: vec3<i32>) -> u32 {
    let k = bitcast<vec3<u32>>(key);
    var slot = (k.x * 73856093u ^ k.y * 19349663u ^ k.z * 83492791u) & 2047u;
    for (var n=0u;n<2048u;n++) {
        let item = fire_bounds[514u+slot];
        if item.w == 0u || all(item.xyz == k) {return item.w;}
        slot = (slot+1u) & 2047u;
    }
    return 0u;
}

// Traverse the sparse atlas at page resolution before tracing individual
// cubes. Both kinds of reflection see the same hot faces as the main view.
fn mirror_flames(p: vec3<f32>, d: vec3<f32>, t_end: f32, background: vec3<f32>) -> vec3<f32> {
    let header = bitcast<vec4<i32>>(fire_bounds[512u]);
    if header.w == 0 { return background; }
    let span = f32(header.w);
    let lo = vec3<f32>(header.xyz) * span;
    let hi = vec3<f32>(bitcast<vec3<i32>>(fire_bounds[513u].xyz)) * span;
    let inv = 1.0/select(d,vec3<f32>(1e-7),abs(d)<vec3<f32>(1e-7));
    let enter = min((lo-p)*inv,(hi-p)*inv);
    let leave = max((lo-p)*inv,(hi-p)*inv);
    var t = max(0.,max(enter.x,max(enter.y,enter.z)));
    let end = min(t_end,min(leave.x,min(leave.y,leave.z)));
    if t>=end {return background;}
    let step = sign(inv);
    var key = floor((p+d*(t+0.001))/span);
    var edge = ((key+max(step,vec3<f32>(0.)))*span-p)*inv;
    loop {
        let next = min(end,min(edge.x,min(edge.y,edge.z)));
        let slot = fire_slot(vec3<i32>(key));
        if slot!=0u {
            let id = slot-1u;
            let mask = fire_bounds[id].xyz;
            if mask.x!=0u {
                let page = fire_pages[id].origin;
                let a = (fire_low(page,mask)-p)*inv;
                let b = (fire_high(page,mask)-p)*inv;
                let entry = min(a,b);
                let exit_t = max(a,b);
                let first = max(t,max(entry.x,max(entry.y,entry.z)));
                let last = min(next,min(exit_t.x,min(exit_t.y,exit_t.z)));
                if first<last {
                    let face = entry>=vec3<f32>(first-0.001);
                    let hit = fire_ray(p,d,inv,page,fire_tile(id),first,last,face);
                    if hit.w>=0.0 {return hit.rgb;}
                }
            }
        }
        if next>=end {break;}
        t = next;
        let axis = edge<=vec3<f32>(t);
        key += select(vec3<f32>(0.),step,axis);
        edge += select(vec3<f32>(0.),abs(inv)*span,axis);
    }
    return background;
}
