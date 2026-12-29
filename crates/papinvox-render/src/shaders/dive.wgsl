// The water the eye is in, laid over all that is drawn: the land, bodies,
// grass, particles, flames, glass (papinvox_render::dive). What a pixel shows
// under the surface is seen through the water up to it; past the surface it
// shows through the cubes of that (trace.wgsl `Ceiling`), over the mirror
// image of what is in the water. Compiled after trace.wgsl and finish.wgsl.

// Water ends the view this far off, cells.
const DIVE_REACH: f32 = 400.0 * DM;

// How far p is under the surface over the eye (10 cm units).
fn under_surface(p: vec3<f32>) -> f32 {
    return max(P.cam_pos.y + P.lights_f.y - p.y, 0.0) / DM;
}

// What is left of the skylight `depth` down.
fn light_down(depth: f32) -> vec3<f32> {
    return exp(-depth * vec3<f32>(0.040, 0.014, 0.009));
}

// The daylight at a place in open water (0..1), blended from the points
// round it (trace.wgsl `daylight`; past their window from its edge).
fn daylight_through(p: vec3<f32>) -> f32 {
    let q = (p - day_point(vec3<i32>(0))) / f32(day_step());
    let origin = day_origin();
    let base = clamp(vec3<i32>(floor(q)), origin, origin + DAY_N - 2);
    let f = clamp(q - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    var total = 0.0;
    var weight = 1e-4;
    for (var i = 0u; i < 8u; i++) {
        let v = day_get(base + corner_of(i));
        // (none in the ground, nor where nothing was looked at)
        if (v == 0u || (v & 8u) != 0u) { continue; }
        let b = select(1.0 - f, f, corner_of(i) == vec3<i32>(1));
        let share = b.x * b.y * b.z;
        total += share * f32(v >> 16u);
        weight += share;
    }
    return total / (DAY_FULL * weight);
}

// The light the water sends on along a ray through `way` cells of it. Where
// a roof or a hull is over it, or the trees keep the sun off, it is darker.
fn water_glow(o: vec3<f32>, dir: vec3<f32>, way: f32, pick: f32) -> vec3<f32> {
    let steps = 6;
    let across = SM.maps[SM.shown.y].u.xyz * sun_texel(0);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var i = 0; i < steps; i++) {
        // closer together near the eye, where they make up most of the light
        let x = (f32(i) + pick) / f32(steps);
        let at = way * x * x;
        let p = o + dir * at;
        let share = x * exp(-at * (0.057 / DM)) + 1e-3;
        var sun = 1.0;
        var sky = 1.0;
        if (P.misc.y != 0) {
            let turn = fract(pick * 7.0 + 0.618034 * f32(i));
            sun = sun_open(p + across * (turn - 0.5), turn);
            sky = daylight_through(p);
        }
        sum += share * light_down(under_surface(p)) * (water_skylight(sky) + water_sunlight(sun));
        weight += share;
    }
    return sum / weight;
}

// What is left of the colour behind `depth` (10 cm units) of the water one is
// in, lit by `light` all along. (Seen from above, `water_before` has the dark
// of the depth in its colour; here that is `light_down`.) Every bit of the
// way sends on the same light and takes from what comes through it, red the
// most: near things keep their colour, and far off all is one clear blue.
fn water_round(behind: vec3<f32>, depth: f32, light: vec3<f32>) -> vec3<f32> {
    // (or brown, with earth in it: then one hardly sees one's hand)
    let silt = P.cloud_frame.w;
    let sends = 0.032 + 0.30 * silt;
    let lost = mix(vec3<f32>(0.095, 0.033, 0.019), vec3<f32>(0.10, 0.18, 0.30), silt) + sends;
    let left = exp(-depth * lost);
    let hue = mix(vec3<f32>(0.026, 0.54, 0.62), vec3<f32>(0.30, 0.19, 0.10), silt);
    return behind * left + hue * light * (sends / lost) * (1.0 - left);
}

// What the camera's ray through a pixel meets.
struct Dive {
    wet: bool,    // the eye is in water there
    dir: vec3<f32>,
    out: f32,     // where the ray leaves it, INF: nowhere
    t: f32,       // the nearest thing drawn
    pick: f32,    // moved on every frame: the temporal blend averages it
};

fn dive_ray(px: vec2<u32>) -> Dive {
    var r: Dive;
    let gi = (px.y * P.resolution.x + px.x) * 2u;
    let ray = bitcast<vec4<f32>>(hits[gi]);
    // (the land as it is on the card may be a moment behind the engine's)
    r.wet = ray.y >= 0.0 && ray.y <= 1e-3;
    r.dir = view_direction(px, P.jitter.xy);
    r.t = select(INF, ray.x, ((hits[gi + 1u].z >> 26u) & 1u) != 0u);
    let z = textureLoad(fx_depth, vec2<i32>(px), 0);
    if (z > 0.0) { r.t = min(r.t, FX_NEAR / max(z * dot(r.dir, P.cam_fwd.xyz), 1e-12)); }
    r.out = select(INF, ray.z, ray.z >= 0.0);
    let pf = vec2<f32>(px) + vec2<f32>(f32(P.resolution.z % 64u) * 5.588238);
    r.pick = fract(52.982918 * fract(dot(pf, vec2<f32>(0.06711056, 0.00583715))));
    return r;
}

// The mirror images in the surface, for one pixel of each square of four, and
// how far off the surface is there (0: it is not seen).
@compute @workgroup_size(8, 8, 1)
fn dive_images(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy * 2u >= P.resolution.xy)) { return; }
    let px = min(gid.xy * 2u + lending_turn(), P.resolution.xy - 1u);
    var image = vec4<f32>(0.0);
    let ray = dive_ray(px);
    if (ray.wet && ray.out < ray.t) {
        let at = P.cam_pos.xyz + ray.dir * ray.out;
        let c = ceiling_at(at, ray.dir, ray.out);
        var d = reflect(c.look, c.n);
        // (a steep facet would mirror what is over the surface)
        if (c.top) { d = normalize(vec3<f32>(d.x, min(d.y, -0.02), d.z)); }
        let start = c.spot + c.n * 0.05;
        let seen_there = mirror(start, d, 0.0, false, px, u32(P.grid_dims.w));
        let way = min(seen_there.w, DIVE_REACH);
        let glow = water_glow(start, d, way, ray.pick);
        image = vec4<f32>(water_round(seen_there.rgb * light_down(under_surface(start + d * way)), way / DM, glow), ray.out);
    }
    textureStore(half_out, vec2<i32>(gid.xy), image);
}

// The image in the surface `dist` off at a pixel: that of its own square, or
// of the squares round it if that saw something else.
fn lent_image(px: vec2<i32>, dist: f32, glow: vec3<f32>) -> vec3<f32> {
    let last = (vec2<i32>(P.resolution.xy) + 1) / 2 - 1;
    // (with none near, the water as far as one sees in it)
    var sum = vec4<f32>(water_round(vec3<f32>(0.0), 40.0, glow), 1.0) * 1e-3;
    for (var i = 0; i < 5; i++) {
        let off = vec2<i32>(select(0, 2 * i - 3, i == 1 || i == 2), select(0, 2 * i - 7, i > 2));
        let one = textureLoad(half_in, clamp(px / 2 + off, vec2<i32>(0), last), 0);
        if (one.w > 0.0 && abs(one.w - dist) < 0.1 * dist + 1.0) {
            sum += vec4<f32>(one.rgb, 1.0);
            if (i == 0) { break; }
        }
    }
    return sum.rgb / sum.w;
}

@compute @workgroup_size(8, 8, 1)
fn dive(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.resolution.xy)) { return; }
    let ray = dive_ray(gid.xy);
    if (!ray.wet) { return; }
    let px = vec2<i32>(gid.xy);
    let o = P.cam_pos.xyz;
    let way = min(min(ray.t, ray.out), DIVE_REACH);
    let glow = water_glow(o, ray.dir, way, ray.pick);
    let picture = textureLoad(scene_in, px, 0);
    var colour = picture.rgb;
    var mark = picture.a;
    if (ray.out < ray.t) {
        let c = ceiling_at(o + ray.dir * ray.out, ray.dir, ray.out);
        colour *= 1.0 - c.mirrored;
        if (c.mirrored > 0.03) { colour += c.mirrored * lent_image(px, ray.out, glow); }
        colour = mix(colour, c.froth.rgb * glow * 0.55, c.froth.a);
        // what goes by as the eye moves is the surface, not what is past it
        if (max(c.mirrored, c.froth.a) > 0.5) {
            textureStore(z_out, px, vec4<f32>(ray.out));
            mark = 1.0;
        }
    } else {
        colour *= light_down(under_surface(o + ray.dir * way));
    }
    textureStore(out_tex, px, vec4<f32>(water_round(colour, way / DM, glow), mark));
}
