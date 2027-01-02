// Clouds: a layer of voxels CLOUD_CELL metres across from CLOUD_LO to
// CLOUD_HI metres above the bottom of the world, drifting with the wind. A
// cloud voxel is filled where the recipes' noise volume, at two scales,
// rises over a cut set by the cloud cover.
const CLOUD_CELL: f32 = 20.0;
const CLOUD_LO: f32 = 560.0;  // (whole cloud voxels up; over the mountains)
const CLOUD_HI: f32 = 720.0;

// Their shadow, worked out once for every frame (clouds.rs): the sunlight
// that comes through to where a ray towards the key light crosses the foot
// of the layer, a texel each CLOUD_CELL metres. The row behind the map has
// what light from around falls on the clouds: from above and from below.
const CLOUD_SHADE: i32 = 768;
@group(0) @binding(51) var cloud_shade: texture_2d<f32>;
@group(0) @binding(52) var cloud_shade_out: texture_storage_2d<rgba16float, write>;

// Density 0..1 at pm (metres, in the drifting frame of the clouds).
fn cloud_density(pm: vec3<f32>) -> f32 {
    let h = clamp((pm.y - CLOUD_LO) / (CLOUD_HI - CLOUD_LO), 0.0, 1.0);
    let big = textureSampleLevel(look_noise_tex, look_samp, LOOK_NOISE_TILT * (pm * vec3<f32>(1.0, 1.6, 1.0) / 4200.0), 0.0).r;
    let mid = textureSampleLevel(look_noise_tex, look_samp, (pm * vec3<f32>(1.0, 1.3, 1.0) + vec3<f32>(311.0, 0.0, 97.0)) / 1100.0, 0.0).r;
    let v = big * 0.62 + mid * 0.38;
    // flat bottoms, rounded tops: the cut rises with height
    // Thick banks have lower bases than thin wisps. Varying the base
    // across the layer breaks up a single flat underside overhead.
    let base = 0.03 + 0.28 * (1.0 - mid);
    let rise = smoothstep(base - 0.08, base + 0.12, h) * (1.0 - smoothstep(0.4, 1.0, h));
    // (the two scales together stay near 0.5: the cover moves the cut)
    let cut = 0.64 - P.sky_sun.w * 0.32;
    return clamp((v - cut) * 8.0, 0.0, 1.0) * rise;
}

// The density of cloud voxel `c` (0 = empty), thin ones dropping out at
// random so the edges are ragged.
fn cloud_cell(c: vec3<i32>) -> f32 {
    let den = cloud_density((vec3<f32>(c) + 0.5) * CLOUD_CELL);
    if (den <= 0.0 || (den < 0.3 && hash3(c + vec3<i32>(0, 977, 0)) > den * 3.3)) { return 0.0; }
    return den;
}

// A place in the picture's grid (cells) in the clouds' drifting frame, metres.
fn cloud_frame(o: vec3<f32>) -> vec3<f32> {
    return o / (10.0 * DM) + P.cloud_frame.xyz;
}

// The clouds along a view ray from o (grid-local cells): their colour (rgb)
// and how much of what is behind shows (w). The ray steps through the cloud
// voxels; each filled one is a cube lit face by face by the key light (in
// the shadow of the voxels above it towards the light) and the sky.
fn clouds(o: vec3<f32>, d: vec3<f32>) -> vec4<f32> {
    let clear = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (P.sky_sun.w <= 0.001 || d.y < 0.01) { return clear; }
    let om = cloud_frame(o);
    let t0 = max((CLOUD_LO - om.y) / d.y, 0.0);
    let t_end = min((CLOUD_HI - om.y) / d.y, t0 + 6000.0);
    if (t_end <= t0) { return clear; }
    let key = normalize(P.sun_dir.xyz);
    let kc = P.key_light.rgb;
    let above = textureLoad(cloud_shade, vec2<i32>(0, CLOUD_SHADE), 0).rgb;
    let below = textureLoad(cloud_shade, vec2<i32>(1, CLOUD_SHADE), 0).rgb;
    let soaked = kc * 0.32 * max(key.y, 0.12);
    // Around sunrise and sunset the sun shines up at them from under the
    // horizon: embers on its side of the sky, mauve across from it.
    let red_sun = normalize(P.sky_sun.xyz);
    let from_it = normalize(vec3<f32>(red_sun.x, -0.3, red_sun.z));
    let low = smoothstep(-0.25, -0.03, red_sun.y) * (1.0 - smoothstep(0.06, 0.34, red_sun.y)) * (1.0 - P.lights_f.w);
    let side = 0.5 + 0.5 * dot(normalize(d.xz + vec2<f32>(1e-5)), normalize(red_sun.xz + vec2<f32>(1e-5)));
    let ember = low * mix(vec3<f32>(0.20, 0.11, 0.19), vec3<f32>(1.35, 0.50, 0.20), side * side);
    // a little light through the cloud towards the eye near the light (silver lining)
    let fwd = pow(max(dot(d, key), 0.0), 8.0);
    // grid walk (in cloud voxels)
    var cell = vec3<i32>(floor((om + d * (t0 + 0.01)) / CLOUD_CELL));
    let way = vec3<i32>(sign(d));
    let inv = 1.0 / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    var leave = ((vec3<f32>(cell) + max(vec3<f32>(way), vec3<f32>(0.0))) * CLOUD_CELL - om) * inv;
    let every = abs(CLOUD_CELL * inv);
    var t = t0;
    var n = vec3<f32>(0.0, -1.0, 0.0); // the face the ray came in through
    var through = 1.0;
    var lit = vec3<f32>(0.0);
    var first = -1.0;
    for (var i = 0; i < 96; i++) {
        if (t > t_end || through < 0.03) { break; }
        let den = cloud_cell(cell);
        if (den > 0.0) {
            if (first < 0.0) { first = t; }
            // shadow: the voxels towards the light
            let face = om + d * t - n * 0.5;
            var before = 0.0;
            for (var j = 1; j <= 3; j++) {
                let q = face + key * (CLOUD_CELL * (f32(j) - 0.3));
                before += select(0.0, 1.0, cloud_cell(vec3<i32>(floor(q / CLOUD_CELL))) > 0.0);
            }
            let sun = exp(-before * 0.9);
            // Tops take the sky, sides half of it, undersides what the ground
            // sends up. Daylight also soaks through: thin cloud glows, only
            // the heart of a thick bank is grey underneath.
            let around = mix(below, above, n.y * 0.5 + 0.5) * (0.8 + 0.2 * sun) + soaked * (1.0 - den)
                + ember * (0.45 + 0.9 * max(dot(n, from_it), 0.0)) * (1.0 - 0.5 * den);
            let colour = 0.95 * (kc * (max(dot(n, key), 0.0) * 0.58 + fwd * 0.2) * sun + around) * (1.0 - 0.55 * P.lights_f.w);
            // (hardly any shows through: the edges of the cubes behind would
            // lie over those in front as a lattice)
            let alpha = min(0.86 + 0.5 * den, 1.0);
            lit += through * alpha * colour;
            through *= 1.0 - alpha;
        }
        // next voxel
        t = min(leave.x, min(leave.y, leave.z));
        let axis = select(select(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0), leave.y < leave.z), vec3<i32>(1, 0, 0), leave.x < leave.y && leave.x < leave.z);
        leave += every * vec3<f32>(axis);
        cell += way * axis;
        n = -vec3<f32>(way * axis);
    }
    if (first < 0.0) { return clear; }
    // far clouds fade into the haze at the horizon
    let fade = exp(-first / 9000.0) * smoothstep(0.01, 0.07, d.y);
    return vec4<f32>(lit * fade, mix(1.0, through, fade));
}

// The sky seen along a ray from o (grid-local cells): with its clouds, and
// through the snow that falls.
fn sky(o: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let c = clouds(o, d);
    return mix(air_colour(d), sky_base(d) * c.w + c.rgb, exp(-snow_depth(SNOW_HIGH / max(d.y, 0.05))));
}

// The key light left at pm by the clouds from `start` metres up. The solar
// disc blurs the small edges of a cloud's shadow on the land: integrate its
// continuous density rather than projecting 20 m squares.
fn cloud_shadow_from(pm: vec3<f32>, start: f32, key: vec3<f32>) -> f32 {
    let step = (CLOUD_HI - start) / 4.0;
    var depth = 0.0;
    for (var k = 0; k < 4; k++) {
        let y = start + (f32(k) + 0.5) * step;
        depth += cloud_density(pm + key * ((y - pm.y) / key.y));
    }
    return mix(1.0, exp(-depth * step / (45.0 * max(key.y, 0.35))), 0.86);
}

fn cloud_shadow(p: vec3<f32>) -> f32 {
    let key = normalize(P.sun_dir.xyz);
    if (P.sky_sun.w <= 0.001 || key.y < 0.03) { return 1.0; }
    let pm = cloud_frame(p);
    if (pm.y >= CLOUD_HI) { return 1.0; }
    let foot = pm.xz + key.xz * ((CLOUD_LO - pm.y) / key.y);
    let at = foot / CLOUD_CELL - vec2<f32>(P.cloud_map.xy);
    if (pm.y > CLOUD_LO || any(at < vec2<f32>(0.5)) || any(at > vec2<f32>(f32(CLOUD_SHADE) - 0.5))) {
        // among the clouds, or far off
        return cloud_shadow_from(pm, max(CLOUD_LO, pm.y), key);
    }
    return textureSampleLevel(cloud_shade, look_samp, at / vec2<f32>(f32(CLOUD_SHADE), f32(CLOUD_SHADE + 1)), 0.0).r;
}

@compute @workgroup_size(8, 8, 1)
fn shade_clouds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = vec2<i32>(gid.xy);
    if (at.y < CLOUD_SHADE) {
        let foot = (vec2<f32>(P.cloud_map.xy + at) + 0.5) * CLOUD_CELL;
        let lit = cloud_shadow_from(vec3<f32>(foot.x, CLOUD_LO, foot.y), CLOUD_LO, normalize(P.sun_dir.xyz));
        textureStore(cloud_shade_out, at, vec4<f32>(lit, 0.0, 0.0, 1.0));
    } else if (at.y == CLOUD_SHADE && at.x < 2) {
        // light from the sky around, mostly grey: on top, on the sides, beneath
        let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
        let zenith = sky_base(vec3<f32>(0.0, 1.0, 0.0));
        let horizon = sky_base(normalize(vec3<f32>(1.0, 0.1, 0.3)));
        let above = mix(vec3<f32>(dot(zenith, lum)), zenith, 0.3) * 2.2 + P.key_light.rgb * 0.06;
        let below = mix(vec3<f32>(dot(horizon, lum)), horizon, 0.5) * 1.02;
        textureStore(cloud_shade_out, at, vec4<f32>(select(below, above, at.x == 0), 1.0));
    }
}
