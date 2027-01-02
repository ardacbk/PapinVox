// Light, air and climate, shared by every pass that shades something.

// Sunlight: golden when the sun is low, gone below the horizon; moonlight at
// night (the CPU works it out).
fn sun_light() -> vec3<f32> {
    return P.key_light.rgb;
}

// Light from the sky on a face whose normal points `up` (0 = down, 1 = up):
// blue, weaker than the sun so that sunlit faces stand out; a dim blue at night.
fn sky_fill(up: f32) -> vec3<f32> {
    var day = mix(vec3<f32>(0.10, 0.12, 0.16), vec3<f32>(0.33, 0.47, 0.76), up);
    // early and late the sky gives less light: what the low sun misses goes
    // deep, and stays cool beside its gold
    let low = 1.0 - smoothstep(0.12, 0.6, P.sky_sun.y);
    day *= mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.72, 0.80), low);
    let night = mix(vec3<f32>(0.012, 0.015, 0.026), vec3<f32>(0.030, 0.042, 0.080), up);
    return mix(day, night, P.key_light.w) * (1.0 - 0.3 * P.lights_f.w) + vec3<f32>(0.62, 0.72, 1.0) * (P.lights_f.z * (0.35 + 0.65 * up));
}

// Shared climate field in world metres. See the demo's weather module.
fn cold_belt(local: vec2<f32>) -> f32 {
    let p = local / (10.0 * DM) + P.snow.zw;
    let cold = sin((p.x - 40.0 - P.snow.y) * 0.038 + 0.32 * sin(p.y * 0.052) + 0.12 * sin(p.y * 0.18));
    return smoothstep(-0.19,0.32,cold);
}
// Optical depth of the snow in the air along so many metres. The flakes
// occupy just the space near the eye. Beyond it the suspended snow scatters
// daylight as a soft, cold haze, up to SNOW_HIGH metres.
const SNOW_HIGH: f32 = 60.0;
fn snow_depth(metres: f32) -> f32 {
    return max(metres - 3.0, 0.0) * 0.007 * P.cam_up.w;
}
// Optical depth through the lower atmosphere. All distances are metres.
fn air_scatter(metres: f32, mid_height: f32) -> vec3<f32> {
    let low_air = 1.0 - smoothstep(35.0, 230.0, mid_height);
    // (mornings and evenings are hazy: one hill stands out from the next)
    let low_sun = 1.0 - smoothstep(0.10, 0.62, P.sky_sun.y);
    let depth = snow_depth(metres) + max(metres - 10.0, 0.0) * mix(0.00026, 0.00074, low_air) * (1.0 + 0.9 * low_sun + 1.6 * P.lights_f.w);
    return vec3<f32>(1.0) - exp(-depth * vec3<f32>(0.78, 0.98, 1.24));
}

fn air_colour(dir: vec3<f32>) -> vec3<f32> {
    let to_sun = max(dot(dir, P.sky_sun.xyz), 0.0);
    let glow = pow(to_sun, 7.0) * (1.0 - smoothstep(0.05, 0.70, P.sky_sun.y));
    let day = mix(vec3<f32>(0.46, 0.60, 0.77), vec3<f32>(1.08, 0.76, 0.43), glow);
    return mix(day, vec3<f32>(0.018, 0.026, 0.05), P.key_light.w);
}
