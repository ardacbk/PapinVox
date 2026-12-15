// Shared climate field in world metres. See the demo's weather module.
fn cold_belt(local: vec2<f32>) -> f32 {
    let p = local / (10.0 * f32(P.resolution.w)) + P.snow.zw;
    let cold = sin((p.x - 40.0 - P.snow.y) * 0.038 + 0.32 * sin(p.y * 0.052) + 0.12 * sin(p.y * 0.18));
    return smoothstep(-0.19,0.32,cold);
}
// Optical depth through the lower atmosphere. All distances are metres.
fn air_scatter(metres: f32, mid_height: f32) -> vec3<f32> {
    let low_air = 1.0 - smoothstep(35.0, 230.0, mid_height);
    // The flakes occupy just the space near the eye. Beyond it the
    // suspended snow scatters daylight as a soft, cold haze.
    let veil = max(metres - 3.0, 0.0) * 0.007 * P.cam_up.w;
    let depth = veil + max(metres - 10.0, 0.0) * mix(0.00036, 0.00110, low_air) * (1.0 + 1.6 * P.lights_f.w);
    return vec3<f32>(1.0) - exp(-depth * vec3<f32>(0.78, 0.98, 1.24));
}

fn air_colour(dir: vec3<f32>) -> vec3<f32> {
    let to_sun = max(dot(dir, P.sky_sun.xyz), 0.0);
    let glow = to_sun * to_sun * to_sun * (1.0 - smoothstep(0.05, 0.70, P.sky_sun.y));
    let day = mix(vec3<f32>(0.49, 0.57, 0.64), vec3<f32>(0.91, 0.66, 0.39), glow);
    return mix(day, vec3<f32>(0.018, 0.026, 0.05), P.key_light.w);
}
