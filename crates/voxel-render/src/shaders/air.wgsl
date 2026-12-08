// Optical depth through the lower atmosphere. All distances are metres.
fn air_scatter(metres: f32, mid_height: f32) -> vec3<f32> {
    let low_air = 1.0 - smoothstep(35.0, 230.0, mid_height);
    let depth = max(metres - 12.0, 0.0) * mix(0.00036, 0.00090, low_air) * (1.0 + 1.6 * P.lights_f.w);
    return vec3<f32>(1.0) - exp(-depth * vec3<f32>(0.78, 0.98, 1.24));
}

fn air_colour(dir: vec3<f32>) -> vec3<f32> {
    let to_sun = max(dot(dir, P.sky_sun.xyz), 0.0);
    let glow = to_sun * to_sun * to_sun * (1.0 - smoothstep(0.05, 0.70, P.sky_sun.y));
    let day = mix(vec3<f32>(0.40, 0.54, 0.72), vec3<f32>(0.89, 0.63, 0.39), glow);
    return mix(day, vec3<f32>(0.018, 0.026, 0.05), P.key_light.w);
}
