// Flames as lights, shared by trace.wgsl and particles.wgsl (both have the
// `Light` struct and the uniforms `P`).

// A light as it is this frame. A flame's has its radius stored negative (so
// that mirrors know to show the flame); it is moved and dimmed with the
// tongues of fire before it gets here (lights.rs `flicker`).
fn flame_light(l: Light) -> Light {
    var r = l;
    r.col.w = abs(l.col.w);
    return r;
}

// Colour of fire by its heat (0 at the ragged edge .. 1 in the core).
fn fire_colour(heat: f32) -> vec3<f32> {
    let h = clamp(heat, 0.0, 1.0);
    let low = mix(vec3<f32>(0.75, 0.045, 0.006), vec3<f32>(2.3, 0.42, 0.025), smoothstep(0.02, 0.34, h));
    let mid = mix(low, vec3<f32>(4.1, 1.75, 0.14), smoothstep(0.28, 0.60, h));
    return mix(mid, vec3<f32>(6.2, 4.7, 1.9), smoothstep(0.56, 0.86, h));
}
