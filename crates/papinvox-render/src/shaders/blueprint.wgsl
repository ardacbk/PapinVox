// One pass over the projected rectangle, independent of the number of
// cells in the stamp. Positions and scene depth are in camera-relative cells.
struct Part { lo: vec4<f32>, hi: vec4<f32> };
struct Blueprint {
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    rect: vec4<f32>,
    params: vec4<u32>,
    parts: array<Part, 64>,
};
@group(0) @binding(10) var<uniform> plan: Blueprint;

@vertex
fn vs_plan(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>,6>(vec2(0.,0.),vec2(1.,0.),vec2(0.,1.),vec2(0.,1.),vec2(1.,0.),vec2(1.,1.));
    let pixel = mix(plan.rect.xy, plan.rect.zw, corners[vi]);
    let uv = pixel / vec2<f32>(plan.right.w, plan.up.w);
    return vec4<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 0.0, 1.0);
}

@fragment
fn fs_plan(@builtin(position) px: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(plan.right.w, plan.up.w);
    let ray = (px.xy - size * 0.5) / plan.forward.w;
    let dir = normalize(plan.forward.xyz + ray.x * plan.right.xyz - ray.y * plan.up.xyz);
    let inv = select(vec3<f32>(1e9), 1.0 / dir, abs(dir) > vec3<f32>(1e-9));
    var dist = 1e8;
    var id = 0u;
    var axis = 0u;
    for (var i = 0u; i < plan.params.x; i++) {
        let a = plan.parts[i].lo.xyz * inv;
        let b = plan.parts[i].hi.xyz * inv;
        let near = min(a,b);
        let far = max(a,b);
        let t = max(near.x, max(near.y,near.z));
        if (t > 0.0 && t < dist && t <= min(far.x,min(far.y,far.z))) {
            dist = t;
            id = i;
            axis = select(select(2u,1u,near.y == t),0u,near.x == t);
        }
    }
    if (dist >= 1e8) { discard; }
    let elem = plan.parts[id];
    let mat = u32(elem.lo.w);
    let dm = f32(plan.params.z);
    let pos = dir * dist - elem.lo.xyz;
    let edge = min(pos,elem.hi.xyz - elem.lo.xyz - pos);
    let span = max(0.2, dist / plan.forward.w) * max(1.0, size.y / 850.0);
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    let close = min(edge[a], edge[b]);
    let line = close < 1.05 * span;
    let foot = pos.y + elem.hi.w < 2.7 * span && (axis != 1u || close < 3.0 * span);
    let blocked = plan.params.y != 0u;
    let src = vec2<i32>(px.xy * vec2<f32>(textureDimensions(depth_in)) / size);
    let depth = textureLoad(depth_in, src, 0).x;
    // Keep contact markings where the joint meets the floor. If a
    // placement intersects existing terrain show the hidden edge dashed.
    if (depth >= 0.0 && dist > depth + max(1.2 * span,0.3)) {
        if (!blocked || !line || fract((px.x + px.y) / 14.0) > 0.55) { discard; }
        return vec4<f32>(1.0,0.17,0.058,0.83);
    }
    if (plan.params.w != 0u && !blocked) {
        let stripe = fract((px.x + px.y) / 14.) < 0.16;
        return vec4<f32>(1.0,0.37,0.05,select(select(0.08,0.39,stripe),0.98,line));
    }
    // Air marks the part of an existing panel that will be cut out.
    if (mat == 0u && !blocked) {
        let stripe = fract((px.x - px.y) / 15.0) < 0.13;
        if (line || stripe) { return vec4<f32>(0.19,0.95,0.76,select(0.40,0.98,line)); }
        return vec4<f32>(0.01,0.055,0.06,0.64);
    }
    // Sample the surface voxel inside this face. The box ends are exact
    // multiples of a cell, so a face viewed from either side has the same
    // coordinates here as in the world after the click.
    var face = vec3<f32>(0.0);
    face[axis] = -sign(dir[axis]);
    let origin = round(P.cam_pos.xyz + elem.lo.xyz) + vec3<f32>(L.origin.xyz);
    let cell = origin + floor(clamp(pos,vec3<f32>(0.0),elem.hi.xyz - elem.lo.xyz - 0.001)) + 0.5;
    let pal = palette[mat];
    var color = pal.rgb;
    if (L.flags.x != 0u && (u32(pal.w) & MAT_FLAG_LOOK) != 0u) {
        let fp = dist / plan.forward.w;
        let lk = look_eval(mat,cell,origin+pos,face,face,pal.rgb,fp);
        color = lk.albedo + lk.emission;
        // Keep the preview legible in shadow. A shallow wash in cut
        // marks reads at a distance without a second ray march.
        if (look_raised(mat)) {
            color *= 1.0 - 0.31 * smoothstep(0.02,0.23,look_relief(mat,cell,face,fp) / dm);
        }
    }
    let light = 0.63 + 0.29 * max(face.y,0.0) + 0.43 * max(dot(face,P.sun_dir.xyz),0.0);
    let base = clamp(color * light * vec3<f32>(1.28,1.15,1.0),vec3<f32>(0.0),vec3<f32>(1.0));
    let key = select(vec3<f32>(1.0,0.69,0.23),vec3<f32>(1.0,0.115,0.046),blocked);
    let foot_ink = select(vec3<f32>(0.21,1.0,0.73),key,blocked);
    if (foot) { return vec4<f32>(foot_ink,0.99); }
    if (line) { return vec4<f32>(key,0.88); }
    let hatch = select(0.0,0.16,blocked && fract((px.x + px.y) / 15.0) < 0.21);
    let fill = select(base,vec3<f32>(0.86,0.058,0.024),blocked);
    return vec4<f32>(fill,select(0.89,0.28 + hatch,blocked));
}
