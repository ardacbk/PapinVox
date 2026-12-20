struct FlameOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) low: vec3<f32>,
    @location(2) @interpolate(flat) origin: vec4<f32>,
    @location(3) @interpolate(flat) tile: vec3<f32>,
    @location(4) @interpolate(flat) high: vec3<f32>,
};
struct FlamePx {
    @location(0) col: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_flame(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FlameOut {
    let mask = fire_bounds[ii].xyz;
    var o: FlameOut;
    o.pos = vec4<f32>(-2., -2., 0., 1.);
    if mask.x == 0u {return o;}
    let page = fire_pages[ii].origin;
    let lo = fire_low(page,mask);
    let hi = fire_high(page,mask);
    // Only the exit faces, also for an eye inside the box.
    let axis = vi / 12u;
    let side = (vi / 6u) % 2u;
    let camera = P.cam_pos[axis];
    if (side==0u && camera<=lo[axis]) || (side==1u && camera>=hi[axis]) {return o;}
    var uv_list = array<vec2<f32>,6>(vec2<f32>(0.,0.),vec2<f32>(1.,0.),vec2<f32>(1.,1.),vec2<f32>(0.,0.),vec2<f32>(1.,1.),vec2<f32>(0.,1.));
    let uv = uv_list[vi%6u];
    var k = vec3<f32>(f32(side),uv);
    if axis == 1u {k=vec3<f32>(uv.x,f32(side),uv.y);}
    if axis == 2u {k=vec3<f32>(uv,f32(side));}
    o.world = mix(lo,hi,k);
    o.pos = project(o.world);
    o.low = lo;
    o.high = hi;
    o.origin = page;
    o.tile = fire_tile(ii);
    return o;
}

@fragment
fn fs_flame(in:FlameOut)->FlamePx {
    let scene = textureLoad(scene_depth,vec2<i32>(in.pos.xy),0).x;
    let eye = P.cam_pos.xyz;
    let v = in.world-eye;
    let far_t = length(v);
    let dir = v/max(far_t,1e-6);
    let inv = 1.0/select(dir,vec3<f32>(1e-7),abs(dir)<vec3<f32>(1e-7));
    let entry = min((in.low-eye)*inv,(in.high-eye)*inv);
    let first = max(max(entry.x,max(entry.y,entry.z)),0.0);
    let last = min(far_t,scene-0.02);
    if first>=last {discard;}
    let cpm = 10.0*f32(P.resolution.w);
    let hit = fire_ray(eye,dir,inv,in.origin,in.tile,first,last,entry>=vec3<f32>(first));
    if hit.w < 0.0 { discard; }
    let haze = air_scatter(hit.w/cpm,(eye.y+dir.y*hit.w)/cpm);
    var r:FlamePx;
    // Zero history keeps the previous frame's wood or sky off a hot face.
    r.col = vec4<f32>(hit.rgb*(1.0-haze),0.0);
    r.depth = NEAR/max(hit.w*dot(dir,P.cam_fwd.xyz),NEAR);
    return r;
}
