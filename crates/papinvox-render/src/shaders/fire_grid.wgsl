// Hot gas uses the same first-hit grid traversal as solid voxels. Heat
// transport can use larger cells. Geometry uses a 2x2x2 subdivision of
// each world voxel. No continuous opacity, camera-facing cards or blended
// edges. All rays hitting a face see one quantised temperature.
struct FirePage { origin: vec4<f32>, previous: array<u32, 27>, pad: u32 };
@group(1) @binding(0) var<storage,read> fire_pages: array<FirePage>;
@group(1) @binding(1) var<storage,read> fire_bounds: array<vec4<u32>>;
@group(1) @binding(2) var hot: texture_3d<f32>;
@group(1) @binding(3) var eddies: texture_3d<f32>;
@group(1) @binding(4) var fire_sampler: sampler;

fn fire_low(page:vec4<f32>,mask:vec3<u32>) -> vec3<f32> {
    return page.xyz + page.w * max(vec3<f32>(0.0),vec3<f32>(firstTrailingBit(mask))-2.0);
}

fn fire_high(page:vec4<f32>,mask:vec3<u32>) -> vec3<f32> {
    return page.xyz + page.w * min(vec3<f32>(16.0),vec3<f32>(firstLeadingBit(mask))+1.0);
}

fn fire_tile(id:u32) -> vec3<f32> {
    return vec3<f32>(vec3<u32>(id&7u,(id>>3u)&7u,id>>6u))*18.0+1.0;
}

// Two scales of eddies carried by the same updraft. Their phase is shared
// in world space across all sources. There is no per-source silhouette.
fn fire_cell(p:vec3<f32>, origin:vec4<f32>, tile:vec3<f32>, cpm:f32) -> f32 {
    let q = (p-origin.xyz)/origin.w;
    let g = textureSampleLevel(hot,fire_sampler,(tile+q)/144.0,0.0);
    if g.r < 0.09 {return -1.0;}
    let time = P.sun_dir.w;
    let wind = P.sway.zw*(0.1+0.3*P.sway.y);
    let drift = vec3<f32>(wind.x,1.48,wind.y)*time;
    let broad = textureSampleLevel(eddies,fire_sampler,(p/cpm-drift)*vec3<f32>(2.5,1.1,2.5),0.0).r;
    let fine = textureSampleLevel(eddies,fire_sampler,(p/cpm-drift*1.4)*vec3<f32>(5.95,2.98,5.95)+vec3<f32>(0.37,0.11,0.73),0.0).r;
    let n = 0.64*broad+0.36*fine-0.5;
    let front = g.r + n*(0.83+0.71*g.b) - 0.295;
    if front <= 0.0 {return -1.0;}
    // A first-hit ray usually ends at the cool rim. The unspent fuel
    // and heat carried along a rising eddy give the rim hot streaks too.
    let plume = (p/cpm-drift*0.83)*vec3<f32>(1.65,0.69,1.65);
    let mix_at = plume + vec3<f32>(0.11*n,0.37,0.12*(broad-0.5));
    let stream = textureSampleLevel(eddies,fire_sampler,mix_at.zxy,0.0).r;
    let heat = clamp(0.25 + 0.97*front + 0.24*g.g - 0.18*g.a + 0.94*(stream-0.5) + 0.39*(fine-0.5),0.,0.999);
    return (floor(heat*8.0)+0.5)*0.125;
}


// rgb contains the emissive colour. A negative distance marks a miss.
fn fire_ray(eye:vec3<f32>, dir:vec3<f32>, inv:vec3<f32>, origin:vec4<f32>, tile:vec3<f32>,
            first:f32, last:f32, face_in:vec3<bool>) -> vec4<f32> {
    let cpm = 10.0*f32(P.resolution.w);
    let step = sign(inv);
    // Double the resolution on all axes in the same physical volume.
    // The DDA stays in half-cell coordinates and t stays in world units.
    let delta = 0.5*abs(inv);
    var cell = floor(2.0*(eye+dir*(first+0.001)));
    var edges = (0.5*(cell+max(step,vec3<f32>(0.0)))-eye)*inv;
    var t = first;
    var face = face_in;
    loop {
        let p = 0.5*(cell+0.5);
        let heat = fire_cell(p,origin,tile,cpm);
        if heat>=0.0 {
            let shade = select(select(0.74,0.9,face.x),1.16,face.y);
            return vec4<f32>(fire_colour(heat)*shade,t);
        }
        t = min(edges.x,min(edges.y,edges.z));
        if t>=last {break;}
        face = edges<=vec3<f32>(t);
        cell+=select(vec3<f32>(0.),step,face);
        edges+=select(vec3<f32>(0.),delta,face);
    }
    return vec4<f32>(-1.0);
}
