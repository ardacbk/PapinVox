// Persistent gas voxels. The stored channels are heat, unburnt gas,
// updraft and spent gas. Only material cells inject fuel. Across a face the
// backtrace enters the neighbouring page, including its interpolation halo.
struct Burner { origin: vec4<f32>, rotation: vec4<f32>, boxes: array<u32,32> };
// `open`: how much of the wind gets to its corners, four bits each, x first.
struct Page { origin: vec4<f32>, previous: array<u32, 27>, open: u32 };
// wind: xy = how fast it carries gas along (m/s), z = references to fuel.
struct Climate { clock: vec4<f32>, wind: vec4<f32> };
@group(0) @binding(0) var<storage, read> sources: array<Burner>;
@group(0) @binding(1) var<storage, read_write> fuel: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> pages: array<Page>;
@group(0) @binding(3) var<storage, read> gas: Climate;
@group(0) @binding(4) var previous: texture_3d<f32>;
@group(0) @binding(5) var next_gas: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(6) var turbulence: texture_3d<f32>;
@group(0) @binding(7) var linear_sample: sampler;
@group(0) @binding(8) var<storage, read_write> bounds: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> seeds: array<u32>;

fn atlas_offset(id: u32) -> vec3<u32> {
    return vec3<u32>(id & 7u, (id >> 3u) & 7u, id >> 6u) * 18u;
}

fn address(id: u32, p: vec3<u32>) -> u32 {
    return id * 5832u + p.x + 18u * (p.y + 18u * p.z);
}

// The share of the wind at a place of a page (0..16 on each axis). Pages
// next to each other have their corners in common.
fn open_at(word: u32, at: vec3<f32>) -> f32 {
    let f = clamp(at / 16.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = vec4<f32>((vec4<u32>(word) >> vec4<u32>(0u,4u,8u,12u)) & vec4<u32>(15u));
    let high = vec4<f32>((vec4<u32>(word) >> vec4<u32>(16u,20u,24u,28u)) & vec4<u32>(15u));
    let row = mix(low, high, f.z);
    return mix(mix(row.x,row.y,f.x), mix(row.z,row.w,f.x), f.y) / 15.0;
}

// How far exhaust goes to the side for each cell up (flames.rs `lean`).
fn lean(wind: vec2<f32>, cell: f32) -> vec2<f32> {
    let over = wind / (2.2 * sqrt(max(cell * 8.0, 0.08) / 0.42));
    return over * min(1.0, 1.5 / max(length(over), 0.001));
}

// Apply the same kernel to all solid patches. Splitting a surface at
// an arbitrary brick boundary must leave the supply unchanged.
fn deposit(tile: u32, lane: vec3<u32>, centre: vec3<f32>, half: vec3<f32>, height: f32, strength: f32, over: vec2<f32>) {
    // A flame height is the mixing length of its unburnt exhaust.
    // Deposit it above the emitting surface, even on the first step.
    // Neighbouring jets still feed the same turbulent gas cells.
    // In the wind it goes as far, but over to the side.
    let reach = min(height,16.0) / sqrt(1.0 + dot(over,over));
    let end = vec3<f32>(over.x,1.0,over.y) * reach;
    let lo = vec3<i32>(max(floor(centre - half - 0.5 + min(end,vec3<f32>(0.0))), vec3<f32>(0.0)));
    let hi = vec3<i32>(min(ceil(centre + half + 1.5 + max(end,vec3<f32>(0.0))), vec3<f32>(18.0)));
    let start = lo + vec3<i32>(lane);
    for (var z = start.z; z < hi.z; z += 4) {
        for (var y = start.y; y < hi.y; y += 4) {
            for (var x = start.x; x < hi.x; x += 4) {
                let p = vec3<u32>(u32(x), u32(y), u32(z));
                let offset = vec3<f32>(p) - 0.5 - centre;
                let above = max(offset.y-half.y,0.0);
                let exhaust = 1.0 - smoothstep(0.12,1.07,above/max(reach,0.5));
                let delta = max(abs(offset-vec3<f32>(over.x,1.0,over.y)*above)-half,vec3<f32>(0.));
                let weight = exhaust * (1.0 - smoothstep(0.04, 1.31, length(delta))) * strength;
                // Keep the local progress of the winning jet with its
                // supply. A tie favours the hotter source. Twelve bits
                // suffice for reach: the feed rate saturates below 10.
                let length_code = u32(min(height * 256.0, 4095.0));
                let fresh = clamp(1.0 - above / max(reach,0.5), 0.0, 1.0);
                let q = (length_code << 4u) | u32(round(15.0*fresh));
                atomicMax(&fuel[address(tile,p)], (u32(weight * 65535.0) << 16u) | q);
            }
        }
    }
}

fn unpack_cell(word: u32) -> vec3<f32> {
    return vec3<f32>(vec3<u32>(word,word>>3u,word>>6u)&vec3<u32>(7u));
}

fn rotate_vector(v: vec3<f32>, r: vec4<f32>) -> vec3<f32> {
    return v+2.0*cross(r.xyz,cross(r.xyz,v)+r.w*v);
}

@compute @workgroup_size(4,4,4)
fn inject(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
    let index=wg.x+256u*wg.y;
    if index>=u32(gas.wind.z) {return;}
    let key=seeds[index];
    let tile=key&511u;
    let id=key>>9u;
    let page=pages[tile].origin;
    let open=pages[tile].open;
    let pos=sources[id].origin;
    let rot=sources[id].rotation;
    let basis=mat3x3<f32>(
        rotate_vector(vec3<f32>(1,0,0),rot),
        rotate_vector(vec3<f32>(0,1,0),rot),
        rotate_vector(vec3<f32>(0,0,1),rot));
    let extent=mat3x3<f32>(abs(basis[0]),abs(basis[1]),abs(basis[2]));
    // One reference per brick and page, with up to 32 compact boxes.
    // The gap between disjoint patches gets no fuel of its own.
    for (var i=0u; i<32u; i++) {
        let word=sources[id].boxes[i];
        if word==0u {break;}
        let lo=unpack_cell(word-1u);
        let hi=unpack_cell((word-1u)>>9u)+1.0;
        let centre=(pos.xyz-page.xyz+basis*((lo+hi)*0.5))/page.w;
        let size=hi-lo;
        let wide=extent*size;
        let ratio=(size.x*size.y*size.z)/max(1.0,wide.x*wide.y*wide.z);
        let strength=0.64+0.36*sqrt(min(1.0,ratio));
        let over=lean(gas.wind.xy*open_at(open,centre),page.w/gas.clock.z);
        deposit(tile,lane,centre,0.5*wide/page.w,pos.w/page.w,strength,over);
    }
}

fn sample_gas(id: u32, local: vec3<f32>) -> vec4<f32> {
    let origin=pages[id].origin;
    var sample_at=local;
    if gas.clock.w != origin.w {
        let old_origin=floor((origin.xyz+8.0*origin.w)/(16.0*gas.clock.w))*16.0;
        sample_at=(origin.xyz+origin.w*local)/gas.clock.w-old_origin;
    }
    let d = vec3<i32>(floor(sample_at / 16.0));
    if any(abs(d) > vec3<i32>(1)) { return vec4<f32>(0.0); }
    let old = pages[id].previous[u32(13 + d.x + 3*d.y + 9*d.z)];
    if old == 0xffffffffu { return vec4<f32>(0.0); }
    let p = vec3<f32>(atlas_offset(old)) + (sample_at - vec3<f32>(d)*16.0) + 1.0;
    return textureSampleLevel(previous, linear_sample, p / 144.0, 0.0);
}

// A tileable detail texture cannot drive the bulk motion. Sources
// separated by its period would all swell and bend together. Give
// every vertex in the unwrapped gas lattice its own velocity vector.
// Backtraces on either side of a page seam share the same vertices.
fn gust_at(p: vec3<u32>) -> vec3<f32> {
    var h = p.x * 73856093u + p.y * 19349663u + p.z * 83492791u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h ^= h >> 16u;
    return vec3<f32>(vec3<u32>(h, h >> 10u, h >> 20u) & vec3<u32>(1023u)) / 1023.0 - 0.5;
}

fn gust_layer(p: vec3<u32>, f: vec2<f32>) -> vec3<f32> {
    let x = vec3<u32>(1,0,0);
    let y = vec3<u32>(0,1,0);
    return mix(mix(gust_at(p),gust_at(p+x),f.x),
               mix(gust_at(p+y),gust_at(p+x+y),f.x),f.y);
}

fn gust(at: vec3<f32>) -> vec3<f32> {
    let p = bitcast<vec3<u32>>(vec3<i32>(floor(at)));
    let q = fract(at);
    let f = q*q*(3.0-2.0*q);
    return mix(gust_layer(p,f.xy),gust_layer(p+vec3<u32>(0,0,1),f.xy),f.z);
}

fn eddy(p: vec3<f32>) -> f32 {
    return textureSampleLevel(turbulence,linear_sample,p,0.0).r - 0.5;
}

@compute @workgroup_size(6,6,6)
fn transport(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.z / 18u;
    let voxel = vec3<u32>(gid.xy,gid.z % 18u);
    let q = vec3<f32>(voxel) - 0.5;
    let source = atomicExchange(&fuel[address(id,voxel)],0u);
    let supply = f32(source >> 16u) / 65535.0;
    let origin = pages[id].origin;
    let cell = origin.w / gas.clock.z;
    let scale = max(cell * 8.0, 0.08);
    let at = (origin.xyz / gas.clock.z + q * cell) / scale;
    let clock = gas.clock.x * sqrt(0.42 / scale);
    let dt = gas.clock.y;
    let tick = dt * sqrt(0.42 / scale);
    let here = sample_gas(id,q);
    // Pressure gradients draw cool air into a column. Above the burning
    // front the stored updraft keeps pulling gas up even after fuel is gone.
    let v = at * vec3<f32>(1.48,0.96,1.48) - vec3<f32>(0.52,3.48,-0.24) * clock;
    let gusts = gust(v);
    let drift = gas.wind.xy * open_at(pages[id].open,q);
    let rise = (1.21 + 1.17 * here.b + 0.52 * here.r) * sqrt(scale / 0.42);
    let dx = vec3<f32>(1.,0.,0.);
    let dz = vec3<f32>(0.,0.,1.);
    let draw = vec2<f32>(sample_gas(id,q+dx).b - sample_gas(id,q-dx).b,sample_gas(id,q+dz).b - sample_gas(id,q-dz).b);
    let wind = vec3<f32>(drift.x+draw.x,rise,drift.y+draw.y) + gusts * vec3<f32>(3.1,3.7,3.1) * sqrt(scale / 0.42);
    let back = q - wind * (dt / cell);
    let old = sample_gas(id,back);
    let local = eddy(at * 0.85 - vec3<f32>(0.11,2.9,0.14)*clock + gusts * 0.58);
    let h = f32((source >> 4u) & 4095u) / 256.0;
    let rate = clamp(sqrt(h * 0.15), 0.55, 1.18);
    let jets = clamp(0.90 + 1.30*gusts.y + local*1.25, 0.47, 1.22);
    // A hot surface supplies gas continuously. Turbulent entrainment
    // modulates the dilute outer plume, not the dense fuel at its root.
    let feed = supply * rate * mix(jets, 1.0, supply);
    let fuel_left = max(feed, old.g - tick * (1.75 - 1.3*local));
    let reacted = min(old.g, tick * (1.75 - 1.3*local));
    let cooled = max(0.0, old.r - tick * (2.92 + 0.60*old.r - 3.35*gusts.y - local));
    let heat = max(feed,cooled + reacted*0.75);
    let lift = clamp(old.b + tick * (heat*5.5 - 1.6*old.b - 0.48),0.0,1.0);
    // Age the exhaust as it rises. Incoming fuel displaces the spent
    // fraction locally, including at a new source partway up a column.
    // Store the tracer weighted by heat so interpolation with cold air
    // cannot turn an old, thin tip into a fresh, yellow core.
    let burnt = min(1.0, old.a / max(old.r, 1.0/255.0) + dt * rise / scale);
    let injected = 1.0 - f32(source & 15u) / 15.0;
    let spent = mix(burnt, injected, feed / max(heat, 1.0/65535.0));
    let state = vec4<f32>(heat,fuel_left,lift,min(1.0,heat)*spent);
    textureStore(next_gas,vec3<i32>(atlas_offset(id)+voxel),state);
    if heat>0.08 {
        atomicOr(&bounds[4u*id],1u<<voxel.x);
        atomicOr(&bounds[4u*id+1u],1u<<voxel.y);
        atomicOr(&bounds[4u*id+2u],1u<<voxel.z);
    }
}
