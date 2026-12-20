// Persistent gas voxels. The stored channels are heat, unburnt gas,
// updraft and soot. Only material cells inject fuel. Across a face the
// backtrace enters the neighbouring page, including its interpolation halo.
struct Burner { centre: vec4<f32>, half: vec4<f32> };
struct Page { origin: vec4<f32>, previous: array<u32, 27>, pad: u32 };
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

fn atlas_offset(id: u32) -> vec3<u32> {
    return vec3<u32>(id & 7u, (id >> 3u) & 7u, id >> 6u) * 18u;
}

fn address(id: u32, p: vec3<u32>) -> u32 {
    return id * 5832u + p.x + 18u * (p.y + 18u * p.z);
}

// Rasterise a patch of fuel into all cells touched by it. A surface shared
// by two input bricks must give the same heat as one continuous surface.
@compute @workgroup_size(4,4,4)
fn inject(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
    let index = wg.x + 256u * wg.y;
    if index >= u32(gas.wind.z) { return; }
    let s = sources[index];
    let lo = vec3<i32>(max(floor(s.centre.xyz - s.half.xyz - 0.5), vec3<f32>(0.0)));
    // A flame height is the mixing length of its unburnt exhaust.
    // Deposit it above the emitting surface, even on the first step.
    // Neighbouring jets still feed the same turbulent gas cells.
    let reach = min(s.centre.w,16.0);
    let hi = vec3<i32>(min(ceil(s.centre.xyz + s.half.xyz + 1.5 + vec3<f32>(0.,reach,0.)), vec3<f32>(18.0)));
    let start = lo + vec3<i32>(lane);
    for (var z = start.z; z < hi.z; z += 4) {
        for (var y = start.y; y < hi.y; y += 4) {
            for (var x = start.x; x < hi.x; x += 4) {
                let p = vec3<u32>(u32(x), u32(y), u32(z));
                let offset = vec3<f32>(p) - 0.5 - s.centre.xyz;
                let above = max(offset.y-s.half.y,0.0);
                let exhaust = 1.0 - smoothstep(0.12,1.07,above/max(reach,0.5));
                let delta = max(abs(offset-vec3<f32>(0.,above,0.))-s.half.xyz,vec3<f32>(0.));
                let weight = exhaust * (1.0 - smoothstep(0.04, 1.31, length(delta))) * (0.64 + 0.72 * fract(s.half.w));
                let q = u32(min(s.centre.w * 256.0, 65535.0));
                atomicMax(&fuel[address(u32(s.half.w),p)], (u32(weight * 65535.0) << 16u) | q);
            }
        }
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
    let v = at * vec3<f32>(0.37,0.24,0.37) - vec3<f32>(0.13,0.87,-0.06) * clock;
    let curl = vec3<f32>(eddy(v),eddy(v.zxy + vec3<f32>(0.31,0.16,0.72)),eddy(v.yzx + vec3<f32>(0.1,0.6,0.1)));
    let drift = gas.wind.xy * 0.093;
    let rise = (1.21 + 1.17 * here.b + 0.52 * here.r) * sqrt(scale / 0.42);
    let dx = vec3<f32>(1.,0.,0.);
    let dz = vec3<f32>(0.,0.,1.);
    let draw = vec2<f32>(sample_gas(id,q+dx).b - sample_gas(id,q-dx).b,sample_gas(id,q+dz).b - sample_gas(id,q-dz).b);
    let wind = vec3<f32>(drift.x+draw.x,rise,drift.y+draw.y) + curl * vec3<f32>(3.1,3.7,3.1) * sqrt(scale / 0.42);
    let back = q - wind * (dt / cell);
    let old = sample_gas(id,back);
    let local = eddy(at * 0.85 - vec3<f32>(0.0,clock*2.9,0.0) + curl * 0.32);
    let h = f32(source & 65535u) / 256.0;
    let rate = clamp(sqrt(h * 0.15), 0.55, 1.18);
    let jets = clamp(0.90 + 1.30*curl.y + local*1.25, 0.47, 1.22);
    // A hot surface supplies gas continuously. Turbulent entrainment
    // modulates the dilute outer plume, not the dense fuel at its root.
    let feed = supply * rate * mix(jets, 1.0, supply);
    let fuel_left = max(feed, old.g - tick * (1.75 - 1.3*local));
    let reacted = min(old.g, tick * (1.75 - 1.3*local));
    let cooled = max(0.0, old.r - tick * (2.92 + 0.60*old.r - 3.35*curl.y - local));
    let heat = max(feed,cooled + reacted*0.75);
    let lift = clamp(old.b + tick * (heat*5.5 - 1.6*old.b - 0.48),0.0,1.0);
    let soot = max(0.0,old.a + reacted * 0.65 - tick * (0.37 + heat * 0.52));
    let state = vec4<f32>(heat,fuel_left,lift,soot);
    textureStore(next_gas,vec3<i32>(atlas_offset(id)+voxel),state);
    if heat>0.08 {
        atomicOr(&bounds[4u*id],1u<<voxel.x);
        atomicOr(&bounds[4u*id+1u],1u<<voxel.y);
        atomicOr(&bounds[4u*id+2u],1u<<voxel.z);
    }
}
