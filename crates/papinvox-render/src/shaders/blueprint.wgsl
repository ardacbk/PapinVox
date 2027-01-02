// The construction preview. One pass over the rectangle it covers: each ray
// goes through the boxes of the parts, and in the nearest ones through the
// cells of their models. Positions and scene depth are in camera-relative
// cells.
struct PlanView {
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    rect: vec4<f32>,
    params: vec4<u32>, // parts, blocked
};
struct PlanPart { lo: vec3<f32>, of_: u32, size: vec3<i32>, tint: u32 };
@group(1) @binding(0) var<uniform> plan: PlanView;
@group(1) @binding(1) var<storage, read> plan_parts: array<PlanPart>;
@group(1) @binding(2) var<storage, read> plan_words: array<u32>;

const PLAN_FULL: u32 = 0x80000000u;

@vertex
fn vs_plan(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>,6>(vec2(0.,0.),vec2(1.,0.),vec2(0.,1.),vec2(0.,1.),vec2(1.,0.),vec2(1.,1.));
    let pixel = mix(plan.rect.xy, plan.rect.zw, corners[vi]);
    let uv = pixel / vec2<f32>(plan.right.w, plan.up.w);
    return vec4<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 0.0, 1.0);
}

struct PlanHit { t: f32, axis: u32, mat: u32 };

// The brick word of a model of `size` at cell `c`: 0 empty, full of one
// material, or where its cells are, counted like all places in a model from
// its own beginning at `table`; and how many cells are like it when it is
// empty, a brick or a whole region of 8.
struct PlanBrick { word: u32, span: i32 };
fn plan_brick(table: u32, size: vec3<i32>, c: vec3<i32>) -> PlanBrick {
    let n = (size + 63) >> vec3<u32>(6u);
    let r = c >> vec3<u32>(6u);
    let region = plan_words[table + u32(r.x + n.x * (r.y + n.y * r.z))];
    if (region == 0u) { return PlanBrick(0u, 64); }
    let b = (c >> vec3<u32>(3u)) & vec3<i32>(7);
    return PlanBrick(plan_words[table + region + u32(b.x + 8 * (b.y + 8 * b.z))], 8);
}

fn plan_cell(table: u32, word: u32, c: vec3<i32>) -> u32 {
    if ((word & PLAN_FULL) != 0u) { return word & 0xffffu; }
    let l = vec3<u32>(c & vec3<i32>(7));
    let i = l.x + 8u * (l.y + 8u * l.z);
    return (plan_words[table + word + i / 2u] >> (16u * (i & 1u))) & 0xffffu;
}

// The material of a part at one of its cells; air outside.
fn plan_at(p: PlanPart, c: vec3<i32>) -> u32 {
    if (any(c < vec3<i32>(0)) || any(c >= p.size)) { return 0u; }
    if ((p.of_ & PLAN_FULL) != 0u) { return p.of_ & 0xffffu; }
    let word = plan_brick(p.of_, p.size, c).word;
    return select(plan_cell(p.of_, word, c), 0u, word == 0u);
}

// Whether another part goes on where part `id` ends, at the cell `c` of it.
fn plan_goes_on(id: u32, c: vec3<i32>) -> bool {
    for (var i = 0u; i < plan.params.x; i++) {
        let off = vec3<i32>(round(plan_parts[id].lo - plan_parts[i].lo));
        if (i != id && plan_at(plan_parts[i], c + off) != 0u) { return true; }
    }
    return false;
}

// The first cell of part `p` along the ray, nearer than `most`.
fn plan_walk(p: PlanPart, dir: vec3<f32>, inv: vec3<f32>, most: f32) -> PlanHit {
    let miss = PlanHit(1e8, 0u, 0u);
    let a = p.lo * inv;
    let b = (p.lo + vec3<f32>(p.size)) * inv;
    let near = min(a, b);
    let far = max(a, b);
    var t = max(near.x, max(near.y, near.z));
    let end = min(far.x, min(far.y, far.z));
    if (t > end || end < 0.0 || t >= most) { return miss; }
    var axis = select(select(2u, 1u, near.y == t), 0u, near.x == t);
    if (t < 0.0) { t = 0.0; }
    if ((p.of_ & PLAN_FULL) != 0u) {
        // (from inside a box there is nothing to see of it)
        if (t == 0.0) { return miss; }
        return PlanHit(t, axis, p.of_ & 0xffffu);
    }
    let step = vec3<i32>(sign(dir));
    let ahead = vec3<i32>(dir > vec3<f32>(0.0));
    var c = clamp(vec3<i32>(floor(dir * t - p.lo + dir * 1e-3)), vec3<i32>(0), p.size - 1);
    var brick = vec3<i32>(-1); // the one `word` is of
    var word = 0u;
    var empty = 8;
    for (var i = 0; i < 900; i++) {
        let b = c >> vec3<u32>(3u);
        if (any(b != brick)) {
            brick = b;
            let found = plan_brick(p.of_, p.size, c);
            word = found.word;
            empty = found.span;
        }
        if (word != 0u) {
            let m = plan_cell(p.of_, word, c);
            if (m != 0u) { return PlanHit(t, axis, m); }
        }
        // on to the next cell, or past all that is empty
        let span = select(1, empty, word == 0u);
        let block = c & vec3<i32>(-span);
        let edge = vec3<f32>(block + ahead * span) + p.lo;
        let next = select(vec3<f32>(1e9), edge * inv, abs(dir) > vec3<f32>(1e-9));
        t = min(next.x, min(next.y, next.z));
        axis = select(select(2u, 1u, next.y == t), 0u, next.x == t);
        c = clamp(vec3<i32>(floor(dir * t - p.lo)), block, block + span - 1);
        c[axis] = select(block[axis] - 1, block[axis] + span, step[axis] > 0);
        if (t >= most || any(c < vec3<i32>(0)) || any(c >= p.size)) { return miss; }
    }
    return miss;
}

@fragment
fn fs_plan(@builtin(position) px: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(plan.right.w, plan.up.w);
    let ray = (px.xy - size * 0.5) / plan.forward.w;
    let dir = normalize(plan.forward.xyz + ray.x * plan.right.xyz - ray.y * plan.up.xyz);
    let inv = select(vec3<f32>(1e9), 1.0 / dir, abs(dir) > vec3<f32>(1e-9));
    // Behind the scene only what is in the way of a blocked piece shows, so
    // the walk of any other ends there. (A pixel of a slanted face may lie a
    // little behind it.)
    let blocked = plan.params.y != 0u;
    let depth = textureLoad(depth_in, vec2<i32>(px.xy * vec2<f32>(textureDimensions(depth_in)) / size), 0).x;
    let coarse = max(1.0, size.y / 850.0);
    let behind = select(max(depth * (1.0 + 1.2 * coarse / plan.forward.w), depth + 0.24 * coarse) + 0.3, 1e8, depth < 0.0);
    var hit = PlanHit(select(behind, 1e8, blocked), 0u, 0u);
    var id = 0u;
    for (var i = 0u; i < plan.params.x; i++) {
        let h = plan_walk(plan_parts[i], dir, inv, hit.t);
        if (h.mat != 0u) { hit = h; id = i; }
    }
    if (hit.mat == 0u) { discard; }
    let part = plan_parts[id];
    let dist = hit.t;
    let axis = hit.axis;
    let mat = hit.mat;
    var face = vec3<f32>(0.0);
    face[axis] = -sign(dir[axis]);
    let pos = dir * dist - part.lo;
    let cell = clamp(vec3<i32>(floor(pos - face * 0.5)), vec3<i32>(0), part.size - 1);
    // An outline where the shape ends beside this face, so that posts,
    // boards and openings read at any distance; `span` is a pixel in cells.
    let span = max(0.2, dist / plan.forward.w) * coarse;
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    var line = false;
    for (var k = 0u; k < 4u; k++) {
        let u = select(a, b, k >= 2u);
        let s = select(-1, 1, (k & 1u) == 1u);
        let in_cell = pos[u] - f32(cell[u]);
        let reach = i32(ceil(1.05 * span));
        if (select(in_cell, 1.0 - in_cell, s > 0) + f32(reach - 1) > 1.05 * span) { continue; }
        // (an eased edge steps back by a cell or two and a groove is one
        // deep: only a real end of a real face counts)
        var q = cell;
        q[u] += s * reach;
        var back = cell;
        back[u] -= s * 3;
        let deeper = q - vec3<i32>(face) * 4;
        if (plan_at(part, q) != 0u || plan_at(part, deeper) != 0u || plan_at(part, back) == 0u || plan_at(part, back + vec3<i32>(face)) != 0u) { continue; }
        line = line || !plan_goes_on(id, q);
    }
    let stripe = fract((px.x + px.y) / 14.0) < 0.16;
    if (dist > behind) {
        if (!(stripe || line)) { discard; }
        return vec4<f32>(1.0,0.17,0.058,select(0.3,0.75,line));
    }
    if (part.tint == 2u && !blocked) {
        return vec4<f32>(1.0,0.37,0.05,select(select(0.16,0.44,stripe),0.98,line));
    }
    if (part.tint == 1u && !blocked) {
        return vec4<f32>(0.19,0.95,0.76,select(select(0.22,0.5,stripe),0.98,line));
    }
    let origin = round(P.cam_pos.xyz + part.lo) + vec3<f32>(L.origin.xyz);
    let pal = palette[mat];
    var color = pal.rgb;
    // (of a blocked piece the colour only shines through)
    if (!blocked && L.flags.x != 0u && (u32(pal.w) & MAT_FLAG_LOOK) != 0u) {
        let fp = dist / plan.forward.w;
        let at = origin + vec3<f32>(cell) + 0.5;
        let lk = look_eval(mat,at,origin+pos,face,face,pal.rgb,fp);
        color = lk.albedo + lk.emission;
        if (look_raised(mat)) {
            color *= 1.0 - 0.31 * smoothstep(0.02,0.23,look_relief(mat,at,face,fp) / DM);
        }
    }
    // what lies in a groove or under a ledge is darker
    var open = 0.0;
    for (var k = 0u; k < 4u; k++) {
        var q = cell + vec3<i32>(face);
        q[select(a, b, k >= 2u)] += select(-2, 2, (k & 1u) == 1u);
        open += select(0.25, 0.0, plan_at(part, q) != 0u);
    }
    let light = (0.63 + 0.29 * max(face.y,0.0) + 0.43 * max(dot(face,P.sun_dir.xyz),0.0)) * (0.7 + 0.3 * open);
    let base = clamp(color * light * vec3<f32>(1.28,1.15,1.0),vec3<f32>(0.0),vec3<f32>(1.0));
    if (blocked) {
        let red = vec3<f32>(1.0,0.115,0.046);
        if (line) { return vec4<f32>(red,0.88); }
        return vec4<f32>(mix(vec3<f32>(0.86,0.058,0.024), base, 0.2),0.34 + select(0.0,0.16,stripe));
    }
    // where it meets the ground
    let foot = cell.y == 0 && pos.y < 2.7 * span;
    if (foot) { return vec4<f32>(0.21,1.0,0.73,0.95); }
    if (line) { return vec4<f32>(1.0,0.69,0.23,0.8); }
    return vec4<f32>(base,select(0.9,0.5,HAS_GLASS && is_glass(mat)));
}
