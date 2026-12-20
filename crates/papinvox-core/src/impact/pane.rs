//! A crack travels through a continuous sheet. The strike direction
//! decides the entry side and the thickness of the crushed cone. The
//! thinnest material axis decides the fracture plane, even at grazing
//! incidence. Neither a second pane behind it nor a disconnected piece
//! across an air gap belongs to the sheet.
use super::*;
use glam::Vec2;

pub(super) fn shatter(get: impl Fn(IVec3) -> MaterialId, centre: Vec3, d: &Damage, seed: u32, lo: IVec3, hi: IVec3) -> Vec<(IVec3, MaterialId)> {
    let radius = d.crush.max(d.crack);
    let a = (centre - radius).floor().as_ivec3().max(lo);
    let b = (centre + radius).ceil().as_ivec3().min(hi);
    let glass = |c: IVec3| c.cmpge(a).all() && c.cmple(b).all() && fracture(get(c)) == Fracture::Shatter;
    let entry = centre - d.axis * (0.4 * d.crush);
    let mut root = None;
    // The damage centre may lie beyond the back face of a thin pane.
    // Search from first contact, allowing for a rounded physics cell.
    for i in 0..=(d.crush * 0.8).ceil() as i32 + 1 {
        let p = (entry + d.axis * (i as f32 * 0.5)).floor().as_ivec3();
        if glass(p) {
            root = Some(p);
            break;
        }
    }
    let Some(root) = root.or_else(|| {
        let r = crate::res();
        let p = entry.floor().as_ivec3();
        let mut best = None;
        let mut nearest = f32::INFINITY;
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let c = p + IVec3::new(x, y, z);
                    let dist = (c.as_vec3() + 0.5 - entry).length_squared();
                    if dist < nearest && glass(c) {
                        nearest = dist;
                        best = Some(c);
                    }
                }
            }
        }
        best
    }) else {
        return vec![];
    };

    let mut w = 0;
    let mut thin = f32::INFINITY;
    for axis in 0..3 {
        let mut width = 1;
        for side in [-1, 1] {
            let mut c = root;
            c[axis] += side;
            while glass(c) {
                width += 1;
                c[axis] += side;
            }
        }
        let score = width as f32 / (1. + 0.5 * d.axis[axis].abs());
        if score < thin {
            thin = score;
            w = axis;
        }
    }
    let (u, v) = ((w + 1) % 3, (w + 2) % 3);
    let mut normal = IVec3::ZERO;
    normal[w] = 1;
    let mut right = IVec3::ZERO;
    right[u] = 1;
    let mut up = IVec3::ZERO;
    up[v] = 1;
    let dim = b - a + 1;
    let index = |c: IVec3| ((c[u] - a[u]) + dim[u] * (c[v] - a[v])) as usize;
    let mut seen = vec![false; (dim[u] * dim[v]) as usize];
    seen[index(root)] = true;
    let mut stack = vec![root];
    let mut out = vec![];
    let cracks = Spokes::new(d, seed);
    let sign = if d.axis[w] < 0. { -1. } else { 1. };
    // A sharp cone punches a small entry and spalls a wider exit.
    // The rest of the energy runs along hairline, branching fractures.
    let start = Vec2::new(centre[u], centre[v]);
    while let Some(p) = stack.pop() {
        let flat = Vec2::new(p[u] as f32, p[v] as f32) + 0.5 - start;
        let distance = flat.length_squared();
        if distance > radius * radius {
            continue;
        }
        for step in [right, -right, up, -up] {
            let q = p + step;
            if q.cmpge(a).all() && q.cmple(b).all() && !seen[index(q)] {
                seen[index(q)] = true;
                if glass(q) {
                    stack.push(q);
                }
            }
        }
        let split = distance <= d.crack * d.crack && cracks.on_crack(flat);
        if !split && distance > (1.1 * d.crush).powi(2) {
            continue;
        }
        let mut low = p;
        while glass(low - normal) {
            low -= normal;
        }
        let mut c = low;
        while glass(c) {
            let depth = (c[w] as f32 + 0.5 - entry[w]) * sign;
            let spall = (0.45 * d.crush + depth * 0.36).clamp(0.32 * d.crush, d.crush);
            let edge = 0.91 + 0.18 * unit(hash3(seed, c));
            if split || (depth.abs() < 1.65 * d.crush && distance <= (spall * edge).powi(2)) {
                out.push((c, get(c)));
            }
            c += normal;
        }
    }
    out.sort_unstable_by_key(|c| (c.0.z, c.0.y, c.0.x));
    out
}
