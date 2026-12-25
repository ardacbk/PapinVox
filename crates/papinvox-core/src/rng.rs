//! Small deterministic RNG + hash noise (no external deps, identical on all platforms).

#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    pub fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u64() % (hi - lo) as u64) as i32
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

#[inline]
pub fn hash2(seed: u32, x: i32, y: i32) -> u32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x27d4_eb2d) ^ (y as u32).wrapping_mul(0x1656_67b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// A hash as a number in 0..1.
#[inline]
pub(crate) fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// 0 at `a`, 1 at `b`, level at both ends.
#[inline]
pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 2D value noise in 0..=1, smooth-interpolated.
pub fn value_noise(seed: u32, x: f32, y: f32) -> f32 {
    NoiseWalk::new(seed).at(x, y)
}

/// [`value_noise`] at many places close to each other: the square of its
/// lattice met last is kept.
pub(crate) struct NoiseWalk {
    seed: u32,
    square: Option<(i32, i32)>,
    corners: [f32; 4],
}

impl NoiseWalk {
    pub fn new(seed: u32) -> Self {
        Self { seed, square: None, corners: [0.0; 4] }
    }

    #[inline]
    pub fn at(&mut self, x: f32, y: f32) -> f32 {
        let xi = x.floor() as i32;
        let yi = y.floor() as i32;
        if self.square != Some((xi, yi)) {
            self.square = Some((xi, yi));
            self.corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| unit(hash2(self.seed, xi + dx, yi + dy)));
        }
        let fx = x - xi as f32;
        let fy = y - yi as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let [a, b, c, d] = self.corners;
        let ab = a + (b - a) * sx;
        let cd = c + (d - c) * sx;
        ab + (cd - ab) * sy
    }
}

/// 3D value noise in 0..=1, smooth-interpolated (caves, veins, clouds).
pub fn value_noise3(seed: u32, x: f32, y: f32, z: f32) -> f32 {
    let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
    let s = |f: f32| f * f * (3.0 - 2.0 * f);
    let (sx, sy, sz) = (s(x - xi as f32), s(y - yi as f32), s(z - zi as f32));
    let corner = |dx: i32, dy: i32, dz: i32| unit(hash2(hash2(seed, xi + dx, yi + dy), zi + dz, 0x3d));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let plane = |dz: i32| lerp(lerp(corner(0, 0, dz), corner(1, 0, dz), sx), lerp(corner(0, 1, dz), corner(1, 1, dz), sx), sy);
    lerp(plane(0), plane(1), sz)
}

pub fn fbm(seed: u32, x: f32, y: f32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += amp * value_noise(seed.wrapping_add(o * 1013), x * freq, y * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A walk that keeps the square it is in finds the same as one that
    /// begins anew at every place, to the bit.
    #[test]
    fn a_walk_over_the_noise_is_the_noise() {
        let mut rng = Rng::new(3);
        let mut walk = NoiseWalk::new(77);
        let (mut x, mut y) = (-6.0, 4.0);
        for _ in 0..20_000 {
            (x, y) = (x + rng.f32() - 0.45, y + rng.f32() - 0.55);
            assert_eq!(walk.at(x, y).to_bits(), value_noise(77, x, y).to_bits(), "at {x} {y}");
        }
    }
}
