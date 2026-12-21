//! The high mountains round [`Scene::Alpine`](crate::gen::Scene::Alpine):
//! what they add to the valley floor, everywhere a pure function of the seed
//! and the place, so any chunk can be made on its own.
//!
//! Broad massifs with pointed crests stand between open valleys. Running
//! water is then drawn into them without simulating it: stripes that follow
//! the slope ([`gullies`]), coarse ones first and each finer set bent along
//! the ones before, so side gullies join the main ones and spurs stand
//! between. Only integer hashes and polynomials are used, so every machine
//! gets the same land.

use crate::rng::{hash2, value_noise};
use glam::Vec2;

/// The most the mountains add, 10 cm units (see the test).
pub(crate) const LIFT_MAX: f32 = 4300.0;
/// Snow lies above this height on gentle ground, 10 cm units.
pub(crate) const SNOW_LINE: f32 = 1800.0;
/// The woods end around this height.
pub(crate) const TREE_LINE: f32 = 1200.0;

/// The side of a square of the widest gullies.
const GULLY_TILE: f32 = 3400.0;
/// How high the crests between them stand over their beds.
const GULLY_DEPTH: f32 = 1150.0;
const GULLY_OCTAVES: u32 = 6;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Sine of `x` whole turns, to a thousandth.
fn sin_turn(x: f32) -> f32 {
    let t = x - x.round();
    let y = 8.0 * t - 16.0 * t * t.abs();
    0.225 * (y * y.abs() - y) + y
}

/// Gradient noise, about -0.7..0.7: rounder and less square than values on a
/// lattice.
fn gradient_noise(seed: u32, p: Vec2) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let (ix, iy) = (cell.x as i32, cell.y as i32);
    let corner = |dx: i32, dy: i32| {
        let h = hash2(seed, ix + dx, iy + dy);
        let g = Vec2::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1))) * 2.0 - 1.0;
        g.dot(f - Vec2::new(dx as f32, dy as f32))
    };
    let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    lerp(lerp(corner(0, 0), corner(1, 0), s.x), lerp(corner(0, 1), corner(1, 1), s.x), s.y)
}

/// Octaves of [`gradient_noise`] turned against each other, about -1..1.
fn folds(seed: u32, mut p: Vec2, octaves: u32) -> f32 {
    let (mut sum, mut amp) = (0.0, 1.0);
    for o in 0..octaves {
        sum += amp * gradient_noise(seed.wrapping_add(o * 1597), p);
        amp *= 0.42;
        p = Vec2::new(1.6 * p.x - 1.2 * p.y + 11.9, 1.2 * p.x + 1.6 * p.y - 5.3);
    }
    sum
}

/// How much of a place is mountain (0 valley, 1 massif).
/// `home` is the middle of the bounded world: open country round it, and
/// mountains in sight of it on every seed.
fn massif(seed: u32, p: Vec2, home: Vec2) -> f32 {
    let r = (p - home).length();
    let bent = p + Vec2::new(gradient_noise(seed ^ 0xA1F1, p / 5200.0), gradient_noise(seed ^ 0xA1F2, p / 5200.0)) * 2600.0;
    let mask = folds(seed ^ 0xA1F0, bent / 14500.0, 2);
    let ring = 0.15 * smoothstep(1800.0, 7000.0, r) * (1.0 - smoothstep(15000.0, 26000.0, r));
    smoothstep(-0.24, 0.38, mask + ring) * smoothstep(900.0, 5200.0, r)
}

/// The crests' own height in a massif, 0..1: long ridges where a slow fold
/// changes sign, rounded over the last metres, higher and lower along the way.
fn crest(seed: u32, p: Vec2) -> f32 {
    let bent = p + Vec2::new(gradient_noise(seed ^ 0xA1F5, p / 3100.0), gradient_noise(seed ^ 0xA1F6, p / 3100.0)) * 1500.0;
    let fold = gradient_noise(seed ^ 0xA1C0, bent / 8800.0) * 3.4;
    let side = 1.0 - ((fold * fold + 0.004).sqrt() - 0.063).min(1.0);
    // straight flanks that run out gently at the foot
    let ridge = side * side / (side + 0.18) * 1.18;
    let along = 0.78 + 0.5 * folds(seed ^ 0xA1C1, bent / 3700.0, 2);
    ridge * along.clamp(0.35, 1.15)
}

/// The land before water cut it: foothills and massifs.
fn bulk(seed: u32, p: Vec2, home: Vec2) -> f32 {
    let hills = value_noise(seed ^ 0xA1A0, p.x / 2300.0, p.y / 2300.0) * 0.65 + value_noise(seed ^ 0xA1A1, p.x / 890.0 + 3.1, p.y / 890.0) * 0.35;
    let hills = hills * (330.0 + 240.0 * smoothstep(1500.0, 6000.0, (p - home).length()));
    let m = massif(seed, p, home);
    if m == 0.0 {
        return hills;
    }
    hills + m * (250.0 + m.sqrt() * 3100.0 * crest(seed, p))
}

/// Stripes along `run` (across the slope, as long as the slope is steep) at
/// `p` in tiles: (height -1..1, its slope across the stripes).
fn stripes(seed: u32, p: Vec2, run: Vec2) -> (f32, Vec2) {
    let cell = p.floor();
    let f = p - cell;
    let (mut height, mut slope, mut sum) = (0.0, 0.0, 0.0);
    for j in -1..=1 {
        for i in -1..=1 {
            // Each square's stripes begin at a point of its own, in its
            // middle half: the squares looked at then hold every point
            // within reach, and one always is.
            let h = hash2(seed, cell.x as i32 + i, cell.y as i32 + j);
            let at = Vec2::new(i as f32, j as f32) + 0.25 + 0.5 * Vec2::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)));
            let d = f - at;
            let near = 1.0 - d.length_squared() / 1.5;
            if near <= 0.0 {
                continue;
            }
            let w = near * near * near;
            let phase = d.dot(run);
            height += w * sin_turn(phase + 0.25);
            slope -= w * sin_turn(phase);
            sum += w;
        }
    }
    (height / sum, run * (slope / sum))
}

/// What the gullies change at `p` on ground that falls away as `slope`.
fn gullies(seed: u32, p: Vec2, slope: Vec2) -> f32 {
    let across = |v: Vec2| Vec2::new(v.y, -v.x);
    let (mut height, mut bend) = (0.0, Vec2::ZERO);
    let (mut amp, mut tiles) = (0.5, 1.0);
    for o in 0..GULLY_OCTAVES {
        // Steep ground has its stripes closer together, up to a limit:
        // finer ones come with the next octave.
        let mut run = across(slope * 2.3 + bend * 1.5);
        let long = run.length();
        if long > 2.6 {
            run *= 2.6 / long;
        }
        let (h, d) = stripes(seed.wrapping_add(o * 7919), p / GULLY_TILE * tiles, run);
        height += amp * h;
        // (a finer set is as steep as it is narrow)
        bend += d * amp * tiles;
        amp *= 0.43;
        tiles *= 1.93;
    }
    height * GULLY_DEPTH * 0.5
}

/// What the mountains add to the valley floor at (`x`, `z`), 10 cm units;
/// never below zero.
pub(crate) fn lift(seed: u32, x: f32, z: f32, home: Vec2) -> f32 {
    let p = Vec2::new(x, z);
    let base = bulk(seed, p, home);
    // (the meadows round the start stay as they are)
    let wild = smoothstep(1200.0, 4200.0, (p - home).length());
    if wild == 0.0 {
        return base;
    }
    // the slope over 40 m: on a crest its two sides even out, and the
    // gullies begin below it
    const D: f32 = 200.0;
    let side = |d: Vec2| bulk(seed, p + d, home) - bulk(seed, p - d, home);
    let slope = Vec2::new(side(Vec2::X * D), side(Vec2::Y * D)) / (2.0 * D);
    // no hillside falls the same way all along: without this the gullies on
    // a plain slope lie side by side like furrows
    let turn = Vec2::new(gradient_noise(seed ^ 0xA1F3, p / 1150.0), gradient_noise(seed ^ 0xA1F4, p / 1150.0));
    let slope = slope + turn * slope.length() * 0.8;
    // water gathers force down a slope: flat valley floors stay smooth
    let steep = smoothstep(0.05, 0.62, slope.length());
    let rough = value_noise(seed ^ 0xA1D0, x / 95.0, z / 95.0) * 0.6 + value_noise(seed ^ 0xA1D1, x / 37.0, z / 37.0) * 0.4 - 0.5;
    (base + wild * steep * (gullies(seed ^ 0xA1E0, p, slope) + rough * 34.0)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mountains are in sight of the start on any seed, with open country
    /// round it, and nothing rises over the bound the levels are planned with.
    #[test]
    fn every_seed_has_a_valley_among_mountains() {
        let home = Vec2::splat(320.0);
        for seed in [1, 7, 1337, 90210, u32::MAX] {
            let (mut low, mut high, mut top) = (0, 0, 0f32);
            for a in 0..96 {
                let t = a as f32 / 96.0;
                let dir = Vec2::new(sin_turn(t + 0.25), sin_turn(t));
                for k in 1..60 {
                    let p = home + dir * (k as f32 * 450.0);
                    let h = lift(seed, p.x, p.y, home);
                    assert!((0.0..LIFT_MAX).contains(&h), "seed {seed} at {p}: {h}");
                    top = top.max(h);
                    low += usize::from(h < 500.0);
                    high += usize::from(h > SNOW_LINE);
                }
            }
            let near = (0..64)
                .map(|a| lift(seed, home.x + 700.0 * sin_turn(a as f32 / 64.0 + 0.25), home.y + 700.0 * sin_turn(a as f32 / 64.0), home))
                .fold(0.0, f32::max);
            println!("seed {seed}: {low} low, {high} over the snow line, top {:.0} m, round the start {:.0} m", top / 10.0, near / 10.0);
            assert!(near < 420.0 && low > 400 && high > 300 && top > 2400.0, "seed {seed}");
        }
    }

    /// The land has no steps: walking 10 cm changes the height by less than
    /// a steep slope would.
    #[test]
    fn slopes_are_continuous() {
        let home = Vec2::splat(320.0);
        let mut worst = 0f32;
        for i in 0..40 {
            let z = -9000.0 + i as f32 * 611.0;
            let mut last: Option<f32> = None;
            for k in 0..4000 {
                let h = lift(1337, 2500.0 + k as f32, z, home);
                if let Some(l) = last {
                    worst = worst.max((h - l).abs());
                }
                last = Some(h);
            }
        }
        println!("steepest metre: {worst:.2}");
        assert!(worst < 6.0, "{worst}");
    }
}
