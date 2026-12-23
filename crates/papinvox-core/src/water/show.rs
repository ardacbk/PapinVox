//! The water as cells of the world: what is drawn, dug past and heard.

use super::fall::Air;
use super::ground::{Ground, SKY};
use super::net::{Net, Node};
use super::River;
use crate::material::ids::WATER;
use crate::material::{is_falling, is_water};
use crate::world::{MaterialId, World, AIR, BRICK};
use glam::IVec3;

/// Columns that may change in a tick. The ones that are furthest off
/// come first.
const MOST: usize = 900;

/// Write what node `n` shows, if that is out of date.
fn redraw(ground: &mut Ground, n: &mut Node, top: i32, air: &mut Air, out: &mut Vec<(IVec3, u32, MaterialId)>) {
    let was = n.shown;
    n.shown = top;
    let mut span = |lo: i32, hi: i32, from: MaterialId, m: MaterialId| {
        for by in lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK) {
            let at = IVec3::new(n.col.0, by, n.col.1);
            let own = (at, ground.free(at));
            for (b, free) in std::iter::once(own).chain(ground.strips(at)) {
                // (land that is not loaded is not written either)
                let Some(brick) = ground.world().brick(b) else { continue };
                let now = if from == WATER {
                    // (a fall may come out from under it)
                    if air.sunk.contains(&(b.x, b.y, b.z)) {
                        air.stale.push(b);
                    }
                    brick.bits_where(&|k| k == WATER)
                } else {
                    if brick.bits_where(&is_falling) != [0; 8] {
                        air.sunk.insert((b.x, b.y, b.z));
                    }
                    brick.bits_where(&|k| !is_falling(k)).map(|w| !w)
                };
                for z in 0..BRICK {
                    for y in (by * BRICK).max(lo)..(by * BRICK + BRICK).min(hi) {
                        let shift = 8 * (y - by * BRICK);
                        let mut row = (free[z as usize] & now[z as usize]) >> shift & 0xFF;
                        while row != 0 {
                            let x = row.trailing_zeros();
                            let len = (row >> x).trailing_ones();
                            out.push((b * BRICK + IVec3::new(x as i32, y - by * BRICK, z), len, m));
                            row &= !(((1u64 << len) - 1) << x);
                        }
                    }
                }
            }
        }
    };
    if top > was {
        span(was, top, AIR, WATER);
    } else if top < was {
        span(top, was, WATER, AIR);
    }
}

/// The writes that bring the world up to date with the water.
pub(crate) fn writes(net: &mut Net, air: &mut Air, world: &World, tick: u64) -> Vec<(IVec3, u32, MaterialId)> {
    let mut due: Vec<(i32, (i32, i32, i32), u32)> = vec![];
    for &n in &net.awake {
        let node = &net.nodes[n as usize];
        let top = node.top();
        let off = (top - node.shown).abs();
        if off == 0 {
            continue;
        }
        // a surface that quivers about the edge of a cell stays
        let edge = (node.level - node.shown as f32).abs();
        if off == 1 && edge < 0.8 && node.span.hi >= SKY && node.shown > node.span.lo && node.calm < 8 {
            continue;
        }
        // a ripple of one cell is drawn at 20 Hz, a surge at once
        if off == 1 && (node.col.0 + 2 * node.col.1 + tick as i32).rem_euclid(3) != 0 {
            continue;
        }
        due.push((-off, node.key(), n));
    }
    if due.len() > MOST {
        due.select_nth_unstable(MOST);
        due.truncate(MOST);
    }
    due.sort_unstable();
    let mut out = vec![];
    let mut ground = Ground::new(world);
    for (_, _, n) in due {
        let node = &mut net.nodes[n as usize];
        let top = node.top();
        redraw(&mut ground, node, top, air, &mut out);
    }
    out
}

/// Take the water out of the cells of `bricks` that no node shows it in.
pub(crate) fn clear(net: &Net, world: &World, bricks: &mut Vec<IVec3>, out: &mut Vec<(IVec3, u32, MaterialId)>) {
    let mut ground = Ground::new(world);
    bricks.sort_unstable_by_key(|b| b.to_array());
    bricks.dedup();
    for b in bricks.drain(..) {
        let Some(brick) = world.brick(b) else { continue };
        let wet = brick.bits_where(&|k| k == WATER);
        for (c, free) in ground.shares(b) {
            for y in 0..BRICK {
                let layer = b.y * BRICK + y;
                let shown = net.find(c, layer).map_or(c != (b.x, b.z), |n| layer < net.nodes[n as usize].shown);
                if shown {
                    continue;
                }
                for z in 0..BRICK {
                    let row = (wet[z as usize] & free[z as usize]) >> (8 * y) & 0xFF;
                    (0..BRICK).filter(|x| row >> x & 1 != 0).for_each(|x| out.push((b * BRICK + IVec3::new(x, y, z), 1, AIR)));
                }
            }
        }
    }
}

/// Show the water that falls: where it is now, and no longer where it was.
/// Standing water hides it.
pub(crate) fn falls(net: &Net, air: &mut Air, river: Option<&River>, world: &World, out: &mut Vec<(IVec3, u32, MaterialId)>) {
    let mut ground = Ground::new(world);
    for ((x, y, z), mut want) in air.changed() {
        let b = IVec3::new(x, y, z);
        let Some(brick) = world.brick(b) else { continue };
        // ledges that nothing has touched go on as they were made
        for v in river.into_iter().flat_map(|r| r.veils((x, z))) {
            if !air.sheets.contains_key(&v.lip(v.ledge((x, z)))) && super::Water::untouched(net, world, v.ledge((x, z)), &v) {
                want.add(&v.bits(y * BRICK));
            }
        }
        let want = want.by_material();
        let falling = brick.bits_where(&is_falling);
        let solid = brick.bits_where(&|m| !is_water(m));
        // (water that a node holds is where that shows it from this tick on)
        let mut under = brick.bits_where(&|m| m == WATER);
        for (c, free) in ground.shares(b) {
            for k in 0..BRICK {
                let layer = y * BRICK + k;
                let Some(n) = net.find(c, layer) else { continue };
                let shown = layer < net.nodes[n as usize].shown;
                for (u, f) in under.iter_mut().zip(&free) {
                    let row = f & 0xFF << (8 * k);
                    *u = if shown { *u | row } else { *u & !row };
                }
            }
        }
        let any: [u64; 8] = std::array::from_fn(|k| want[0].1[k] | want[1].1[k]);
        if (0..8).any(|k| any[k] & under[k] != 0) {
            air.sunk.insert((x, y, z));
        } else {
            air.sunk.remove(&(x, y, z));
        }
        let are = want.map(|(m, _)| brick.bits_where(&|k| k == m));
        for k in 0..BRICK as usize {
            let new = |i: usize| (want[i].1[k] & !solid[k] & !under[k] & !are[i][k], want[i].0);
            for (mut row, m) in [new(0), new(1), (falling[k] & !any[k] & !under[k], AIR)] {
                while row != 0 {
                    let i = row.trailing_zeros() as i32;
                    // (runs stay within a row of cells)
                    let len = (row >> i).trailing_ones().min((BRICK - i % BRICK) as u32);
                    out.push((b * BRICK + IVec3::new(i % BRICK, i / BRICK, k as i32), len, m));
                    row &= !((u64::MAX >> (64 - len)) << i);
                }
            }
        }
    }
}
