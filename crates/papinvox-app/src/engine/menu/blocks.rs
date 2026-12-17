//! Isometric material samples. Sixteen source pixels, both in the belt and
//! in the enlarged preview. Runs on each row share one rectangle.
use super::{ids, mix, rgb, tint, Canvas, Color, MaterialId, INK, PAPER};
use ids::*;
use papinvox_core::material::Finish;

pub(super) fn pigment(id: MaterialId) -> Color {
    match id {
        STONE => rgb(0x96a4b0),
        GRASS => rgb(0x89c745),
        DIRT => rgb(0xb97947),
        PATH => rgb(0xd9a864),
        SAND => rgb(0xffe49b),
        WATER => rgb(0x4abfdc),
        GLOW => rgb(0xffda6b),
        BRICK => rgb(0xe37552),
        PLANKS => rgb(0xeab87a),
        LOG => rgb(0x945332),
        SNOW => rgb(0xd2e9f1),
        CHAR => rgb(0x55464a),
        GRAVEL => rgb(0x8e8994),
        _ => {
            let [r, g, b] = papinvox_core::material::get(id).map_or([0.5; 3], |m| m.color);
            [r.max(0.).sqrt(), g.max(0.).sqrt(), b.max(0.).sqrt(), 1.]
        }
    }
}

fn pixel(id: MaterialId, base: Color, x: i32, y: i32) -> Color {
    let i = x.min(15 - x);
    let d = i / 2;
    let dy = y - 4 - d;
    let top = dy <= 0;
    let edge = y == 3 - d;
    if y < 3 - d || dy > 8 {
        return [0.; 4];
    }
    if dy == 8 || (!top && i == 0) {
        return mix(INK, base, 0.16);
    }
    let left = x < 8;
    let shade = if top {
        1.06
    } else if left {
        0.85
    } else {
        0.62
    };
    let fleck = ((x * 71 + y * 37 + 13 * x * y) ^ ((x + y) * 11)) & 31;
    let mut color = base;
    let mut amount = 1.;
    match id {
        WATER => {
            color = if top {
                rgb(0x66e8e6)
            } else if dy < 4 {
                rgb(0x42bddf)
            } else {
                rgb(0x337dc2)
            };
            if matches!((x, y), (3..=6, 3) | (6..=7, 2) | (11..=12, 4) | (8..=9, 6)) {
                return PAPER;
            }
            if dy == 1 || (x == 1 && dy < 5) {
                color = rgb(0xbcfff7);
            }
        }
        GLOW => {
            if matches!((x, y), (3..=5, 3..=4) | (8..=9, 4..=5) | (9..=12, 2) | (5..=6, 8..=9) | (10..=11, 9..=10)) {
                return rgb(0xfffadb);
            }
            amount = if fleck < 7 { 0.85 } else { 1.21 };
        }
        GRASS | MOSS | PATH | DIRT => {
            if (id == GRASS && dy > 1 + i32::from(matches!(x, 2 | 6 | 7 | 12))) || (id == PATH && dy > 1) {
                color = pigment(DIRT);
            }
            amount = match fleck {
                0..=4 => 0.74,
                6..=10 => 1.12,
                _ => 1.,
            };
            if top && matches!(id, GRASS | MOSS) && (x + y * 3) % 7 == 0 {
                color = mix(color, rgb(0xe7f36a), 0.39);
            }
        }
        LOG | BARK_BIRCH | BARK_PLANE | BARK_PINE | HEARTWOOD | BEAM_X | BEAM_Z | POST => {
            if top {
                let ring = (7 - x).abs().max((8 - x).abs()) + 2 * (y - 4).abs();
                color = match ring {
                    0..=2 | 5 | 6 => rgb(0xd08a49),
                    7.. => base,
                    _ => rgb(0xffd995),
                };
            } else if id == BARK_BIRCH && matches!((x, dy), (1..=3, 2) | (6..=7, 4) | (2..=4, 6) | (10..=13, 2) | (12..=14, 5)) {
                return rgb(0x554442);
            } else if id == BARK_PLANE {
                amount = if (i / 2 + dy / 3) % 2 == 0 { 0.69 } else { 1.12 };
            } else {
                amount = match x {
                    2 | 6 | 9 | 12 => 0.7,
                    3 | 7 | 11 => 1.18,
                    _ => 1.,
                };
            }
        }
        PLANKS | BRICK => {
            let (across, down) = if top { ((x + 2 * y) / 2, (x - 2 * y + 20) / 2) } else { ((x + 1) % 8, dy) };
            if down % 3 == 0 || (id == BRICK && (across + 2 * (down / 3)) % 5 == 0) {
                amount = if id == BRICK { 0.47 } else { 0.65 };
            } else if id == PLANKS && (across == 2 || across == 6) && down % 3 == 1 {
                amount = 0.79;
            } else if down % 3 == 1 {
                amount = 1.14;
            }
        }
        STONE | SANDSTONE | GRAVEL | CHAR => {
            if matches!((x, y), (3..=5, 4) | (5, 3) | (6..=8, 3) | (3..=4, 7..=8) | (5, 8..=9) | (9..=10, 11) | (11, 10) | (12..=14, 9)) {
                amount = 0.71;
            } else if id == GRAVEL || id == CHAR {
                amount = if fleck < 9 {
                    0.68
                } else if fleck > 24 {
                    1.31
                } else {
                    1.
                };
            } else if matches!((x, y), (10..=11, 4) | (2..=3, 6) | (5..=6, 10) | (12, 8)) {
                amount = 1.29;
            }
        }
        SAND | SNOW => {
            if top && id == SNOW {
                color = rgb(0xf9fbff);
            }
            if (i + 3 * dy).rem_euclid(6) == 0 {
                amount = 0.86;
            }
        }
        MUSHROOM_CAP => {
            if matches!((x, y), (4..=5, 3) | (9..=10, 2..=3) | (7..=8, 5) | (3..=4, 7..=8) | (11..=12, 8)) {
                color = PAPER;
            }
        }
        _ if papinvox_core::material::is_foliage(id) => {
            let lobe = ((x + dy / 2) / 2 + 3 * (y / 2)) % 5;
            amount = match lobe {
                0 => 0.6,
                1 => 0.83,
                2 => 1.28,
                _ => 1.,
            };
            if (top || left) && fleck <= 3 {
                color = mix(base, PAPER, 0.28);
            }
        }
        _ => match papinvox_core::material::get(id).map(|m| (m.finish, m.flame)) {
            // see-through: a pale rim and two slanting glints
            Some((Finish::Glass { frost, .. }, _)) => {
                let glint = matches!((x - dy).rem_euclid(8), 0 | 1) && !top;
                color = mix(
                    base,
                    PAPER,
                    if edge || i == 7 || dy == 0 {
                        0.6
                    } else if glint {
                        0.55 - 0.25 * frost
                    } else {
                        0.1 + 0.3 * frost
                    },
                );
                amount = 1.1;
            }
            // one broad shine across the faces
            Some((Finish::Polished { .. }, _)) if (x + 2 * dy) % 16 < 3 => color = mix(base, PAPER, 0.5),
            Some((_, flame)) if flame > 0. => {
                color = if top || fleck < 9 { rgb(0xffb13d) } else { base };
            }
            _ => {}
        },
    }
    let color = tint(color, shade * amount);
    if edge && x < 9 {
        mix(color, PAPER, 0.32)
    } else {
        color
    }
}

impl Canvas<'_> {
    pub fn cube(&mut self, x: i32, y: i32, r: i32, id: MaterialId) {
        let base = pigment(id);
        let scale = |p: i32| (p * r + 4) / 8;
        for j in 0..16 {
            let mut begin = 0;
            let mut col = pixel(id, base, 0, j);
            for i in 1..=16 {
                let next = if i == 16 { [0.; 4] } else { pixel(id, base, i, j) };
                if next != col {
                    if col[3] > 0. {
                        self.rect([x + scale(begin), y + scale(j), scale(i) - scale(begin), scale(j + 1) - scale(j)], col);
                    }
                    begin = i;
                    col = next;
                }
            }
        }
    }
}
