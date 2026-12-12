//! A survey of the river valley. All positions here are metres, north is -Z.
//! Only the procedural land is charted. Player edits remain in the checkpoint.
use super::*;
use glam::{Vec2, Vec3Swizzles};
use papinvox_app::MenuPanel;
use papinvox_core::{far::FarLand, gen::stream_center_z, material::ids, prefab::Prefab};
use std::sync::Arc;

type Color = [f32; 4];
const INK: Color = [0.09, 0.18, 0.17, 1.0];
const GREEN: Color = [0.19, 0.37, 0.30, 1.0];
const PAPER: Color = [1.0, 0.98, 0.88, 1.0];
const GOLD: Color = [1.0, 0.75, 0.27, 1.0];
const MINT: Color = [0.76, 0.92, 0.54, 1.0];
const NAMES: [&str; 4] = ["Footbridge", "Ridge", "River bend", "Camp"];
const PLANS: [&str; 3] = ["Lantern", "Stairs", "Shelter"];
const SIDE: i32 = 92;
const CAMP: usize = 3;

pub(super) struct Atlas {
    draft: Option<Draft>,
    pub(super) pending: Option<GenParams>,
    land: FarLand,
    sites: [Vec3; 3],
    names: [&'static str; 4],
    camp: Option<Vec2>,
    selected: usize,
    visited: u8,
    wide: bool,
    // One row run per colour change. Rebuild only on a new centre or zoom.
    chart: Option<Chart>,
}

struct Chart {
    center: Vec2,
    scale: f32,
    runs: Vec<([i32; 4], Color)>,
}

fn location(e: &Engine) -> Vec2 {
    e.camera.pos.xz() / Engine::cells_per_metre()
}

impl Atlas {
    pub(super) fn new(p: &GenParams) -> Option<Self> {
        if !p.bridge && p.scene != Scene::Wildwood {
            return None;
        }
        let land = FarLand::new(p)?;
        let cpm = 10.0 * p.res as f32;
        let mid = p.size().x as f32 * 0.5 / cpm;
        let river = |x: f32| stream_center_z(p, x * cpm) / cpm;
        let mut names = NAMES;
        let bridge = if p.scene == Scene::Wildwood {
            names[0] = "Narrows";
            let z = river(mid) + 2.4;
            Vec3::new(mid, land.ground_y(mid * cpm, z * cpm) / cpm, z)
        } else {
            Vec3::new(mid, p.water_level as f32 * 0.1 + 1.5, river(mid))
        };
        // Pick the highest reasonably level patch on the northern bank.
        let mut ridge = bridge;
        let mut best = f32::NEG_INFINITY;
        let height = |x: f32, z: f32| land.ground_y(x * cpm, z * cpm) / cpm;
        for x in 5..=21 {
            let x = mid + x as f32;
            let bank = river(x);
            for d in 13..=25 {
                let z = bank - d as f32;
                let y = height(x, z);
                let grade =
                    [height(x + 1.0, z), height(x - 1.0, z), height(x, z + 1.0), height(x, z - 1.0)].into_iter().map(|h| (h - y).abs()).fold(0.0, f32::max);
                let score = y - grade * 2.0;
                if score > best {
                    best = score;
                    ridge = Vec3::new(x, y, z);
                }
            }
        }
        // Follow the river past the initial box to its first dry shore.
        let x = mid + 42.0;
        let mut z = river(x);
        for _ in 0..60 {
            if height(x, z) > p.water_level as f32 * 0.1 + 0.2 {
                break;
            }
            z += 0.5;
        }
        Some(Self {
            draft: None,
            pending: None,
            names,
            sites: [bridge, ridge, Vec3::new(x, height(x, z), z)],
            land,
            camp: None,
            selected: 0,
            visited: 0,
            wide: true,
            chart: None,
        })
    }

    fn target(&self) -> Vec2 {
        self.sites.get(self.selected).map_or_else(|| self.camp.unwrap_or(self.sites[0].xz()), |s| s.xz())
    }

    pub(super) fn visit(&mut self, e: &mut Engine) {
        let Some(player) = e.player.as_ref().filter(|p| p.on_ground) else { return };
        let feet = player.pos / Engine::cells_per_metre();
        for (i, site) in self.sites.iter().enumerate() {
            if self.visited & (1 << i) != 0 || feet.xz().distance_squared(site.xz()) > 9.0 || (feet.y - site.y).abs() > 2.5 {
                continue;
            }
            self.visited |= 1 << i;
            e.status = format!("{} reached!  F7 to build: {}", self.names[i], PLANS[i]);
            if i == self.selected {
                if let Some(next) = (0..3).find(|j| self.visited & (1 << j) == 0) {
                    self.selected = next;
                }
            }
        }
    }

    pub(super) fn save(&self) -> Vec<u8> {
        let mut data = b"TR01".to_vec();
        data.extend([self.visited, self.selected as u8, self.wide as u8]);
        if let Some(c) = self.camp {
            data.extend(c.x.to_le_bytes());
            data.extend(c.y.to_le_bytes());
        }
        data
    }

    pub(super) fn restore(&mut self, data: &[u8]) {
        self.draft = None;
        self.visited = 0;
        self.selected = 0;
        self.wide = true;
        self.camp = None;
        self.chart = None;
        if !data.starts_with(b"TR01") || !matches!(data.len(), 7 | 15) {
            return;
        }
        if data.len() == 15 {
            let c = Vec2::new(f32::from_le_bytes(data[7..11].try_into().unwrap()), f32::from_le_bytes(data[11..15].try_into().unwrap()));
            if c.is_finite() {
                self.camp = Some(c);
            }
        }
        self.visited = data[4] & 7;
        if data[5] < 3 || (data[5] == 3 && self.camp.is_some()) {
            self.selected = data[5] as usize;
        }
        self.wide = data[6] != 0;
    }

    pub(super) fn input(&mut self, key: KeyCode) -> bool {
        if key == KeyCode::Escape && self.draft.is_some() {
            self.draft = None;
            return true;
        }
        self.draft.as_mut().is_some_and(|d| d.input(key))
    }

    pub(super) fn button(&mut self, e: &mut Engine, id: u32) {
        if let Some(draft) = &mut self.draft {
            match id {
                21 => draft.scene = Scene::Wildwood,
                18 => draft.scene = Scene::Gorge,
                11 | 12 => draft.scene = if id == 11 { Scene::Landscape } else { Scene::Highlands },
                13 => draft.roll(),
                14 => {
                    self.draft = None;
                    return;
                }
                15 if draft.seed.parse::<u32>().is_ok() => {
                    draft.confirm = true;
                    return;
                }
                16 if draft.confirm => {
                    self.pending = draft.params();
                    return;
                }
                17 => draft.confirm = false,
                _ => return,
            }
            draft.refresh();
            return;
        }
        match id {
            20 => e.equip_water(),
            19 => {
                e.equip_stamp(Arc::new(plan(4, e.origin.res)));
                e.status = "Sluice  |  Left to build, Water jet to fill, dig the wooden gate".into();
            }
            9 => {
                e.equip_stamp(Arc::new(plan(3, e.origin.res)));
                e.status = "Skiff equipped  |  Right click over water to launch".into();
            }
            10 => self.draft = Some(Draft::new(&e.origin)),
            0..=2 => self.selected = id as usize,
            3 if self.camp.is_some() => self.selected = CAMP,
            4 => {
                self.camp = Some(location(e));
                self.selected = CAMP;
            }
            5 => self.wide = !self.wide,
            6..=8 if self.visited & (1 << (id - 6)) != 0 => {
                e.equip_stamp(Arc::new(plan((id - 6) as usize, e.origin.res)));
                e.status = format!("{}  |  Click to build, Ctrl+R to turn", PLANS[(id - 6) as usize]);
            }
            _ => {}
        }
    }

    pub(super) fn frame(&mut self, e: &mut Engine) {
        let pos = location(e);
        if !e.game_page_open() {
            self.draft = None;
        }
        if e.game_page_open() {
            let scale = if self.wide { 1.5 } else { 0.5 };
            let center = (pos / scale).round() * scale;
            if self.chart.as_ref().is_none_or(|m| m.center != center || m.scale != scale) {
                self.chart = Some(Chart::new(&self.land, center, scale, e.origin.wl() as f32));
            }
        } else if !e.paused() && !e.diagnostics && e.hud_keys {
            let unit = (e.ui.size.0 as f32 / 385.0).min(e.ui.size.1 as f32 / 315.0).floor().clamp(1.0, 4.0);
            let delta = self.target() - pos;
            let bearing = delta.x.atan2(-delta.y).to_degrees().rem_euclid(360.0);
            let dir = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][((bearing + 22.5) / 45.0) as usize % 8];
            let label = if self.visited == 7 && self.selected != CAMP && delta.length() < 3.0 {
                "Trail complete".to_owned()
            } else {
                format!("{}  {:.0}m {dir}", self.names[self.selected], delta.length())
            };
            let w = (label.len().max(15) * 8 + 14) as f32;
            e.ui.rect(6.0 * unit, 41.0 * unit, w * unit, 30.0 * unit, [0.07, 0.14, 0.13, 0.87]);
            e.ui.glyphs(12.0 * unit, 45.0 * unit, unit as u32, GOLD, &format!("F7 Atlas   {}/3", self.visited.count_ones()));
            e.ui.glyphs(12.0 * unit, 58.0 * unit, unit as u32, PAPER, &label);
        }
    }

    pub(super) fn draw(&self, e: &Engine, c: &mut MenuPanel<'_, '_>) {
        if let Some(draft) = &self.draft {
            return draft.draw(c);
        }
        let Some(chart) = &self.chart else { return };
        let name = if e.origin.scene == Scene::Wildwood {
            "Wildwood"
        } else if e.origin.scene == Scene::Gorge {
            "Gorge"
        } else if e.origin.scene == Scene::Highlands {
            "Highlands"
        } else {
            "Valley"
        };
        c.text(0, 1, 2, name, INK);
        c.text(169, 5, 1, &format!("#{}", e.origin.seed), GREEN);
        c.button([260, 0, 90, 18], 10, "New world", false);
        c.rect([0, 23, 188, 188], INK);
        for &(b, color) in &chart.runs {
            c.rect(b, color);
        }
        let pos = location(e);
        for i in 0..4 {
            let Some(q) = self.sites.get(i).map(|s| s.xz()).or(self.camp) else { continue };
            let label = if i == CAMP { "C".into() } else { (i + 1).to_string() };
            let v = ((q - chart.center) * 2.0 / chart.scale).round().clamp(Vec2::splat(-84.0), Vec2::splat(84.0)).as_ivec2();
            let (x, y) = (94 + v.x, 117 + v.y);
            c.rect([x - 7, y - 7, 14, 14], INK);
            c.rect(
                [x - 6, y - 6, 12, 12],
                if self.selected == i {
                    GOLD
                } else if self.visited & (1 << i) != 0 {
                    MINT
                } else {
                    PAPER
                },
            );
            c.text(x - 4, y - 4, 1, &label, INK);
        }
        // Compass needle at the player, a north tick and a ten metre scale.
        let f = e.camera.forward().xz().normalize_or_zero();
        c.rect([90, 113, 9, 9], INK);
        c.rect([92, 115, 5, 5], PAPER);
        for t in 4..10 {
            let v = (f * t as f32).round().as_ivec2();
            c.rect([93 + v.x, 116 + v.y, 3, 3], GOLD);
        }
        c.rect([7, 29, 16, 15], INK);
        c.text(11, 33, 1, "N", PAPER);
        c.rect([7, 190, 79, 14], INK);
        c.rect([11, 196, (20.0 / chart.scale).round() as i32, 2], PAPER);
        c.text(55, 193, 1, "10m", PAPER);
        c.button([117, 187, 65, 18], 5, if self.wide { "Zoom +" } else { "Zoom -" }, false);
        c.text(196, 25, 1, &format!("SURVEY  {}/3", self.visited.count_ones()), INK);
        c.text(196, 38, 1, "Walk within 3m", GREEN);
        for (i, site) in self.sites.iter().enumerate() {
            let done = self.visited & (1 << i) != 0;
            let y = 51 + 23 * i as i32;
            let d = site.xz().distance(pos);
            let tag = if done {
                "OK".to_owned()
            } else if d > 999.0 {
                ">1k".to_owned()
            } else {
                format!("{d:.0}m")
            };
            c.button([196, y, 154, 20], i as u32, &format!("{} {:10} {tag}", i + 1, self.names[i]), self.selected == i);
        }
        c.button([196, 121, 74, 18], 4, "Set camp", false);
        if self.camp.is_some() {
            c.button([275, 121, 75, 18], 3, "Track C", self.selected == CAMP);
        }
        c.button([196, 141, 48, 16], 9, "Skiff", false);
        c.button([246, 141, 54, 16], 19, "Sluice", false);
        c.button([302, 141, 48, 16], 20, "Water", false);
        for (i, name) in PLANS.iter().enumerate() {
            let y = 159 + 19 * i as i32;
            if self.visited & (1 << i) != 0 {
                c.button([196, y, 154, 17], 6 + i as u32, &format!("Build {name}"), false);
            } else {
                c.text(201, y + 4, 1, &format!("{}  {name}  -", i + 1), GREEN);
            }
        }
    }
}

impl Chart {
    fn new(land: &FarLand, center: Vec2, scale: f32, wl: f32) -> Self {
        let mut runs = Vec::new();
        let cpm = Engine::cells_per_metre();
        let palette = [
            [0.14, 0.39, 0.48, 1.0],
            [0.26, 0.57, 0.63, 1.0],
            [0.85, 0.77, 0.54, 1.0],
            [0.59, 0.73, 0.44, 1.0],
            [0.40, 0.62, 0.37, 1.0],
            [0.25, 0.47, 0.31, 1.0],
            [0.18, 0.35, 0.28, 1.0],
            [0.51, 0.51, 0.40, 1.0],
            [0.68, 0.65, 0.52, 1.0],
            [0.85, 0.82, 0.70, 1.0],
        ];
        for z in 0..SIDE {
            let mut last = None;
            let mut start = 0;
            for x in 0..=SIDE {
                let color = if x == SIDE {
                    None
                } else {
                    let q = (center + (Vec2::new(x as f32, z as f32) - Vec2::splat(45.5)) * scale) * cpm;
                    let h = (land.ground_y(q.x, q.y) - wl) / cpm;
                    Some([-0.8, 0.0, 0.45, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0].partition_point(|v| *v <= h))
                };
                if color != last {
                    if let Some(index) = last {
                        runs.push(([2 + start * 2, 25 + z * 2, (x - start) * 2, 2], palette[index]));
                    }
                    last = color;
                    start = x;
                }
            }
        }
        Self { center, scale, runs }
    }
}

/// Dimensions in decimetres. At 1.25 cm the largest plan still fits MAX_CELLS.
fn plan(index: usize, r: i32) -> Prefab {
    let size = [IVec3::new(6, 19, 6), IVec3::new(12, 10, 15), IVec3::new(18, 22, 12), IVec3::new(26, 6, 14), IVec3::new(24, 14, 22)][index];
    let mut p = Prefab::new(size * r);
    let mut fill = |a: [i32; 3], b: [i32; 3], m| {
        let (lo, hi) = (IVec3::from(a) * r, IVec3::from(b) * r);
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    p.set(IVec3::new(x, y, z), m);
                }
            }
        }
    };
    match index {
        0 => {
            fill([1, 0, 1], [5, 2, 5], ids::STONE);
            fill([2, 2, 2], [4, 13, 4], ids::LOG);
            fill([0, 13, 0], [6, 14, 6], ids::PLANKS);
            fill([1, 14, 1], [5, 18, 5], ids::GLOW);
            fill([0, 18, 0], [6, 19, 6], ids::PLANKS);
        }
        1 => {
            for i in 0..5 {
                fill([0, 0, i * 3], [12, 2 * i + 1, i * 3 + 3], ids::STONE);
                fill([0, 2 * i + 1, i * 3], [12, 2 * i + 2, i * 3 + 3], ids::PLANKS);
            }
        }
        4 => {
            // A stone cistern with a cuttable timber gate and a raised
            // coping. Two decimetres of masonry seal each water face.
            fill([0, 0, 0], [24, 2, 22], ids::STONE);
            for x in [0, 22] {
                fill([x, 2, 0], [x + 2, 12, 22], ids::STONE);
                fill([x, 12, 0], [x + 2, 13, 22], ids::SANDSTONE);
            }
            for z in [0, 20] {
                fill([2, 2, z], [22, 12, z + 2], ids::STONE);
                fill([2, 12, z], [22, 13, z + 2], ids::SANDSTONE);
            }
            fill([8, 2, 20], [16, 13, 22], ids::PLANKS);
            for x in [6, 16] {
                fill([x, 2, 20], [x + 2, 14, 22], ids::LOG);
            }
            for y in [3, 10] {
                fill([8, y, 21], [16, y + 1, 22], ids::LOG);
            }
        }
        3 => {
            // Shallow punt with a tapered bow, two thwarts and a thick keel.
            for x in 0..26 {
                let inset = ((x - 18) / 2).max(0);
                fill([x, 0, inset], [x + 1, 2, 14 - inset], ids::PLANKS);
                for z in [inset, 13 - inset] {
                    fill([x, 2, z], [x + 1, 6, z + 1], ids::LOG);
                }
            }
            fill([0, 2, 1], [1, 6, 13], ids::PLANKS);
            fill([25, 2, 4], [26, 6, 10], ids::PLANKS);
            for x in [5, 15] {
                fill([x, 4, 1], [x + 3, 5, 13], ids::PLANKS);
            }
        }
        _ => {
            fill([0, 0, 0], [18, 1, 12], ids::PLANKS);
            for x in [1, 15] {
                for z in [1, 9] {
                    fill([x, 1, z], [x + 2, 20, z + 2], ids::LOG);
                }
            }
            fill([0, 20, 0], [18, 21, 12], ids::PLANKS);
            fill([1, 21, 1], [17, 22, 11], ids::PLANKS);
            fill([8, 19, 5], [10, 20, 7], ids::GLOW);
        }
    }
    p
}

pub(super) fn shots(p: GenParams, dir: &str) {
    std::fs::create_dir_all(dir).expect("atlas shot directory");
    let mut app = App::with_params(p);
    let (e, d) = (&mut app.e, &mut app.demo);
    let size = (1280, 720);
    e.gpu_info.output_size = size;
    e.input.captured = true;
    // Upload the complete initial landscape before the first capture.
    e.wait_lod();
    let mut gpu = papinvox_app::Offscreen::new(e, size, &Config::default()).expect("graphics");
    if e.origin.scene == Scene::Wildwood {
        e.walk_from_camera();
    }
    let trail = e.camera.clone();
    for name in ["trail", "edge", "atlas", "create", "plan", "skiff", "split", "drift", "sluice", "breach", "outflow"] {
        if name == "edge" {
            if e.origin.scene != Scene::Wildwood {
                continue;
            }
            e.player = None;
            let m = Engine::cells_per_metre();
            e.camera = Camera::look_at(Vec3::new(22.0, 30.0, 14.0) * m, Vec3::new(38.0, 13.0, -15.0) * m, 70.0);
        }
        if name == "atlas" {
            if e.origin.scene == Scene::Wildwood {
                e.camera = trail.clone();
            }
            e.player = None;
            e.open_game_page();
        }
        if name == "create" {
            d.menu_button(e, 10);
        }
        if name == "plan" {
            d.menu_button(e, 14);
            e.equip_stamp(Arc::new(plan(2, e.origin.res)));
            let bridge = d.atlas.as_ref().unwrap().sites[0] * Engine::cells_per_metre();
            e.camera = Camera::look_at(bridge + Vec3::new(3.0, 3.5, 4.0) * Engine::cells_per_metre(), bridge, 70.0);
        }
        if name == "skiff" {
            e.key(d, KeyCode::Digit1, true);
            e.key(d, KeyCode::Digit1, false);
            let m = Engine::cells_per_metre();
            let x = e.origin.size().x as f32 * 0.5 - 8.0 * m;
            let centre = Vec3::new(x, e.origin.wl() as f32, stream_center_z(&e.origin, x));
            let prefab = Arc::new(plan(3, e.origin.res));
            let at = centre.floor().as_ivec3() - IVec3::new(prefab.size.x / 2, -e.origin.res, prefab.size.z / 2);
            let op_id = e.next_op();
            e.sim.submit(papinvox_core::sim::Command::Launch { op_id, at, prefab });
            for _ in 0..120 {
                e.step(d);
            }
            e.camera = Camera::look_at(centre + Vec3::new(-2.4, 1.6, 2.2) * m, centre, 58.0);
            println!("skiff: {} bodies, immersion {:?}", e.sim.bodies.len(), e.sim.water_forces.first().map(|f| f.fraction));
        }
        let r = e.origin.res;
        if name == "split" {
            if let Some(b) = e.sim.bodies.first() {
                e.sim.submit(papinvox_core::sim::Command::Crosscut { body: b.id, local: IVec3::new(13 * r, 0, 7 * r) });
            }
        }
        let x = e.origin.size().x / 2 + 51 * r;
        let at = IVec3::new(x, e.origin.wl() + 4 * r, stream_center_z(&e.origin, x as f32) as i32 - 10 * r).div_euclid(IVec3::splat(2 * r)) * (2 * r);
        let point = |v: IVec3| at + v * r;
        if name == "sluice" {
            use papinvox_core::world::EditShape;
            // Anchor the test rig to the riverbed.
            for x in [0, 20] {
                e.edit(EditShape::Box { min: point(IVec3::new(x, -40, 0)), max: point(IVec3::new(x + 4, 0, 22)) }, ids::STONE);
            }
            e.step(d);
            e.stamp(Arc::new(plan(4, r)), at);
            e.step(d);
            e.equip_water();
            e.camera = Camera::look_at(point(IVec3::new(-8, 30, 44)).as_vec3(), point(IVec3::new(12, 6, 12)).as_vec3(), 55.0);
        }
        if name == "breach" {
            e.key(d, KeyCode::Digit1, true);
            e.key(d, KeyCode::Digit1, false);
            e.status.clear();
            e.edit(papinvox_core::world::EditShape::Box { min: point(IVec3::new(8, 2, 20)), max: point(IVec3::new(16, 11, 22)) }, papinvox_core::world::AIR);
        }
        let frames = match name {
            "breach" | "split" => 10,
            "drift" => 56,
            "sluice" => 78,
            "outflow" => 55,
            _ => 8,
        };
        let sequence = std::path::Path::new(dir).join("frames");
        let capture = sequence.is_dir();
        for frame in 0..frames {
            let moving = matches!(name, "split" | "drift" | "breach" | "outflow" | "sluice");
            if name == "sluice" && matches!(frame, 9 | 24 | 39) {
                let y = 2 + (frame - 9) / 15 * 2;
                e.sim.submit(papinvox_core::sim::Command::Pump { at: point(IVec3::new(12, y, 10)), drain: false });
            }
            if moving {
                e.step(d);
            }
            gpu.draw_frame(e, d, 0.0, if moving { 1.0 / 60.0 } else { 0.0 });
            if moving && capture && frame % 3 == 0 {
                write_bmp(&format!("{dir}/frames/{name}-{frame:02}.bmp"), size.0, size.1, &gpu.read_rgba()).expect("write sequence");
            }
        }
        write_bmp(&format!("{dir}/{name}.bmp"), size.0, size.1, &gpu.read_rgba()).expect("write atlas shot");
    }
}

/// A lightweight preview uses the same height function as streaming.
/// No chunks, plants or GPU grids are built until confirmation.
struct Draft {
    scene: Scene,
    res: i32,
    seed: String,
    replace: bool,
    confirm: bool,
    preview: Option<Chart>,
}

impl Draft {
    fn new(p: &GenParams) -> Self {
        let mut draft = Self { scene: p.scene, res: p.res, seed: p.seed.to_string(), replace: true, confirm: false, preview: None };
        draft.roll();
        draft.refresh();
        draft
    }
    fn roll(&mut self) {
        let seed = self.seed.parse::<u32>().unwrap_or(0);
        self.seed = seed.wrapping_mul(1664525).wrapping_add(1013904223).to_string();
        self.replace = true;
    }
    fn params(&self) -> Option<GenParams> {
        Some(GenParams { seed: self.seed.parse().ok()?, scene: self.scene, bridge: self.scene != Scene::Wildwood, ..GenParams::at_res(self.res) })
    }
    fn refresh(&mut self) {
        self.confirm = false;
        self.preview = self.params().and_then(|p| {
            let center = p.size().as_vec3().xz() / (20.0 * self.res as f32);
            Some(Chart::new(&FarLand::new(&p)?, center, 1.0, p.wl() as f32))
        });
    }
    fn input(&mut self, key: KeyCode) -> bool {
        if self.confirm {
            return false;
        }
        let digit = papinvox_app::bindings::key_label(key).parse::<u8>().ok().filter(|d| *d < 10);
        if key == KeyCode::Backspace {
            self.seed.pop();
        } else if let Some(d) = digit {
            if self.replace {
                self.seed.clear();
            }
            if self.seed.len() < 10 {
                self.seed.push(char::from(b'0' + d));
            }
        } else {
            return false;
        }
        self.replace = false;
        self.refresh();
        true
    }
    fn draw(&self, c: &mut MenuPanel<'_, '_>) {
        c.text(0, 1, 2, "New world", INK);
        c.rect([0, 23, 188, 188], INK);
        if let Some(chart) = &self.preview {
            for &(b, color) in &chart.runs {
                c.rect(b, color);
            }
            c.rect([6, 190, 128, 16], INK);
            c.text(10, 194, 1, "92m  /  Terrain", PAPER);
        } else {
            c.text(12, 110, 1, "Seed 0 to 4294967295", GOLD);
        }
        if self.confirm {
            c.text(196, 29, 1, "LEAVE THIS WORLD?", INK);
            c.text(196, 52, 1, "Unsaved progress", GREEN);
            c.text(196, 65, 1, "will be lost.", GREEN);
            c.text(196, 98, 1, &format!("Seed {}", self.seed), INK);
            c.button([196, 144, 154, 26], 16, "Leave and start", true);
            c.button([196, 180, 154, 26], 17, "Cancel", false);
            return;
        }
        c.text(196, 5, 1, "LANDSCAPE", GREEN);
        c.button([196, 18, 154, 18], 11, "River valley", self.scene == Scene::Landscape);
        c.button([196, 38, 154, 18], 12, "Highlands", self.scene == Scene::Highlands);
        c.button([196, 58, 74, 18], 18, "Gorge", self.scene == Scene::Gorge);
        c.button([272, 58, 78, 18], 21, "Wildwood", self.scene == Scene::Wildwood);
        c.text(196, 81, 1, "TYPE A SEED", GREEN);
        c.rect([196, 95, 154, 22], INK);
        c.text(202, 102, 1, &format!("{}_", self.seed), if self.replace { GOLD } else { PAPER });
        c.button([196, 123, 154, 20], 13, "Shuffle seed", false);
        if self.preview.is_some() {
            c.button([196, 158, 154, 24], 15, "Create world  >", true);
        }
        c.button([196, 189, 154, 21], 14, "Back to atlas", false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_preview_requires_confirmation_and_isolates_saves() {
        let mut app = App::with_params(GenParams { trees: false, ..Default::default() });
        let (e, g) = (&mut app.e, &mut app.demo);
        g.menu_button(e, 10);
        g.menu_button(e, 12);
        for key in [KeyCode::Digit4, KeyCode::Digit2] {
            assert!(g.menu_input(key));
        }
        g.menu_button(e, 16);
        assert!(g.take_world().is_none());
        g.menu_button(e, 15);
        g.menu_button(e, 17);
        assert!(g.take_world().is_none());
        g.menu_button(e, 15);
        g.menu_button(e, 16);
        let make = g.take_world().unwrap();
        assert!(g.take_world().is_none());
        let (next, game) = make();
        assert_eq!(next.origin.scene, Scene::Highlands);
        assert_eq!(next.controls.edit_repeat_ticks, 6);
        assert_eq!(next.origin.seed, 42);
        assert_ne!(next.controls.quick_save, e.controls.quick_save);
        assert_ne!(next.saves.dir, e.saves.dir);
        assert!(next.player.is_some());
        assert_eq!(game.atlas.unwrap().visited, 0);
    }

    #[test]
    fn survey_requires_ground_and_persists_in_world_saves() {
        let mut app = App::with_params(GenParams { scene: Scene::Highlands, trees: false, ..GenParams::default() });
        let (e, d) = (&mut app.e, &mut app.demo);
        let sites = d.atlas.as_ref().unwrap().sites;
        d.menu_button(e, 6);
        assert!(e.clipboard.is_none());
        let deck = sites[0] * Engine::cells_per_metre();
        assert_eq!(e.sim.world.material(deck.round().as_ivec3() - IVec3::Y), ids::PLANKS);
        e.camera.pos = deck;
        d.menu_button(e, 4);
        d.tick(e);
        e.player = Some(Player::new(deck));
        d.tick(e);
        assert_eq!(d.atlas.as_ref().unwrap().visited, 0);
        for (i, site) in sites.iter().enumerate() {
            let p = e.player.as_mut().unwrap();
            p.pos = *site * Engine::cells_per_metre();
            p.on_ground = true;
            d.tick(e);
            assert_eq!(d.atlas.as_ref().unwrap().visited, (1 << (i + 1)) - 1);
        }
        let saved = e.save(d);
        d.load_data(e, &[]);
        assert_eq!(d.atlas.as_ref().unwrap().visited, 0);
        e.load(d, &saved).unwrap();
        let atlas = d.atlas.as_ref().unwrap();
        assert_eq!(atlas.selected, CAMP);
        assert_eq!(atlas.visited, 7);
        assert_eq!(atlas.camp, Some(sites[0].xz()));
        d.menu_button(e, 6);
        let lamp = e.clipboard.clone().unwrap();
        let at = IVec3::new(50, 240, 50);
        let op = e.stamp(lamp, at);
        e.sim.step();
        assert_eq!(e.sim.world.material(at + IVec3::new(2, 15, 2)), ids::GLOW);
        e.undo(op);
        e.sim.step();
        assert_eq!(e.sim.world.material(at + IVec3::new(2, 15, 2)), AIR);
    }

    #[test]
    fn a_breached_gate_releases_water_and_preserves_the_volume() {
        use papinvox_core::{
            sim::{Command, Sim},
            water::wcell,
            world::{EditShape, World, AIR},
        };
        let mut world = World::with_chunks(IVec3::new(2, 1, 2));
        world.fill_box(IVec3::ZERO, IVec3::new(64, 2, 64), ids::STONE);
        let mut sim = Sim::new(world);
        let at = IVec3::new(20, 2, 20);
        sim.submit(Command::Stamp { op_id: 1, at, prefab: Arc::new(plan(4, 1)) });
        sim.step();
        sim.submit(Command::Pump { at: at + IVec3::new(10, 2, 10), drain: false });
        for _ in 0..30 {
            sim.step();
        }
        let outside = wcell(at + IVec3::new(12, 0, 22));
        assert_eq!(sim.water.vol(outside), 0);
        let total = sim.water.total;
        assert!(total > 0);
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: at + IVec3::new(8, 2, 20), max: at + IVec3::new(16, 12, 22) }, material: AIR });
        let mut flowed = false;
        for _ in 0..60 {
            sim.step();
            flowed |= sim.water.vol(outside) > 0;
        }
        assert!(flowed);
        assert_eq!(sim.water.total, total);
        assert!(sim.water.balanced());
    }

    #[test]
    fn plans_scale_with_resolution_and_fit_the_clipboard() {
        for i in 0..5 {
            let base = plan(i, 1);
            for r in [2, 4, 8] {
                let p = plan(i, r);
                assert!(p.cells.len() <= papinvox_core::prefab::MAX_CELLS);
                assert_eq!(p.size, base.size * r);
                assert_eq!(p.solid(), base.solid() * r.pow(3) as usize);
            }
        }
    }
}
