//! A survey of the river valley. All positions here are metres, north is -Z.
//! Only the procedural land is charted. Player edits remain in the checkpoint.
use super::*;
use glam::{Vec2, Vec3Swizzles};
mod river;
use papinvox_app::MenuPanel;
use papinvox_core::{far::FarLand, gen::stream_center_z, material::ids, prefab::Prefab};
use std::sync::Arc;

type Color = [f32; 4];
const INK: Color = [0.09, 0.18, 0.17, 1.0];
const GREEN: Color = [0.63, 0.77, 0.72, 1.0];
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
    plans: bool,
    race: river::Races,
    tracking: bool,
    // One row run per colour change. Rebuild only on a new centre or zoom.
    chart: Option<Chart>,
}

struct Chart {
    center: Vec2,
    scale: f32,
    runs: Vec<([i32; 4], Color)>,
    snow: bool,
}

fn location(e: &Engine) -> Vec2 {
    e.camera.pos.xz() / Engine::cells_per_metre()
}

impl Atlas {
    pub(super) fn new(p: &GenParams) -> Option<Self> {
        if !p.bridge && !p.scene.woodland() {
            return None;
        }
        let land = FarLand::new(p)?;
        let cpm = 10.0 * p.res as f32;
        let mid = p.size().x as f32 * 0.5 / cpm;
        let river = |x: f32| stream_center_z(p, x * cpm) / cpm;
        let mut names = NAMES;
        let bridge = if p.scene.woodland() {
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
            plans: false,
            race: Default::default(),
            tracking: false,
            chart: None,
        })
    }

    fn target(&self) -> Vec2 {
        self.sites.get(self.selected).map_or_else(|| self.camp.unwrap_or(self.sites[0].xz()), |s| s.xz())
    }

    pub(super) fn race(&mut self, e: &mut Engine) {
        self.race.toggle(e);
    }

    pub(super) fn visit(&mut self, e: &mut Engine) {
        self.race.tick(e);
        let Some(player) = e.player.as_ref().filter(|p| p.on_ground) else { return };
        let feet = player.pos / Engine::cells_per_metre();
        for (i, site) in self.sites.iter().enumerate() {
            if self.visited & (1 << i) != 0 || feet.xz().distance_squared(site.xz()) > 9.0 || (feet.y - site.y).abs() > 2.5 {
                continue;
            }
            self.visited |= 1 << i;
            e.status = format!("{}    {}    {}   F7", e.ui_text(self.names[i]), e.ui_text("Plan unlocked"), e.ui_text(PLANS[i]));
            if i == self.selected {
                if let Some(next) = (0..3).find(|j| self.visited & (1 << j) == 0) {
                    self.selected = next;
                }
            }
        }
    }

    pub(super) fn save(&self) -> Vec<u8> {
        let mut data = b"TR01".to_vec();
        data.extend([self.visited | (u8::from(self.tracking) << 3), self.selected as u8, self.wide as u8]);
        if let Some(c) = self.camp {
            data.extend(c.x.to_le_bytes());
            data.extend(c.y.to_le_bytes());
        }
        data
    }

    pub(super) fn restore(&mut self, data: &[u8]) {
        self.draft = None;
        self.race = Default::default();
        self.visited = 0;
        self.selected = 0;
        self.wide = true;
        self.plans = false;
        self.tracking = false;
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
        self.tracking = data[4] & 8 != 0;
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
        if (26..=28).contains(&id) && self.race.page {
            self.race.button(e, id);
            return;
        }
        if id == 10 {
            self.race.page = false;
        }
        if matches!(id, 22 | 23 | 25) {
            self.race.page = id == 25;
            if self.race.page {
                self.race.prepare(e);
            }
            self.draft = None;
            self.plans = id == 23;
            return;
        }
        if let Some(draft) = &mut self.draft {
            match id {
                26 => draft.scene = Scene::Vale,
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
            24 => self.tracking = false,
            20 => e.equip_water(),
            19 => {
                e.equip_stamp(Arc::new(plan(4, e.origin.res)));
                e.status = "Sluice  |  Left to build, Water jet to fill, dig the wooden gate".into();
            }
            9 => {
                e.equip_tool(papinvox_app::Tool::Skiff);
                e.resume_menu();
            }
            10 => self.draft = Some(Draft::new(&e.origin)),
            0..=2 => {
                self.selected = id as usize;
                self.tracking = true;
            }
            3 if self.camp.is_some() => {
                self.selected = CAMP;
                self.tracking = true;
            }
            4 => {
                self.camp = Some(location(e));
                self.selected = CAMP;
                self.tracking = true;
            }
            5 => self.wide = !self.wide,
            6..=8 if self.visited & (1 << (id - 6)) != 0 => {
                e.equip_stamp(Arc::new(plan((id - 6) as usize, e.origin.res)));
                e.status = format!("{}    {}", e.ui_text(PLANS[(id - 6) as usize]), e.ui_text("Click to build, Ctrl+R to turn"));
            }
            _ => {}
        }
    }

    pub(super) fn frame(&mut self, e: &mut Engine) {
        let pos = location(e);
        if !e.game_page_open() {
            self.draft = None;
            self.plans = false;
            self.race.page = false;
        }
        let racing = self.race.frame(e);
        if e.game_page_open() {
            let scale = if self.wide { 1.5 } else { 0.5 };
            let center = (pos / scale).round() * scale;
            if self.chart.as_ref().is_none_or(|m| m.center != center || m.scale != scale) {
                self.chart = Some(Chart::new(&self.land, center, scale, &e.origin));
            }
        } else if !racing && !e.paused() && !e.diagnostics && (e.hud_keys || self.tracking) {
            let unit = (e.ui.size.0 as f32 / 385.0).min(e.ui.size.1 as f32 / 315.0).floor().clamp(1.0, 4.0);
            let delta = self.target() - pos;
            let bearing = delta.x.atan2(-delta.y).to_degrees().rem_euclid(360.0);
            let dir = e.compass(bearing);
            let label = if self.visited == 7 && self.selected != CAMP && delta.length() < 3.0 {
                e.ui_text("Trail complete").to_owned()
            } else {
                format!("{}  {:.0}m {dir}", e.ui_text(self.names[self.selected]), delta.length())
            };
            let width = papinvox_render::ui::Ui::label_width(&label, false) as f32;
            let x = (e.ui.size.0 as f32 - width * unit) * 0.5;
            e.ui.rect(x - 8. * unit, 7. * unit, (width + 16.) * unit, 21. * unit, [0.035, 0.10, 0.12, 0.87]);
            e.ui.label(x, 13. * unit, unit, PAPER, &label, false);
            let forward = e.camera.forward().xz().normalize_or_zero();
            let turn = forward.perp_dot(delta.normalize_or_zero());
            let offset = turn * (width + 8.) * 0.5;
            let marker = x + (width * 0.5 + offset) * unit;
            e.ui.rect(marker - 2. * unit, 26. * unit, 4. * unit, 3. * unit, GOLD);
        }
    }

    pub(super) fn draw(&self, e: &Engine, c: &mut MenuPanel<'_, '_>) {
        let creating = self.draft.is_some();
        c.tab(131, 81, 22, "Map", !creating && !self.plans && !self.race.page);
        c.tab(212, 83, 23, "Plans", !creating && self.plans);
        c.tab(295, 102, 25, "River cup", self.race.page);
        c.tab(397, 104, 10, "New world", creating);
        if self.race.page {
            return self.race.draw(e, c);
        }
        if let Some(draft) = &self.draft {
            return draft.draw(c);
        }
        if self.plans {
            return self.draw_plans(c);
        }
        let Some(chart) = &self.chart else { return };
        let name = match e.origin.scene {
            Scene::Wildwood => "Wildwood",
            Scene::Vale => "Silver Vale",
            Scene::Gorge => "Ember Gorge",
            Scene::Highlands => "Highlands",
            _ => "River valley",
        };
        c.bold(224, 8, 2, name, PAPER);
        c.text(224, 33, 1, &format!("{} {}       {} / 3 {}", c.translate("Seed"), e.origin.seed, self.visited.count_ones(), c.translate("discovered")), GREEN);
        chart.paper(c);
        let pos = location(e);
        let coords = |q: Vec2| {
            let delta = (q - chart.center) * 2.0 / chart.scale;
            (delta * (84. / delta.abs().max_element().max(84.))).round().as_ivec2() + glam::IVec2::new(104, 100)
        };
        let target = coords(self.target());
        let distance = target.as_vec2().distance(Vec2::new(104., 100.));
        if self.tracking {
            for j in (6..distance as i32).step_by(5) {
                let t = j as f32 / distance;
                let p = Vec2::new(104., 100.).lerp(target.as_vec2(), t).round().as_ivec2();
                c.rect([p.x - 1, p.y - 1, 3, 3], INK);
                c.rect([p.x, p.y, 1, 1], GOLD);
            }
        }
        for i in 0..4 {
            let Some(q) = self.sites.get(i).map(|s| s.xz()).or(self.camp) else { continue };
            let label = if i == CAMP { "C".into() } else { (i + 1).to_string() };
            let p = coords(q);
            let (x, y) = (p.x, p.y);
            let color = if self.selected == i && self.tracking {
                GOLD
            } else if self.visited & (1 << i) != 0 {
                MINT
            } else {
                PAPER
            };
            c.rect([x - 8, y - 8, 16, 16], INK);
            c.rect([x - 6, y - 6, 12, 12], color);
            c.bold(x - 3, y - 3, 1, &label, INK);
        }
        // The needle follows the view, including an orbit round the skiff.
        let f = e.camera.forward().xz().normalize_or_zero();
        c.rect([100, 96, 9, 9], INK);
        c.rect([102, 98, 5, 5], PAPER);
        for t in 4..10 {
            let v = (f * t as f32).round().as_ivec2();
            c.rect([103 + v.x, 99 + v.y, 3, 3], GOLD);
        }
        c.rect([17, 14, 16, 15], INK);
        c.bold(22, 18, 1, e.compass(0.), PAPER);
        c.rect([16, 173, 72, 14], INK);
        c.rect([20, 179, (20.0 / chart.scale).round() as i32, 2], PAPER);
        c.text(64, 176, 1, "10 m", PAPER);
        c.button([12, 197, 91, 17], 5, if self.wide { "Zoom in" } else { "Zoom out" }, false);
        let compass = |p: Vec2| {
            let d = p - pos;
            let heading = d.x.atan2(-d.y).to_degrees().rem_euclid(360.);
            let dir = e.compass(heading);
            if d.length() > 999. {
                format!("{:.1} km {dir}", d.length() / 1000.)
            } else {
                format!("{:.0} m {dir}", d.length())
            }
        };
        if self.camp.is_some() {
            c.button([107, 197, 89, 17], 3, "Track camp", self.selected == CAMP && self.tracking);
        }
        for (i, site) in self.sites.iter().enumerate() {
            let y = 55 + 29 * i as i32;
            let done = self.visited & (1 << i) != 0;
            c.button([224, y, 122, 24], i as u32, &format!("{}   {}", i + 1, c.translate(self.names[i])), self.selected == i && self.tracking);
            c.text(358, y + 8, 1, &compass(site.xz()), PAPER);
            c.text(435, y + 8, 1, if done { "Visited" } else { PLANS[i] }, if done { MINT } else { GOLD });
        }
        c.text(224, 148, 1, "Visit a marker on foot to unlock its plan.", GREEN);
        c.button([224, 178, 128, 25], 4, if self.camp.is_none() { "Set camp here" } else { "Move camp here" }, false);
        if self.tracking {
            c.button([361, 178, 132, 25], 24, "Stop tracking", false);
        } else {
            c.button([361, 178, 132, 25], 23, "Building plans", false);
        }
    }

    fn draw_plans(&self, c: &mut MenuPanel<'_, '_>) {
        use papinvox_app::Tool;
        let rows = [
            (9, Tool::Skiff, "Skiff", "Launch on open water", true),
            (19, Tool::Box, "Sluice", "Fill it, then open the gate", true),
            (20, Tool::Water, "Water jet", "Spray, pump and drain", true),
            (6, Tool::Lantern, "Trail light", self.names[0], self.visited & 1 != 0),
            (7, Tool::Line, "Stone steps", self.names[1], self.visited & 2 != 0),
            (8, Tool::Room, "Shelter", self.names[2], self.visited & 4 != 0),
        ];
        for (i, (id, icon, name, description, unlocked)) in rows.into_iter().enumerate() {
            let x = 6 + (i % 3) as i32 * 169;
            let y = 5 + (i / 3) as i32 * 106;
            c.item(x + 56, y, 3, icon);
            if unlocked {
                c.button([x + 10, y + 54, 140, 22], id, name, false);
                c.centre(x + 80, y + 84, description, GREEN);
            } else {
                c.centre(x + 80, y + 60, name, PAPER);
                c.centre(x + 80, y + 80, &format!("{}   {}", c.translate("Visit"), c.translate(description)), GOLD);
            }
        }
    }
}

impl Chart {
    fn paper(&self, c: &mut MenuPanel<'_, '_>) {
        c.rect([8, 4, 192, 192], INK);
        c.rect([10, 6, 188, 188], [0.75, 0.72, 0.5, 1.0]);
        for &([x, y, w, h], color) in &self.runs {
            c.rect([x + 10, y - 17, w, h], color);
        }
        if self.snow {
            c.rect([16, 150, 92, 14], INK);
            c.rect([20, 154, 6, 6], [0.72, 0.88, 0.98, 1.]);
            c.text(30, 153, 1, "Snow belt", PAPER);
        }
    }
    fn new(land: &FarLand, center: Vec2, scale: f32, params: &GenParams) -> Self {
        let wl = params.wl() as f32;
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
                    let band = [-0.8, 0.0, 0.45, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0].partition_point(|v| *v <= h);
                    let mut shade = palette[band];
                    if params.scene == Scene::Vale && band >= 2 {
                        let snow = (super::weather::cold(q.x / cpm, q.y / cpm) * 4.).round() * 0.17;
                        for (channel, ice) in shade.iter_mut().zip([0.83, 0.93, 1.]) {
                            *channel += (ice - *channel) * snow;
                        }
                    }
                    Some(shade)
                };
                if color != last {
                    if let Some(shade) = last {
                        runs.push(([2 + start * 2, 25 + z * 2, (x - start) * 2, 2], shade));
                    }
                    last = color;
                    start = x;
                }
            }
        }
        Self { center, scale, runs, snow: params.scene == Scene::Vale }
    }
}

/// Dimensions in decimetres. At 1.25 cm the largest plan still fits MAX_CELLS.
fn plan(index: usize, r: i32) -> Prefab {
    if index == 3 {
        return Engine::skiff_plan(r);
    }
    if index == 0 {
        return Engine::lantern_plan(r);
    }
    let size = match index {
        1 => IVec3::new(12, 10, 15),
        4 => IVec3::new(24, 14, 22),
        _ => IVec3::new(18, 22, 12),
    };
    let mut p = Prefab::new(size * r);
    let mut fill = |a: [i32; 3], b: [i32; 3], m| p.fill_box(IVec3::from(a) * r, IVec3::from(b) * r, m);
    match index {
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
    if e.origin.scene.woodland() {
        e.walk_from_camera();
    }
    let trail = e.camera.clone();
    for name in ["trail", "edge", "atlas", "create", "plan", "skiff", "split", "drift", "sluice", "breach", "outflow"] {
        if name == "edge" {
            if !e.origin.scene.woodland() {
                continue;
            }
            e.player = None;
            let m = Engine::cells_per_metre();
            e.camera = Camera::look_at(Vec3::new(22.0, 30.0, 14.0) * m, Vec3::new(38.0, 13.0, -15.0) * m, 70.0);
        }
        if name == "atlas" {
            if e.origin.scene.woodland() {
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
        Some(GenParams { seed: self.seed.parse().ok()?, scene: self.scene, bridge: !self.scene.woodland(), ..GenParams::at_res(self.res) })
    }
    fn refresh(&mut self) {
        self.confirm = false;
        self.preview = self.params().and_then(|p| {
            let center = p.size().as_vec3().xz() / (20.0 * self.res as f32);
            Some(Chart::new(&FarLand::new(&p)?, center, 1.0, &p))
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
        if let Some(chart) = &self.preview {
            chart.paper(c);
            c.rect([16, 171, 112, 16], INK);
            c.text(23, 176, 1, "92 m   /   Terrain", PAPER);
        } else {
            c.text(15, 114, 1, "Enter a seed from 0 to 4294967295.", GOLD);
        }
        if self.confirm {
            c.bold(224, 16, 2, "Leave this world?", GOLD);
            c.text(224, 54, 1, "Unsaved changes will be lost.", PAPER);
            c.text(224, 83, 1, &format!("{}   {}", c.translate("New seed"), self.seed), GREEN);
            c.button([224, 143, 125, 28], 17, "Cancel", false);
            c.button([358, 143, 140, 28], 16, "Start new world", true);
            return;
        }
        c.bold(224, 9, 1, "Landscape", PAPER);
        for (i, (id, scene, label)) in [
            (26, Scene::Vale, "Silver Vale"),
            (21, Scene::Wildwood, "Wildwood"),
            (11, Scene::Landscape, "River valley"),
            (18, Scene::Gorge, "Ember gorge"),
            (12, Scene::Highlands, "Highlands"),
        ]
        .into_iter()
        .enumerate()
        {
            c.button([224 + i as i32 % 2 * 139, 23 + i as i32 / 2 * 23, 134, 21], id, label, self.scene == scene);
        }
        c.bold(224, 94, 1, "Type a seed", PAPER);
        c.rect([224, 111, 176, 27], INK);
        c.text(235, 121, 1, &format!("{}_", self.seed), if self.replace { GOLD } else { PAPER });
        c.button([405, 111, 92, 27], 13, "Shuffle", false);
        if self.preview.is_some() {
            c.button([224, 163, 273, 31], 15, "Create world", true);
        }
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
