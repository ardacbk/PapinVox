//! The demo opts into a versioned player record inside the checkpoint's
//! opaque game data. The core checkpoint and other games are unaffected.
use super::*;

const BELT: usize = 92;
const HEADER: usize = BELT + 3 * regions::BAR_SLOTS;
const MAGIC: &[u8; 4] = b"PVJ1";
const WALK: u8 = 1;
const CROUCH: u8 = 2;
const SQUARE: u8 = 4;
const RAILS: u8 = 8;
const WAYSTONE: u8 = 16;
const CLOCK: u8 = 32;
const SEATED: u8 = 64;
const SWIMMING: u8 = 128;

// Append only. These numbers must not depend on the order in the pack.
const ITEMS: [Tool; 28] = [
    Tool::Build,
    Tool::Paint,
    Tool::Ignite,
    Tool::Water,
    Tool::Blast,
    Tool::Select,
    Tool::Stamp,
    Tool::Line,
    Tool::Box,
    Tool::Room,
    Tool::Ball,
    Tool::Fill,
    Tool::Earth,
    Tool::Level,
    Tool::Trail,
    Tool::Garden,
    Tool::Axe,
    Tool::Grove,
    Tool::Lantern,
    Tool::Bridge,
    Tool::Skiff,
    Tool::Rope,
    Tool::Hook,
    Tool::Beacon,
    Tool::Sculpt,
    Tool::Glow,
    Tool::Modules,
    Tool::Shovel,
];

fn item(tool: Tool) -> u8 {
    ITEMS.iter().position(|&t| t == tool).unwrap_or(0) as u8
}

fn pose(pos: Vec3, camera: &Camera) -> [f32; 5] {
    [pos.x, pos.y, pos.z, camera.yaw, camera.pitch]
}

impl Engine {
    pub(in crate::engine) fn pack_player(&self, data: &[u8]) -> Vec<u8> {
        let f = &self.field;
        let pl = self.player.as_ref();
        let seat = f.seat.as_ref();
        let mut flags = 0;
        for (flag, present) in [
            (WALK, pl.is_some() || seat.is_some_and(|s| s.walking)),
            (CROUCH, pl.is_some_and(|p| p.crouching)),
            (SQUARE, self.controls.cube_brush),
            (RAILS, f.rails),
            (WAYSTONE, f.waypoint.is_some()),
            (CLOCK, self.day.is_some()),
            (SEATED, seat.is_some()),
            (SWIMMING, pl.is_some_and(|p| p.swimming)),
        ] {
            if present {
                flags |= flag;
            }
        }
        let mut out = Vec::with_capacity(HEADER + data.len());
        out.extend(MAGIC);
        out.extend([
            flags,
            item(self.tool()),
            item(f.previous),
            f.radius_dm as u8,
            f.planted as u8,
            f.flower as u8,
            f.turns as u8,
            self.controls.brush.clamp(0, 255) as u8,
        ]);
        out.extend((self.controls.selected as u32).to_le_bytes());
        out.extend(self.vessel().map_or(0, |b| b.id).to_le_bytes());
        let environment =
            [seat.map_or(0., |s| s.distance_m), self.day.as_ref().map_or(0., |d| d.hour), self.day.as_ref().map_or(0., |d| d.day_length_s), self.settings.rain];
        let position = pose(pl.map_or(self.camera.pos, |p| p.pos), &self.camera);
        let waypoint = f.waypoint.as_ref().map_or([0.; 5], |w| pose(w.pos, w));
        for v in environment.into_iter().chain(position).chain(waypoint).chain(self.settings.sun_dir.to_array()) {
            out.extend(v.to_le_bytes());
        }
        debug_assert_eq!(out.len(), BELT);
        for (i, pin) in f.pins.iter().enumerate() {
            out.extend(self.controls.materials.get(i).copied().unwrap_or(AIR).to_le_bytes());
            out.push(pin.map_or(u8::MAX, item));
        }
        debug_assert_eq!(out.len(), HEADER);
        out.extend(data);
        out
    }

    pub(in crate::engine) fn unpack_player(&mut self, data: &mut Vec<u8>) {
        let Some(header) = data.first_chunk::<HEADER>().filter(|h| h.starts_with(MAGIC)) else {
            return;
        };
        let mut floats = header[24..BELT].chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()));
        let [distance, hour, day_length_s, rain, x, y, z, yaw, pitch, wx, wy, wz, wyaw, wpitch]: [f32; 14] = std::array::from_fn(|_| floats.next().unwrap());
        let sun = Vec3::from_array(std::array::from_fn(|_| floats.next().unwrap()));
        let pos = Vec3::new(x, y, z);
        let waypoint = Vec3::new(wx, wy, wz);
        let flags = header[4];
        let sculpting = self.controls.sculpting;
        let tool = |i: usize| ITEMS.get(usize::from(header[i])).copied().unwrap_or(Tool::Build).for_pack(sculpting);
        let selected = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        let body = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let valid = |p: Vec3| p.is_finite() && p.abs().max_element() < (i32::MAX / 4) as f32;
        if valid(pos) && [yaw, pitch, distance, hour, day_length_s, rain].iter().all(|f| f.is_finite()) {
            let f = &mut self.field;
            f.radius_dm = i32::from(header[7]).clamp(2, 10);
            f.planted = usize::from(header[8]) % construction::TREES.len();
            f.flower = usize::from(header[9]) % construction::FLOWERS.len();
            f.turns = i32::from(header[10] % 4);
            f.rails = flags & RAILS != 0;
            if flags & WAYSTONE != 0 && valid(waypoint) && wyaw.is_finite() && wpitch.is_finite() {
                f.waypoint = Some(Camera { pos: waypoint, yaw: wyaw, pitch: wpitch.clamp(-1.56, 1.56), fov_y: self.camera.fov_y });
            }
            self.controls.cube_brush = !sculpting && flags & SQUARE != 0;
            self.controls.brush = i32::from(header[11]).min(self.controls.max_brush);
            if sculpting {
                self.controls.brush = self.controls.brush.clamp(res(), 8 * res());
            }
            self.controls.selected = selected.min(self.controls.materials.len().saturating_sub(1));
            self.day = (flags & CLOCK != 0).then_some(DayNight { hour: hour.rem_euclid(24.), day_length_s: day_length_s.max(0.) });
            self.settings.rain = rain.clamp(0., 1.);
            if sun.is_finite() && (0.1..=10.).contains(&sun.length_squared()) {
                self.settings.sun_dir = sun;
            }
            let materials = &mut self.controls.materials;
            for (i, slot) in header[BELT..].chunks_exact(3).enumerate().take(materials.len()) {
                let id = u16::from_le_bytes([slot[0], slot[1]]);
                if let Some(offset) = materials[i..].iter().position(|&m| m == id) {
                    materials.swap(i, i + offset);
                } else if self.controls.pick_any && id != AIR && papinvox_core::material::get(id).is_some() && !materials.contains(&id) {
                    materials.push(id);
                    let last = materials.len() - 1;
                    materials.swap(i, last);
                }
                // a game that chose its tools keeps its own row
                if f.offered.is_some() {
                    continue;
                }
                f.pins[i] = ITEMS
                    .get(usize::from(slot[2]))
                    .copied()
                    .map(|t| t.for_pack(sculpting))
                    .filter(|&t| t != Tool::Stamp && (t != Tool::Blast || self.controls.blast_m > 0.));
            }
            // A clipboard is transient. A saved stamp must never silently
            // acquire some other plan copied after the save.
            if tool(5) == Tool::Stamp || !self.offers(tool(5)) || !self.equip_tool(tool(5)) {
                let first = self.field.pins.iter().flatten().next().copied();
                self.equip_tool(first.filter(|_| self.field.offered.is_some()).unwrap_or(Tool::Build));
            }
            self.field.previous = if tool(6) == Tool::Stamp { Tool::Build.for_pack(sculpting) } else { tool(6) };
            if !self.offers(self.field.previous) {
                self.field.previous = self.tool();
            }
            let seated = flags & SEATED != 0 && self.tool() == Tool::Skiff;
            self.player = (flags & WALK != 0).then(|| {
                let mut p = Player::new(if seated { pos - Vec3::Y * eye_height() } else { pos });
                p.crouching = flags & CROUCH != 0;
                p.swimming = flags & SWIMMING != 0;
                p
            });
            self.camera.pos = self.player.as_ref().map_or(pos, Player::eye);
            if seated && self.sim.bodies.iter().any(|b| b.id == body && (b.rot * Vec3::Y).y >= 0.25) {
                self.board(body);
                if let Some(s) = &mut self.field.seat {
                    s.distance_m = distance.clamp(0., 6.5);
                }
            }
            self.camera.yaw = yaw;
            self.camera.pitch = pitch.clamp(-1.56, 1.56);
            self.ride_camera();
            self.view.reset_history = true;
        }
        data.drain(..HEADER);
    }
}
