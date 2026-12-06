//! The window-free half of the runtime: the simulation, the camera, the
//! walking player, input state and the built-in controls. Nothing here
//! needs a GPU or a window, so a game's logic can be driven and tested
//! headless with [`Engine::step`] and [`Engine::frame`].

use std::collections::HashSet;

use glam::{IVec3, Vec2, Vec3};
use voxel_core::body::VoxelBody;
use voxel_core::effects::Effects;
use voxel_core::material::{ids, PLACEABLE};
use voxel_core::player::Player;
use voxel_core::raycast::{GpuGrid, Hit, Upload};
use voxel_core::sim::{Command, Sim, DT};
use voxel_core::world::{EditShape, MaterialId, World, AIR, BRICK, CHUNK};
use voxel_render::{Camera, FrameSettings};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::Game;

/// While a mouse button is held, one edit every this many ticks.
const EDIT_REPEAT_TICKS: u64 = 8;

/// Keys and buttons held now, and what the mouse did this frame.
#[derive(Clone, Debug, Default)]
pub struct Input {
    keys: HashSet<KeyCode>,
    buttons: HashSet<MouseButton>,
    /// Mouse movement since the last frame, in pixels (only while captured).
    pub look: Vec2,
    /// Wheel movement since the last frame, in lines (up is positive).
    pub wheel: f32,
    /// The cursor is hidden and held by the window (click into the window to
    /// capture it, Escape to let go). Set it to false to release it.
    pub captured: bool,
}

impl Input {
    /// Is the key held down?
    pub fn down(&self, key: KeyCode) -> bool {
        self.keys.contains(&key)
    }
    /// Is the mouse button held down?
    pub fn button(&self, b: MouseButton) -> bool {
        self.buttons.contains(&b)
    }
    /// Forget every held key and button (the window lost focus).
    pub fn release_all(&mut self) {
        self.keys.clear();
        self.buttons.clear();
        self.captured = false;
    }
}

/// The controls the runtime provides on its own. Turn a group off to handle
/// those keys yourself in [`Game::key`] and [`Game::tick`].
#[derive(Clone, Debug)]
pub struct Controls {
    /// Mouse look; WASD to move, Space to jump (or rise), C or Ctrl to crouch
    /// (or sink), Shift to run, F to switch between walking and flying.
    pub movement: bool,
    /// Left button digs, right button places the selected material, the
    /// wheel picks the material.
    pub editing: bool,
    /// Materials the right button places, in hotbar order (at most 9 are shown).
    pub materials: Vec<MaterialId>,
    /// Index into `materials`.
    pub selected: usize,
    /// Brush radius in cells (0: a single cell).
    pub brush: i32,
    /// How far the crosshair reaches, metres.
    pub reach_m: f32,
    /// Radians per pixel of mouse movement.
    pub look_speed: f32,
    /// Walking speed, metres per second (running is 1.6 times faster).
    pub walk_speed: f32,
    /// Flying speed, metres per second (Shift: 3.5 times faster).
    pub fly_speed: f32,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            movement: true,
            editing: true,
            materials: PLACEABLE.to_vec(),
            selected: 0,
            brush: 2 * voxel_core::res(),
            reach_m: 16.0,
            look_speed: 0.0025,
            walk_speed: 4.0,
            fly_speed: 4.5,
        }
    }
}

/// Everything a game reaches through its hooks: the simulation (world,
/// bodies, water), the camera, the player and the frame settings.
///
/// Positions are in global cells; one metre is [`Engine::cells_per_metre`]
/// cells. The world is fixed in size: it covers the chunks it was built with.
pub struct Engine {
    /// World, bodies, water and structural support; steps at 60 Hz.
    pub sim: Sim,
    /// The view. With a walking player it follows the player's eye.
    pub camera: Camera,
    /// The walking player; `None` while flying.
    pub player: Option<Player>,
    /// Renderer switches (shadows, grass, sun direction, ...).
    pub settings: FrameSettings,
    /// Particles to emit this frame (spray, chips, bubbles). Drawn only.
    pub effects: Effects,
    pub input: Input,
    pub controls: Controls,
    /// Shown in the window title.
    pub status: String,
    grid: GpuGrid,
    uploads: Vec<Upload>,
    size: IVec3,
    next_op: u64,
    last_edit_tick: u64,
    time: f32,
}

impl Engine {
    /// Take over a built world. Its chunks must have non-negative
    /// coordinates; the world is the box from the origin to the furthest one.
    pub fn new(world: World) -> Result<Self, String> {
        let mut hi = IVec3::splat(-1);
        for &c in world.chunk_coords() {
            if c.min_element() < 0 {
                return Err(format!("chunk {c} has a negative coordinate; build the world from the origin up"));
            }
            hi = hi.max(c);
        }
        if hi.min_element() < 0 {
            return Err("the world has no chunks".into());
        }
        let chunks = hi + IVec3::ONE;
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, chunks * (CHUNK / BRICK));
        let mut sim = Sim::new(world);
        sim.world.clear_dirty();
        let size = chunks * CHUNK;
        let mut e = Self {
            sim,
            camera: Camera::look_at(Vec3::ZERO, Vec3::X, 70.0),
            player: None,
            settings: FrameSettings::default(),
            effects: Effects::new(),
            input: Input::default(),
            controls: Controls::default(),
            status: String::new(),
            grid,
            uploads: Vec::new(),
            size,
            next_op: 1,
            last_edit_tick: 0,
            time: 0.0,
        };
        // above the middle of the world, looking along +X
        let (cx, cz) = (size.x / 2, size.z / 2);
        let ground = e.surface_y(cx, cz).unwrap_or(0) as f32;
        let at = Vec3::new(cx as f32 + 0.5, ground + 3.0 * Self::cells_per_metre(), cz as f32 + 0.5);
        e.camera = Camera::look_at(at, at + Vec3::new(1.0, -0.2, 0.0), 70.0);
        Ok(e)
    }

    /// Cells in one metre at the current resolution ([`voxel_core::set_res`]).
    pub fn cells_per_metre() -> f32 {
        1.0 / voxel_core::voxel_size_m()
    }

    /// The world's size in cells.
    pub fn size(&self) -> IVec3 {
        self.size
    }

    /// Seconds of simulation since the start (ticks × 1/60 s).
    pub fn time(&self) -> f32 {
        self.time
    }

    /// The GPU mirror of the world (bricks and bodies), kept current after
    /// every tick.
    pub fn grid(&self) -> &GpuGrid {
        &self.grid
    }

    /// Height of the top non-air cell of the column, if there is one.
    pub fn surface_y(&self, x: i32, z: i32) -> Option<i32> {
        (0..self.size.y).rev().find(|&y| self.sim.world.material(IVec3::new(x, y, z)) != AIR)
    }

    /// The world cell under the crosshair within `reach_m` metres (bodies
    /// are not counted; see [`Engine::pick_body`]).
    pub fn pick(&self, reach_m: f32) -> Option<Hit> {
        let h = self.grid.raycast(self.camera.pos, self.camera.forward(), 4096).hit()?;
        (h.t <= reach_m * Self::cells_per_metre()).then_some(h)
    }

    /// The nearest moving body under the crosshair within `reach_m` metres:
    /// its id and distance in cells.
    pub fn pick_body(&self, reach_m: f32) -> Option<(u64, f32)> {
        let (o, d) = (self.camera.pos, self.camera.forward());
        let reach = reach_m * Self::cells_per_metre();
        self.sim.bodies.iter().filter_map(|b| b.raycast(o, d, reach).map(|h| (b.id, h.t))).min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Fill `shape` with `material` (AIR digs) on the next tick. Effects are
    /// emitted and the edit is recorded like any other command. Returns the
    /// op id, which [`Engine::undo`] takes.
    pub fn edit(&mut self, shape: EditShape, material: MaterialId) -> u64 {
        if material == AIR {
            self.effects.dig(&self.sim.world, &shape);
        } else {
            self.effects.place(&self.sim.world, &shape, material);
        }
        let op_id = self.op();
        self.sim.submit(Command::Edit { op_id, shape, material });
        op_id
    }

    /// Revert the cells an earlier edit changed that still hold its values.
    pub fn undo(&mut self, target: u64) -> u64 {
        let op_id = self.op();
        self.sim.submit(Command::Undo { op_id, target });
        op_id
    }

    /// Turn loose cells into a moving body (it falls, tumbles, floats).
    /// The cells are given in world positions and need not be in the world.
    /// Returns the body's id.
    pub fn spawn_body(&mut self, cells: &[(IVec3, MaterialId)]) -> u64 {
        self.sim.spawn_body(VoxelBody::from_world_cells(0, cells))
    }

    /// Put a walking player on the ground at (x, z) (cells), or as near as
    /// possible above it, with the camera at its eye.
    pub fn walk_at(&mut self, x: f32, z: f32) {
        let w = &self.sim.world;
        let top = self.surface_y(x as i32, z as i32).unwrap_or(0) as f32 + 1.0;
        let mut pl = Player::new(Vec3::new(x, top, z));
        let mut n = 0;
        while pl.collides_at(w, pl.pos) && n < 4000 {
            pl.pos.y += 1.0;
            n += 1;
        }
        self.camera.pos = pl.eye();
        self.player = Some(pl);
    }

    /// Stop walking: the camera flies freely from where the eye was.
    pub fn fly(&mut self) {
        self.player = None;
    }

    /// Uploads for the GPU mirror since the last call (the window layer
    /// sends them to the renderer).
    pub fn take_uploads(&mut self) -> Vec<Upload> {
        std::mem::take(&mut self.uploads)
    }

    fn op(&mut self) -> u64 {
        let id = self.next_op;
        self.next_op += 1;
        id
    }

    /// One fixed tick (1/60 s): repeated edits from held buttons,
    /// [`Game::tick`], movement, the simulation step, then the GPU mirror.
    pub fn step<G: Game>(&mut self, game: &mut G) {
        if self.controls.editing && self.input.captured && self.sim.tick >= self.last_edit_tick + EDIT_REPEAT_TICKS {
            if self.input.button(MouseButton::Left) {
                self.builtin_edit(true);
            } else if self.input.button(MouseButton::Right) {
                self.builtin_edit(false);
            }
        }
        game.tick(self);
        if self.controls.movement {
            self.movement(DT as f32);
        }
        self.sim.step();
        self.time = self.sim.tick as f32 * DT as f32;
        let dirty = self.sim.world.drain_dirty_bricks();
        if !dirty.is_empty() {
            let up = self.grid.update(&self.sim.world, &dirty);
            self.uploads.push(up);
        }
        if let Some(up) = self.grid.set_bodies(&self.sim.bodies) {
            self.uploads.push(up);
        }
    }

    /// Per-frame work after the ticks: mouse look, the material wheel,
    /// particle bookkeeping, the crosshair and [`Game::frame`].
    pub fn frame<G: Game>(&mut self, game: &mut G, dt: f32) {
        if self.controls.movement && self.input.captured {
            let k = self.controls.look_speed;
            self.camera.yaw += self.input.look.x * k;
            self.camera.pitch = (self.camera.pitch - self.input.look.y * k).clamp(-1.55, 1.55);
        }
        let n = self.controls.materials.len();
        if self.controls.editing && self.input.wheel != 0.0 && n > 0 {
            let d = -self.input.wheel.signum() as i32;
            self.controls.selected = (self.controls.selected as i32 + d).rem_euclid(n as i32) as usize;
        }
        self.effects.update(&mut self.sim);
        self.settings.dt = dt.min(0.1);
        self.settings.time = self.time;
        if self.controls.editing {
            self.settings.selected = self.pick(self.controls.reach_m).map(|h| (h.cell, h.normal));
            self.settings.brush_radius = self.controls.brush.max(0);
            let shown: Vec<MaterialId> = self.controls.materials.iter().copied().take(9).collect();
            self.settings.hotbar = (!shown.is_empty()).then(|| (shown, self.controls.selected.min(8)));
        } else {
            self.settings.selected = None;
            self.settings.hotbar = None;
        }
        game.frame(self, dt);
        self.input.look = Vec2::ZERO;
        self.input.wheel = 0.0;
    }

    /// A key went down or up: the built-in keys, then [`Game::key`].
    pub fn key<G: Game>(&mut self, game: &mut G, key: KeyCode, pressed: bool) {
        if pressed {
            self.input.keys.insert(key);
        } else {
            self.input.keys.remove(&key);
        }
        if pressed && key == KeyCode::Escape {
            self.input.captured = false;
        }
        if pressed && self.controls.movement && key == KeyCode::KeyF {
            if self.player.is_some() {
                self.fly();
            } else {
                let p = self.camera.pos;
                self.walk_at(p.x, p.z);
            }
        }
        game.key(self, key, pressed);
    }

    /// A mouse button went down or up: the built-in edit, then [`Game::mouse`].
    pub fn mouse<G: Game>(&mut self, game: &mut G, button: MouseButton, pressed: bool) {
        if pressed {
            self.input.buttons.insert(button);
        } else {
            self.input.buttons.remove(&button);
        }
        if pressed && self.controls.editing && self.input.captured {
            match button {
                MouseButton::Left => self.builtin_edit(true),
                MouseButton::Right => self.builtin_edit(false),
                _ => {}
            }
        }
        game.mouse(self, button, pressed);
    }

    fn builtin_edit(&mut self, dig: bool) {
        self.last_edit_tick = self.sim.tick;
        let Some(h) = self.pick(self.controls.reach_m) else { return };
        let material = if dig { AIR } else { self.controls.materials.get(self.controls.selected).copied().unwrap_or(ids::STONE) };
        let center = if dig { h.cell } else { h.cell + h.normal };
        if !dig && h.normal == IVec3::ZERO {
            return;
        }
        let r = self.controls.brush;
        let shape = if r <= 0 { EditShape::Cell(center) } else { EditShape::Sphere { center, radius: r as f32 + 0.5 } };
        if !dig {
            // never inside the camera or the player
            let cells = shape.cells();
            if cells.contains(&self.camera.pos.floor().as_ivec3()) || self.player.as_ref().is_some_and(|p| p.overlaps_cells(&cells)) {
                return;
            }
        }
        self.edit(shape, material);
    }

    fn movement(&mut self, dt: f32) {
        let (f, r, _) = self.camera.basis();
        let flat = Vec3::new(f.x, 0.0, f.z).normalize_or_zero();
        let k = |c| self.input.down(c);
        let mut v = Vec3::ZERO;
        if k(KeyCode::KeyW) {
            v += flat;
        }
        if k(KeyCode::KeyS) {
            v -= flat;
        }
        if k(KeyCode::KeyD) {
            v += r;
        }
        if k(KeyCode::KeyA) {
            v -= r;
        }
        let jump = k(KeyCode::Space);
        let crouch = k(KeyCode::KeyC) || k(KeyCode::ControlLeft);
        let run = k(KeyCode::ShiftLeft);
        let cpm = Self::cells_per_metre();
        if let Some(pl) = &mut self.player {
            self.sim.player_crouch(pl, crouch);
            let speed = self.controls.walk_speed
                * if pl.crouching {
                    0.45
                } else if run {
                    1.6
                } else {
                    1.0
                };
            let wish = Vec3::new(v.x, 0.0, v.z).normalize_or_zero() * speed * cpm;
            self.sim.player_step(pl, wish, jump, dt);
            if let Some(push) = self.sim.push_contact(pl, wish) {
                self.sim.submit(push);
            }
            // the eye follows steps and crouching smoothly, never more than 30 cm behind
            let eye = pl.eye();
            let lag = 0.3 * cpm;
            let y = if pl.on_ground { self.camera.pos.y + (eye.y - self.camera.pos.y) * (dt * 14.0).min(1.0) } else { eye.y };
            self.camera.pos = Vec3::new(eye.x, y.clamp(eye.y - lag, eye.y + lag), eye.z);
            return;
        }
        if jump {
            v += Vec3::Y;
        }
        if crouch {
            v -= Vec3::Y;
        }
        let speed = self.controls.fly_speed * if run { 3.5 } else { 1.0 } * cpm;
        let pad = Vec3::splat(20.0 * cpm);
        self.camera.pos = (self.camera.pos + v.normalize_or_zero() * speed * dt).clamp(-pad, self.size.as_vec3() + pad);
    }
}
