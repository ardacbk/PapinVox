//! Save slots, autosaves, key bindings, the settings file and the
//! surroundings the sound hears, without a window. Runs at 10 cm cells.

use std::path::PathBuf;

use papinvox_app::bindings::{Slot, SlotInput};
use papinvox_app::prelude::*;

/// 8 × 4 × 8 m: a 50 cm stone floor, a 2 m wall on the +X side and a pool
/// 1 m deep in one corner.
fn floor() -> Engine {
    papinvox_core::set_res(1);
    let mut w = World::with_chunks(IVec3::new(3, 2, 3));
    w.fill_box(IVec3::ZERO, IVec3::new(96, 5, 96), ids::STONE);
    w.fill_box(IVec3::new(70, 5, 0), IVec3::new(72, 25, 96), ids::STONE);
    // the pool: walls round 20 cm cells of water
    w.fill_box(IVec3::new(2, 5, 2), IVec3::new(24, 16, 24), ids::STONE);
    w.fill_box(IVec3::new(4, 6, 4), IVec3::new(22, 16, 22), ids::WATER);
    w.compact_all();
    Engine::new(w).expect("world")
}

/// A fresh folder in the system's temporary folder.
fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("papinvox-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn steps(e: &mut Engine, n: usize) {
    for _ in 0..n {
        e.step(&mut ());
    }
}

#[test]
fn slots_list_newest_first_and_a_damaged_one_loads_its_backup() {
    let dir = temp("slots");
    let mut e = floor();
    e.saves.dir = Some(dir.clone());
    e.save_slot(&(), "first").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    steps(&mut e, 10);
    let b = e.save_slot(&(), "second").unwrap();
    assert_eq!(b.tick, 10);
    let names: Vec<String> = e.list_slots().into_iter().map(|s| s.name).collect();
    assert_eq!(names, ["second", "first"]);
    assert!(e.save_slot(&(), "../escape").is_err());

    // saving over "first" keeps the old one as its backup
    std::thread::sleep(std::time::Duration::from_millis(30));
    steps(&mut e, 10);
    e.save_slot(&(), "first").unwrap();
    let path = dir.join("first.vxs");
    assert!(dir.join("first.vxs.bak").exists());
    assert_eq!(e.list_slots()[0].name, "first", "newest first");

    // a half-written file falls back to the backup (tick 0)
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    let listed = e.list_slots().into_iter().find(|s| s.name == "first").unwrap();
    assert!(listed.damaged.is_some());
    steps(&mut e, 5);
    let loaded = e.load_slot(&mut (), "first").unwrap();
    assert!(loaded.from_backup && loaded.problem.is_some());
    assert_eq!(e.sim.tick, 0);
    // a damaged file does not replace a good backup
    steps(&mut e, 4);
    e.save_slot(&(), "first").unwrap();
    assert_eq!(papinvox_core::save::read_header(&std::fs::read(dir.join("first.vxs.bak")).unwrap()).unwrap().1, 0);

    // only the backup left: still listed and loadable
    std::fs::remove_file(&path).unwrap();
    let only = e.list_slots().into_iter().find(|s| s.name == "first").unwrap();
    assert!(only.backup_only);
    assert!(e.load_slot(&mut (), "first").unwrap().from_backup);
    // both damaged: a clear error, the running state kept
    std::fs::write(dir.join("first.vxs.bak"), b"PAPINVOX-CKPT broken").unwrap();
    steps(&mut e, 3);
    let tick = e.sim.tick;
    let err = e.load_slot(&mut (), "first").unwrap_err();
    assert!(err.contains("backup"), "{err}");
    assert_eq!(e.sim.tick, tick);

    e.delete_slot("first").unwrap();
    assert!(!dir.join("first.vxs.bak").exists());
    assert!(e.delete_slot("first").is_err());
    assert_eq!(e.list_slots().len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn autosaves_take_turns_and_wait_while_paused() {
    let dir = temp("autosave");
    let mut e = floor();
    e.saves.dir = Some(dir.clone());
    e.saves.autosave_minutes = 1.0 / 60.0;
    // paused (the menu is open): no time counts
    for _ in 0..5 {
        e.frame(&mut (), 0.5);
    }
    assert!(e.list_slots().is_empty());
    e.input.captured = true;
    let mut ticks = vec![];
    for _ in 0..3 {
        steps(&mut e, 7);
        e.frame(&mut (), 0.6);
        e.frame(&mut (), 0.6);
        assert!(e.status.starts_with("autosaved"), "{}", e.status);
        ticks.push(e.sim.tick);
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    let slots = e.list_slots();
    assert_eq!(slots.len(), 2, "two files take turns");
    assert!(slots.iter().all(|s| s.autosave));
    // the third went over the first: the newest holds the last tick, the other the second
    assert_eq!(slots[0].name, "autosave-1");
    assert_eq!(slots[0].tick, ticks[2]);
    assert_eq!(slots[1].tick, ticks[1]);
    // an autosave interrupted while writing leaves only its temporary file
    papinvox_core::save::write_atomic_faulty(&dir.join("autosave-2.vxs"), b"partial", papinvox_core::save::Fault::TempCutAt(3)).unwrap();
    assert_eq!(e.list_slots().iter().find(|s| s.name == "autosave-2").unwrap().tick, ticks[1]);
    e.saves.autosave_minutes = 0.0;
    assert_eq!(e.saves.autosave_in(), None);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[derive(Default)]
struct Jetpack {
    fired: Vec<(String, bool)>,
}

impl Game for Jetpack {
    fn start(&mut self, engine: &mut Engine) {
        engine.bindings.add("jetpack", "Jetpack", Some(Binding::Key(KeyCode::KeyJ)), Some(papinvox_app::pad::PadButton::Select));
    }
    fn action(&mut self, _: &mut Engine, action: &str, pressed: bool) {
        self.fired.push((action.into(), pressed));
    }
}

#[test]
fn rebound_keys_walk_and_games_hear_their_actions() {
    let mut e = floor();
    e.walk_at(40.0, 40.0);
    steps(&mut e, 30);
    e.camera.yaw = 0.0;
    e.camera.pitch = 0.0;
    // forward on I instead of W
    e.bindings.set(action::FORWARD, Slot::Key(0), Some(SlotInput::Bind(Binding::Key(KeyCode::KeyI)))).unwrap();
    let x0 = e.player.as_ref().unwrap().pos.x;
    e.key(&mut (), KeyCode::KeyW, true);
    steps(&mut e, 20);
    e.key(&mut (), KeyCode::KeyW, false);
    let x1 = e.player.as_ref().unwrap().pos.x;
    assert!((x1 - x0).abs() < 0.5, "W no longer walks: {x0} -> {x1}");
    e.key(&mut (), KeyCode::KeyI, true);
    steps(&mut e, 20);
    e.key(&mut (), KeyCode::KeyI, false);
    assert!(e.player.as_ref().unwrap().pos.x > x1 + 5.0);
    // fly on the middle button, from the mouse
    e.bindings.set(action::FLY, Slot::Key(1), Some(SlotInput::Bind(Binding::Mouse(MouseButton::Middle)))).unwrap();
    assert_eq!(e.bindings.action_for(Binding::Mouse(MouseButton::Middle)), Some(action::FLY), "taken from the material picker");
    assert!(e.bindings.get(action::PICK_MATERIAL).unwrap().keys[0].is_none());
    e.mouse(&mut (), MouseButton::Middle, true);
    assert!(e.player.is_none());

    // a game's own action, from its key and from the pad
    let mut g = Jetpack::default();
    g.start(&mut e);
    e.key(&mut g, KeyCode::KeyJ, true);
    e.key(&mut g, KeyCode::KeyJ, false);
    e.input.captured = true;
    e.pad_button(&mut g, papinvox_app::pad::PadButton::Select, true);
    let jet: Vec<_> = g.fired.iter().filter(|f| f.0 == "jetpack").collect();
    assert_eq!(jet.len(), 3, "{:?}", g.fired);
    assert!(e.action_held("jetpack"));
    // the pad's jump follows a rebinding of the pad slot
    e.bindings.set(action::JUMP, Slot::Pad, Some(SlotInput::Pad(papinvox_app::pad::PadButton::Y))).unwrap();
    assert_eq!(e.bindings.action_for_pad(papinvox_app::pad::PadButton::Y), Some(action::JUMP));
    assert_eq!(e.bindings.action_for_pad(papinvox_app::pad::PadButton::A), Some(action::FLY), "swapped");
}

#[test]
fn settings_survive_a_restart() {
    let dir = temp("settings");
    let path = dir.join("settings.txt");
    let mut e = floor();
    e.use_settings_file(&path);
    e.volume = 0.3;
    e.sound.music_volume = 0.25;
    e.settings.shadows = false;
    e.saves.autosave_minutes = 10.0;
    e.view.fullscreen = Some(false);
    e.view.render_scale = Some(0.75);
    e.bindings.set(action::JUMP, Slot::Key(0), Some(SlotInput::Bind(Binding::Key(KeyCode::KeyG)))).unwrap();
    e.set_setting("game.difficulty", "hard");
    e.store_settings().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("bind.jump = KeyG"), "{text}");

    let mut again = floor();
    // a game action bound in the file before the game adds it
    std::fs::write(&path, format!("{text}bind.jetpack = KeyK\nvolume = loud\n")).unwrap();
    let w = again.use_settings_file(&path);
    assert_eq!(w.fullscreen, Some(false));
    assert_eq!(w.render_scale, Some(0.75));
    assert!((again.volume - 0.8).abs() < 1e-6, "a bad value keeps the default");
    assert!((again.sound.music_volume - 0.25).abs() < 1e-6);
    assert!(!again.settings.shadows);
    assert_eq!(again.saves.autosave_minutes, 10.0);
    assert_eq!(again.bindings.action_for(Binding::Key(KeyCode::KeyG)), Some(action::JUMP));
    assert_eq!(again.setting("game.difficulty"), Some("hard"));
    let mut g = Jetpack::default();
    g.start(&mut again);
    assert_eq!(again.bindings.action_for(Binding::Key(KeyCode::KeyK)), Some("jetpack"));
    // changes are written at the end of a frame
    again.volume = 0.6;
    again.settings_changed();
    again.frame(&mut (), 0.0);
    assert!(std::fs::read_to_string(&path).unwrap().contains("volume = 0.60"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn water_rooms_and_walls_shape_the_sound() {
    let mut e = floor();
    let cpm = Engine::cells_per_metre();
    steps(&mut e, 2);
    // under the pool's surface, and above it
    e.camera.pos = Vec3::new(13.0, 8.0, 13.0);
    e.measure_acoustics();
    assert!(e.sound.acoustics.underwater > 0.9, "{:?}", e.sound.acoustics);
    e.camera.pos.y = 22.0;
    e.measure_acoustics();
    assert_eq!(e.sound.acoustics.underwater, 0.0);
    // open ground does not ring
    e.camera.pos = Vec3::new(40.0, 6.7, 40.0);
    e.measure_acoustics();
    let open = e.sound.acoustics;
    assert_eq!(open.reverb_mix, 0.0, "{open:?}");
    // a closed stone room does
    let room = EditShape::Box { min: IVec3::new(30, 5, 30), max: IVec3::new(56, 30, 56) };
    e.edit(room, ids::STONE);
    e.edit(EditShape::Box { min: IVec3::new(32, 5, 32), max: IVec3::new(54, 28, 54) }, AIR);
    steps(&mut e, 2);
    e.camera.pos = Vec3::new(43.0, 15.0, 43.0);
    e.measure_acoustics();
    let inside = e.sound.acoustics;
    assert!(inside.reverb_mix > 0.4 && inside.reverb_s > 0.3, "{inside:?}");
    assert!(inside.room_m < 2.0, "{inside:?}");
    // a source behind the room's wall is muffled, one inside is not
    e.sounds.clear();
    e.play(Sound::Dig, Some(Vec3::new(43.0, 15.0, 50.0)), 1.0);
    e.play(Sound::Dig, Some(Vec3::new(43.0, 15.0, 60.0)), 1.0);
    e.play(Sound::Dig, None, 1.0);
    let heard = e.take_sounds();
    assert_eq!(heard.iter().map(|s| s.muffle).collect::<Vec<_>>(), [0.0, 1.0, 0.0]);
    assert!(e.sounds.is_empty());
    let _ = cpm;
}

#[test]
fn sound_files_and_music() {
    let dir = temp("sounds");
    let path = dir.join("ping.wav");
    {
        let mut w = wav_writer(&path, 1, 44100);
        for i in 0..4410 {
            w.write_sample(((i as f32 * 0.06).sin() * 20000.0) as i16).unwrap();
        }
        w.finalize().unwrap();
    }
    let mut e = floor();
    let id = e.play_file(&path, Some(Vec3::new(10.0, 6.0, 10.0)), 0.5).unwrap();
    assert_eq!(e.load_sound(&path).unwrap(), id, "loaded once");
    assert!((e.sound.clip(id).unwrap().seconds() - 0.1).abs() < 1e-3);
    assert!(matches!(e.sounds.last().unwrap().sound, Sound::Clip { clip, .. } if clip == id));
    assert!(e.play_file(dir.join("missing.ogg"), None, 1.0).is_err());
    std::fs::write(dir.join("noise.ogg"), b"not a sound").unwrap();
    assert!(e.play_music(dir.join("noise.ogg"), 1.0, true).is_err());
    e.play_music(&path, 2.0, true).unwrap();
    assert_eq!(e.sound.music_playing(), Some(path.as_path()));
    e.stop_music(1.0);
    assert_eq!(e.sound.music_playing(), None);
    papinvox_app::audio::drain(&mut e);
    assert!(e.sounds.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A 16-bit WAV file, written by hand.
struct Wav {
    path: PathBuf,
    data: Vec<u8>,
    spec: (u16, u32),
}

fn wav_writer(path: &std::path::Path, channels: u16, rate: u32) -> Wav {
    Wav { path: path.to_path_buf(), data: vec![], spec: (channels, rate) }
}

impl Wav {
    fn write_sample(&mut self, v: i16) -> Result<(), ()> {
        self.data.extend(v.to_le_bytes());
        Ok(())
    }
    fn finalize(self) -> Result<(), ()> {
        let (ch, rate) = self.spec;
        let mut f = b"RIFF".to_vec();
        f.extend((36 + self.data.len() as u32).to_le_bytes());
        f.extend(b"WAVEfmt ");
        f.extend(16u32.to_le_bytes());
        f.extend(1u16.to_le_bytes());
        f.extend(ch.to_le_bytes());
        f.extend(rate.to_le_bytes());
        f.extend((rate * 2 * u32::from(ch)).to_le_bytes());
        f.extend((2 * ch).to_le_bytes());
        f.extend(16u16.to_le_bytes());
        f.extend(b"data");
        f.extend((self.data.len() as u32).to_le_bytes());
        f.extend(&self.data);
        std::fs::write(&self.path, f).map_err(|_| ())
    }
}
