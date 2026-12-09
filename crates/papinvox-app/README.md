# papinvox-app

Build games on the [PapinVox](https://github.com/ardacbk/PapinVox) voxel
engine. This crate gives a game a window, input (keyboard, mouse, gamepads),
sound, the fixed-step frame loop, built-in walk/fly and dig/build controls,
saves, settings and rebindable keys. A game implements the `Game` trait and
reaches the world, the camera and the player through `Engine`. This is the
crate to depend on for a game.

```rust,no_run
use papinvox_app::prelude::*;

struct MyGame;

impl Game for MyGame {
    fn tick(&mut self, _engine: &mut Engine) {
        // game logic, 60 times a second
    }
}

fn main() -> Result<(), String> {
    run(Config::default(), || GenParams::at_res(papinvox_core::res()), MyGame)
}
```

On Linux the default features need the ALSA and udev headers; build with
`--no-default-features` for no sound and no gamepads. The examples
(`cargo run --release -p papinvox-app --example hello_valley`, `sandbox`,
`glow_hunt`, `caves`, `headless`) and the
[root README](https://github.com/ardacbk/PapinVox#readme) show the rest.
