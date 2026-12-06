# Changelog

All notable changes to this project are listed here. The project follows
[semantic versioning](https://semver.org) from its first published release;
until then, anything may change between commits.

## Unreleased

### Added

- `voxel-app`: a crate for building games on the engine. It provides a window,
  the fixed-step frame loop, built-in walk/fly and dig/build controls that can
  be switched off, and a `Game` trait with `start`, `tick`, `frame`, `key` and
  `mouse` hooks. `Engine` runs without a window, so game logic can be tested
  headless.
- Examples: `hello_valley` (the generated valley), `sandbox` (a world built in
  code, crates to drop, a column that grows tick by tick) and `headless` (game
  logic without a window).
- `World::with_chunks` and `World::fill_box` for building worlds in code.
- License file (MIT), contributing guide, code of conduct, security policy,
  architecture overview, roadmap, issue and pull request templates.
- CI builds the documentation with warnings as errors and runs the headless
  example.

### Changed

- Messages, errors and material names are in English.
- Leaf masses have lobes and bays instead of being round (generator v6).

## 0.1.0

The engine as developed up to this point: direct voxel ray tracing, packed
brick storage, a generated valley with seven kinds of tree, editing,
structural support, voxel rigid bodies, volumetric water, GPU particles and
grass, deterministic simulation with replays and checkpoints, and a walking
player.
