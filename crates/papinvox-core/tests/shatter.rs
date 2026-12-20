//! How glass breaks. Glass is a registered material and the registry is
//! process-wide, so this has its own binary (the other ways of breaking
//! are tested in `impact`).

#[test]
fn glass_cracks_in_spokes_that_run_far_and_fork() {
    use papinvox_core::glam::{IVec3, Vec3};
    use papinvox_core::impact::{broken_cells, Damage};
    use papinvox_core::material::{fracture, ids::STONE, register, toughness, Fracture, MaterialDef};
    use papinvox_core::world::MaterialId;
    let glass = register(MaterialDef::new("spoke_glass", [0.8, 0.9, 0.9]).glass([0.9; 3], 0.0)).unwrap();
    let key = |c: IVec3| (c.z, c.y, c.x);
    assert_eq!(fracture(glass), Fracture::Shatter);
    let size = IVec3::new(80, 80, 2);
    let centre = Vec3::new(40.0, 40.0, 1.0);
    let (pane, stone) = (Damage::natural(900.0, glass, Vec3::Z), Damage::natural(900.0 * toughness(STONE) / toughness(glass), STONE, Vec3::Z));
    assert!(pane.style == Fracture::Shatter && (pane.crush - stone.crush).abs() < 0.01 && pane.crack > 3.0 * stone.crack, "{pane:?} {stone:?}");
    let d = Damage { crush: 4.0, crack: 38.0, spacing: 6, ..pane };
    let gone = broken_cells(|_| glass, centre, &d, 11, IVec3::ZERO, size - 1);
    assert_eq!(gone, broken_cells(|_| glass, centre, &d, 11, IVec3::ZERO, size - 1));
    assert_ne!(gone, broken_cells(|_| glass, centre, &d, 12, IVec3::ZERO, size - 1));
    // thin lines: little of the pane is lost, though the cracks run far
    let far = gone.iter().map(|c| (c.0.as_vec3() + 0.5 - centre).length()).fold(0.0, f32::max);
    assert!(gone.len() < (size.x * size.y * size.z) as usize / 5, "{} cells lost", gone.len());
    assert!(far > 0.6 * d.crack && far > 5.0 * d.crush, "cracks reach {far} of {}", d.crack);
    // going round the blow at a distance, the cracks are crossed 6 to 9
    // times near it and more often further out, where they have forked
    let crossings = |radius: f32| {
        let on: Vec<bool> = (0..720)
            .map(|i| {
                let p = centre + Vec3::new((i as f32 * 0.5).to_radians().cos(), (i as f32 * 0.5).to_radians().sin(), 0.0) * radius;
                let c = p.floor().as_ivec3();
                gone.binary_search_by_key(&(c.z, c.y, c.x), |g| (g.0.z, g.0.y, g.0.x)).is_ok()
            })
            .collect();
        (0..720).filter(|&i| on[i] && !on[(i + 719) % 720]).count()
    };
    let (near, out) = (crossings(d.crush + 3.0), crossings(d.crack * 0.5));
    assert!((6..=10).contains(&near), "{near} spokes");
    assert!(out > near, "{near} spokes near, {out} further out");
    // and it falls into shards
    let left: Vec<(IVec3, MaterialId)> = (0..size.x * size.y * size.z)
        .map(|i| IVec3::new(i % size.x, (i / size.x) % size.y, i / (size.x * size.y)))
        .filter(|&c| gone.binary_search_by_key(&key(c), |g| key(g.0)).is_err())
        .map(|c| (c, glass))
        .collect();
    let parts = papinvox_core::body::VoxelBody::from_world_cells(1, &left).components();
    assert!(parts.len() >= 6, "{} shards", parts.len());
    println!(
        "glass: crush {:.1}, cracks to {far:.1} of {:.1} cells, {} of {} cells lost, {near} spokes then {out}, {} shards",
        d.crush,
        d.crack,
        gone.len(),
        size.x * size.y * size.z,
        parts.len()
    );
}
