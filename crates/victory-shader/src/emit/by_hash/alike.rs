// The entries of `by_hash::ALIKE`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    // CS_IrradianceCache_IntegrateIrradianceSH (64 x 1 x 1, one lane per sample of the probe's
    // 8 x 8 map). Every `v_readfirstlane_b32` reads the probe's own data, the same in every
    // lane: reciprocals of scalars (0xf4-0xfc), records loaded at an index made of scalars
    // (`v_mov_b32 v18, s0` + `buffer_load_format_x` 0x524-0x534; 0x7d8-0x7e8), the probe's
    // position (0x290-0x298), the direction to each neighbour (0x998-0xac0), and the address
    // made of the de-ringing loop's counter v45 (0x2b88, 0x2b8c, 0x2cb0).
    0x0a5d_4f90_47b3_dce4,
    // CS_IrradianceCache_Shade and _ShadeSecondary (`WHOLE`): reciprocals and records of the
    // probe read through `v_readfirstlane_b32` in the first block (Shade 0x128-0x32c), and the
    // scalar branches inside the wave-wide regions (the walks over the ORs' bits) which the
    // wave takes together and around which the halves meet.
    0xa53a_7977_fe76_2268,
    0xbe14_e72d_8636_2031,
]
