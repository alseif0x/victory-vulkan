// The entries of `by_hash::STRIPPED_GONE`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    // CS_Visibility (wave-wide branches; 5 `s_cbranch_execz` branches left out).
    0x369cbe906ea72764, // CS_Visibility
    // CS_TV_Tiled: skip at 0x2da8 in front of v_readfirstlane_b32 and loop 0x2e60-0x2eb4.
    0x5dc3b25986622949, // CS_TV_Tiled
    // Tiled shadow variants (#2586): kept in STRIPPED_GONE so if lane pairs ever refuses one,
    // its stripped form keeps its `s_cbranch_execz` marks.
    0x804b342cb4b9d1e9, // CS_ShadowRenderTiledMiscCB
    0x65de113e23fa4fdd, // CS_ShadowRenderTiledMisc
    0x466ec41d3f9d24c0, // CS_ShadowRenderTiledMiscPPPC
    0x56f3bf2d9388e5a7, // CS_ShadowRenderTiledMiscCBPPPC
    0x31d703207b51549a, // CS_ShadowRenderTiledMiscAlpha
    0x240cb516c1af0bc3, // CS_ShadowRenderTiledMiscHair
    0x1d44a723bdebbf27, // CS_ShadowRenderTiledMiscHairAlpha
    0xb4b0427232707598, // CS_ShadowRenderTiledMiscHairPPPC
    0xabd7a22106898c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC
    0xab5455fc6abb804f, // CS_ShadowRenderTiledCascadesAlpha
    0xd7db57731ada919b, // CS_ShadowRenderTiledCascadesAlphaPPPC
]
