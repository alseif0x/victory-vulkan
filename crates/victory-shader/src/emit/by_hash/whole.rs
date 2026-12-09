// The entries of `by_hash::WHOLE`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    // CS_ShadowRenderTiledMiscCB (8 x 16 threads: one 16 x 16-pixel tile of checkerboarded
    // local-light shadows per group, two console waves).
    (0x804b342cb4b9d1e9, Rule::LanePairs),
    // Ten more tiled shadow variants of MiscCB's kind (`CS_ShadowRenderTiledMisc*` and
    // `CS_ShadowRenderTiledCascadesAlpha*`, #2586): two or four console waves to a group,
    // no LDS, no `s_barrier`, and no cross-lane value moves. Fixes 16x16 stair-stepped tiled
    // shadow edges on 32-lane NVIDIA. All ten stay in `STRIPPED_GONE`, as MiscCB does.
    (0x65de113e23fa4fdd, Rule::LanePairs), // CS_ShadowRenderTiledMisc
    (0x466ec41d3f9d24c0, Rule::LanePairs), // CS_ShadowRenderTiledMiscPPPC
    (0x56f3bf2d9388e5a7, Rule::LanePairs), // CS_ShadowRenderTiledMiscCBPPPC
    (0x31d703207b51549a, Rule::LanePairs), // CS_ShadowRenderTiledMiscAlpha
    (0x240cb516c1af0bc3, Rule::LanePairs), // CS_ShadowRenderTiledMiscHair
    (0x1d44a723bdebbf27, Rule::LanePairs), // CS_ShadowRenderTiledMiscHairAlpha
    (0xb4b0427232707598, Rule::LanePairs), // CS_ShadowRenderTiledMiscHairPPPC
    (0xabd7a22106898c66, Rule::LanePairs), // CS_ShadowRenderTiledMiscHairAlphaPPPC
    (0xab5455fc6abb804f, Rule::LanePairs), // CS_ShadowRenderTiledCascadesAlpha
    (0xd7db57731ada919b, Rule::LanePairs), // CS_ShadowRenderTiledCascadesAlphaPPPC
    // Tiled cascade shadow variants (`CS_ShadowRenderTiledCascades*` / `MiscAlphaPPPC`).
    (0xf133e35efed2a48a, Rule::LanePairs), // CS_ShadowRenderTiledCascadesAlphaCBPPPC
    (0x20b78ee12ecdb57d, Rule::LanePairs), // CS_ShadowRenderTiledCascadesCBPPPC
    (0xce79e9eba7ae0348, Rule::LanePairs), // CS_ShadowRenderTiledCascadesPPPC
    (0xfa0bd10a35bfef3c, Rule::LanePairs), // CS_ShadowRenderTiledMiscAlphaPPPC
    (0x922e1d0ee1e19a85, Rule::LanePairs), // CS_ShadowRenderTiledCascadesAlphaCB
    (0xbe6ce5d849d51127, Rule::LanePairs), // CS_ShadowRenderTiledCascadesCB

    // CS_GenerateShadowMasks_HairOnly / CS_GenerateShadowMasks / _Raytraced (8 x 8 threads:
    // one 8 x 8-pixel tile per console wave; #1691).
    (0x0a5ecfee6b79e13b, Rule::WaveWide),
    (0xbc76_c37f_9fa3_672b, Rule::WaveWide),
    (0x12b0_005a_30bc_18a9, Rule::WaveWide),

    // ptfx_CS_lightAtlas_Sprite (64 x 1 x 1) and CS_DeferredFallbacksAlpha_SkyProbe (8 x 8 x 1).
    (0x2561_af95_77c4_7289, Rule::WaveWideMade),
    (0xb795_3a05_b189_dfc1, Rule::WaveWideMade),

    // CS_DeferredFallback_Fallback / _BVH / _Voxels (8 x 8 x 1; #1691).
    // Probe-cell word ORs over the whole 8x8 tile with scalar-made first-lane reads.
    (0x40bc_5fd0_52ac_fdf4, Rule::WaveWideMade),
    (0xf8f7_1293_0c60_6707, Rule::WaveWideMade),
    (0x294e_7cdd_91eb_d1f1, Rule::WaveWideMade),

    // CS_Gather / CS_Gather_Reference / CS_ResolveVBuffer_Voxels (8 x 8 x 1; #1691).
    (0xb271_1644_ca55_66cc, Rule::WaveWide),
    (0x0903_8027_4598_5664, Rule::WaveWide),
    (0xa893_b565_f109_94b2, Rule::WaveWide),

    // CS_ClusterLightsWorldSpace and _IntensityBased (4 x 4 x 4; #1691).
    (0xd3e5_b737_ea7c_c150, Rule::WaveWideMade),
    (0x55d2_bce9_1ec9_abcc, Rule::WaveWideMade),

    // CS_IrradianceCache_Shade and _ShadeSecondary (64 x 1 x 1; #1691).
    // Uses `ALIKE` maker-aware widening so `0x9f4` widens and translates cleanly past `0x713c`.
    (0xa53a_7977_fe76_2268, Rule::WaveWide),
    (0xbe14_e72d_8636_2031, Rule::WaveWide),

    // TV_Tiled_LocalLights (8 x 8 x 1).
    (0x6f22_5b64_1c5b_0708, Rule::WaveWide),
]
