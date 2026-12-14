// The entries of `by_hash::IDLE_LDS_READS`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    // CS_ScanMip0-3
    0x3c196d81eca7ff15, // CS_ScanMip0
    0xacf14a70f37fb012, // CS_ScanMip1
    0xf79824724d8e2daf, // CS_ScanMip2
    0xf0aa2b1e79275592, // CS_ScanMip3
    // CS_TemporalResolve2_Opaque_FrameStatistics
    0x71883e40620a567a,
    // CS_GenerateShadowMasks* (#1691)
    0x0a5ecfee6b79e13b, // CS_GenerateShadowMasks_HairOnly
    0xbc76c37f9fa3672b, // CS_GenerateShadowMasks
    0x12b0005a30bc18a9, // CS_GenerateShadowMasks_Raytraced
    // CS_Tiling_Generate_Opaque
    0x2cc4c197ee29e291,
    // CS_TraceShadowRays_ScreenSpaceOnlyFullRes (LDS[0] read at 0x6324 under EXEC guard)
    0xeb9a057a81d18c42,
    // CS_DensityShadowMapMips
    0x5b2ce592c3a5dd09,
    // CS_TV_Tiled and TV_Tiled_LocalLights: read of LDS[0]/LDS[1] at 0x4c4/0x4e4 where
    // inactive lanes hold gathered texel bits in v22.
    0x5dc3b25986622949, // CS_TV_Tiled
    0x6f225b641c5b0708, // TV_Tiled_LocalLights
    // Other compute programs with guarded ds_read behind stripped skips / early-outs.
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning
    0x119ee96f602f1668, // CS_MergeQuads
    0x55679a0547649d0b, // CS_Tree_BatchCull
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha
    0xdd411d22d78b3625, // CS_GenerateRayBins
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts
    0xe798cc38df9dabc0, // CS_LightMapPropagate
    0xf8f50ab85e7b10bb, // CS_DrawBatch
    0xcbf9b65f2249ba96, // CS_CullWaterPatchesUsingCalmingInfo (#3531 / #2404)
    0xbad01f53f53248e5, // plane-shot LDS fault (#3531 / #2410)
    0x34992f2b65a789a5, // TemporalResolve1_Alpha (#4059)
    0x67353810417f6c19, // CS_CalcRTClassificationListCounts (#4059)
]
