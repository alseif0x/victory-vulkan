// The entries of `by_hash::STRIPPED_GONE`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    0xe75ab410050ae3e0, // CSVegetationPtFxOBBGpuSpawn
    0x5c6224a6bc3a4066, // CS_AlphaTransmissionDepthTileGenerationMip1
    0x9bdd33d77fb8ca0f, // CS_AlphaTransmissionDepthTileGenerationMip25
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts
    0x058b0f6379a8e312, // CS_ComputeFeedbackList
    0x5b2ce592c3a5dd09, // CS_DensityShadowMapMips
    0xa1f6cdf8874960a9, // CS_DistanceWindowEmissivesCulling
    0xf8f50ab85e7b10bb, // CS_DrawBatch
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder
    0x92c12c7a7d607a9a, // CS_GenBlurArgs
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips
    0x9d1d228b02e56a96, // CS_GenerateRayBinOffsets
    0x2809db6c31de483d, // CS_GenerateRayBinOffsets
    0xdd411d22d78b3625, // CS_GenerateRayBins
    0xbfad8c6743ac5977, // CS_HairTileClassify
    0xe07a678d3f79d4cd, // CS_IrradianceCache_RegisterAllocationRequests
    0xe798cc38df9dabc0, // CS_LightMapPropagate
    0x119ee96f602f1668, // CS_MergeQuads
    0x14264103296aa43a, // CS_Primary_RegisterAllocationRequests
    0x0e90505eff274aa4, // CS_ProjDecalClassify
    0x1f1fbd86759b3da2, // CS_ProjDecalReduceClassification_Scalarized
    0xb96880482a17f632, // CS_ProjDecalReduceClassification_Vectorized
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR
    // Tiled shadow variants (#432 & #2586): the six #432 variants use guarded stripped form
    // directly; the eleven #2586 `Rule::LanePairs` variants stay here as guarded fallback.
    0xf133e35efed2a48a, // CS_ShadowRenderTiledCascadesAlphaCBPPPC
    0x20b78ee12ecdb57d, // CS_ShadowRenderTiledCascadesCBPPPC
    0xce79e9eba7ae0348, // CS_ShadowRenderTiledCascadesPPPC
    0xfa0bd10a35bfef3c, // CS_ShadowRenderTiledMiscAlphaPPPC
    0x922e1d0ee1e19a85, // CS_ShadowRenderTiledCascadesAlphaCB
    0xbe6ce5d849d51127, // CS_ShadowRenderTiledCascadesCB
    0xd7db57731ada919b, // CS_ShadowRenderTiledCascadesAlphaPPPC
    0xab5455fc6abb804f, // CS_ShadowRenderTiledCascadesAlpha
    0x191ecaed66eea3b1, // CS_ShadowRenderTiledCascades
    0x31d703207b51549a, // CS_ShadowRenderTiledMiscAlpha
    0x56f3bf2d9388e5a7, // CS_ShadowRenderTiledMiscCBPPPC
    0x804b342cb4b9d1e9, // CS_ShadowRenderTiledMiscCB
    0xabd7a22106898c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC
    0x1d44a723bdebbf27, // CS_ShadowRenderTiledMiscHairAlpha
    0xb4b0427232707598, // CS_ShadowRenderTiledMiscHairPPPC
    0x240cb516c1af0bc3, // CS_ShadowRenderTiledMiscHair
    0x466ec41d3f9d24c0, // CS_ShadowRenderTiledMiscPPPC
    0x65de113e23fa4fdd, // CS_ShadowRenderTiledMisc
    0x0c028454b58543f0, // CS_ShadowUnifiedClearRaster
    0xa1bf269d5b19f025, // CS_SortRayTiles
    0x5dc3b25986622949, // CS_TV_Tiled
    0x2b17036bf3a1d615, // CS_TileClassificationNeighborhood3x3
    0xf8a6133bfedc5759, // CS_TileClassificationNeighborhoodBoundary
    0xb22a16a178976e1b, // CS_TransposeVecMatMulAlignedOperation
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly
    0x55679a0547649d0b, // CS_Tree_BatchCull
    0x369cbe906ea72764, // CS_Visibility
    0xb8f3f7979d6bbc50, // CS_WriteRasterClassificationResults
    0xc9da71da40af2e28, // ptfx_CS_PreRenderSprite
]
