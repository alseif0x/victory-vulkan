// The entries of `by_hash::TABLE`: data only, read by the code there (which says what
// an entry means); scoped per-hash by `victory-gpu/build.rs` + `fingerprint.rs`.
&[
    // CS_AlphTransmissionPrefilterMip: `ds_swizzle` reads v0 (thread index in lanes outside
    // EXEC after the image bounds test at 0xe8); mask inactive lanes to 0 per GFX10 ISA.
    (
        0xcdbe_f7a4_c5a6_bfb2,
        "2da4beb386509b77 CS_AlphTransmissionPrefilterMip",
        Rules {
            swizzle_exec: true,
        },
    ),
]
