//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }

    /// The mode's name as addrlib writes it, without `ADDR_SW_` (`"?"` for
    /// a number GFX10 has no mode for).
    pub fn name(self) -> &'static str {
        match self.0 {
            0 => "LINEAR",
            1 => "256B_S",
            2 => "256B_D",
            5 => "4KB_S",
            6 => "4KB_D",
            9 => "64KB_S",
            10 => "64KB_D",
            17 => "64KB_S_T",
            18 => "64KB_D_T",
            21 => "4KB_S_X",
            22 => "4KB_D_X",
            23 => "4KB_R_X",
            24 => "64KB_Z_X",
            25 => "64KB_S_X",
            26 => "64KB_D_X",
            27 => "64KB_R_X",
            _ => "?",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// `log2(block[i])` cached for shift/mask coordinate math.
    block_log2: [u8; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Precomputed block-local byte offsets and strip plan; `None` for linear
    /// and unsupported modes.
    table: Option<TableRef>,
    /// The XOR mode's address bits, set by [`Layout::configure_xor`].
    xor: Option<&'static XorPattern>,
}

/// Coalesced multi-row strip geometry inside a macro-tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripKind {
    /// 4 consecutive rows × 16 bytes form one contiguous 64-byte cache line
    /// (all 5 thin Standard `_S` element sizes, plus 2B and 4B Display `_D`).
    Rows4x16,
    /// 2 consecutive rows × 32 bytes form one contiguous 64-byte cache line
    /// (16B Display `_D`).
    Rows2x32,
    /// 2 consecutive rows × 16 bytes form one contiguous 32-byte chunk
    /// (8B Display `_D`).
    Rows2x16,
    /// One row at a time in `run_bytes` chunks.
    SingleRow,
}

/// Precomputed per-axis byte offsets and macro-tile copy plan for one
/// `(kind, element_log2, block_log2)` combination.
struct SwizzleTable {
    /// Byte offsets inside a block for coordinates along X, Y, and Z.
    axes: [Box<[u32]>; 3],
    /// Contiguous X run length in bytes (`4`, `8`, `16`, or `32`).
    run_bytes: usize,
    /// Elements per contiguous X run.
    run_elems: usize,
    /// Aligned X run byte offsets inside a macro-tile divided by `run_bytes`.
    col_runs: Box<[u16]>,
    /// Aligned X run byte offsets inside a macro-tile divided by 64 (`Rows4x16`,
    /// `Rows2x32`) or 32 (`Rows2x16`); empty for `SingleRow`.
    col_strips: Box<[u16]>,
    strip: StripKind,
}

#[derive(Clone, Copy)]
struct TableRef(&'static SwizzleTable);

impl PartialEq for TableRef {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for TableRef {}

impl std::fmt::Debug for TableRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwizzleTable")
            .field("run_bytes", &self.0.run_bytes)
            .field("strip", &self.0.strip)
            .finish()
    }
}

impl SwizzleTable {
    fn build(kind: usize, element_log2: u32, block_log2: u32) -> Self {
        let axes =
            pattern(kind, element_log2, block_log2).map(|bits| spread(&bits).into_boxed_slice());
        let elem_bytes = 1usize << element_log2;
        let bw = axes[0].len();
        let bh = axes[1].len();
        let mut run_elems = 1usize;
        while run_elems * 2 <= bw && axes[0][run_elems] as usize == run_elems * elem_bytes {
            run_elems *= 2;
        }
        let mut run_bytes = run_elems * elem_bytes;
        let runs_valid = run_bytes.is_power_of_two()
            && matches!(run_bytes, 4 | 8 | 16 | 32)
            && bw.is_multiple_of(run_elems)
            && (0..bw / run_elems).all(|c| {
                let base = axes[0][c * run_elems];
                (base as usize).is_multiple_of(run_bytes)
                    && (0..run_elems)
                        .all(|k| axes[0][c * run_elems + k] == base + (k * elem_bytes) as u32)
            })
            && axes[1]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes))
            && axes[2]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes));
        if !runs_valid {
            run_elems = 1;
            run_bytes = elem_bytes;
        }
        let col_runs: Box<[u16]> = (0..bw / run_elems)
            .map(|c| (axes[0][c * run_elems] as usize / run_bytes) as u16)
            .collect();

        let matches_strip = |rows: usize, strip_bytes: usize| {
            runs_valid
                && run_bytes * rows == strip_bytes
                && bh >= rows
                && bh.is_multiple_of(rows)
                && axes[0]
                    .iter()
                    .step_by(run_elems)
                    .all(|&o| (o as usize).is_multiple_of(strip_bytes))
                && (0..bh).step_by(rows).all(|y| {
                    let base = axes[1][y];
                    (base as usize).is_multiple_of(strip_bytes)
                        && (1..rows).all(|k| axes[1][y + k] == base + (k * run_bytes) as u32)
                })
        };
        let (strip, strip_div) = if run_bytes == 16 && matches_strip(4, 64) {
            (StripKind::Rows4x16, 64)
        } else if run_bytes == 32 && matches_strip(2, 64) {
            (StripKind::Rows2x32, 64)
        } else if run_bytes == 16 && matches_strip(2, 32) {
            (StripKind::Rows2x16, 32)
        } else {
            (StripKind::SingleRow, 0)
        };
        let col_strips: Box<[u16]> = if strip_div != 0 {
            (0..bw / run_elems)
                .map(|c| (axes[0][c * run_elems] as usize / strip_div) as u16)
                .collect()
        } else {
            Box::from([])
        };
        Self {
            axes,
            run_bytes,
            run_elems,
            col_runs,
            col_strips,
            strip,
        }
    }
}

/// All 3 kinds × 5 element sizes × 3 block sizes (256 B, 4 KiB, 64 KiB).
static SWIZZLE_TABLES: LazyLock<[[[SwizzleTable; 3]; 5]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|kind| {
        std::array::from_fn(|elem_log2| {
            std::array::from_fn(|block_idx| {
                SwizzleTable::build(kind, elem_log2 as u32, 8 + 4 * block_idx as u32)
            })
        })
    })
});

fn swizzle_table(kind: usize, element_log2: u32, block_log2: u32) -> TableRef {
    let block_idx = ((block_log2 - 8) / 4) as usize;
    TableRef(&SWIZZLE_TABLES[kind][element_log2 as usize][block_idx])
}

/// GFX10.3 pipe and packer configurations of the two Series consoles:
/// Series S has 8 pipes and 4 packers, Series X 32 and 8. The XOR modes
/// (`_X`, `_T`) spread a texture over the pipes, so their addresses differ
/// between the two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeConfig {
    Pipes8Packers4,
    Pipes32Packers8,
}

/// One address bit of an XOR mode: the x, y and z (array slice, or depth
/// for 3D) element coordinate bits whose XOR gives it.
type XorBit = [u16; 3];
/// The low 16 address bits of a block (4 KiB modes use 12).
type XorPattern = [XorBit; 16];

/// The XOR mode patterns, by console, mode ([`xor_family`]) and log2 of the
/// element size: addrlib's RB+ single-sample `ADDR_SW_PATINFO` rows for
/// the console's pipes and packers, expanded from `GFX10_SW_PATTERN_NIBBLE01`
/// to `NIBBLE3` (`GetSwizzlePatternFromPatternInfo`; `NIBBLE4` holds bits
/// above 64 KiB, empty for these modes), all from `gfx10SwizzlePattern.h`. Each mode's table is named in its comment.
#[rustfmt::skip]
static XOR_PATTERNS: [[[XorPattern; 5]; 12]; 2] = [
    // Series S: addrlib's "8 pipes (4 PKRs)" rows.
    [
        // 4KB_S_X (GFX10_SW_4K_S_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0002], [0x0010, 0x0008, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0002], [0x0008, 0x0008, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 4KB_D_X (GFX10_SW_4K_D_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0002], [0x0010, 0x0008, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0002], [0x0008, 0x0008, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 64KB_S_T (GFX10_SW_64K_S_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0000], [0x0020, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0000], [0x0020, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0000], [0x0010, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0000], [0x0010, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0000], [0x0008, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_D_T (GFX10_SW_64K_D_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0000], [0x0020, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0000], [0x0020, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0000], [0x0010, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0000], [0x0010, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0000], [0x0008, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_Z_X (GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0040, 0x0000, 0x0000], [0x0200, 0x0040, 0x0000], [0x0080, 0x0100, 0x0000], [0x0100, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0000, 0x0008, 0x0000], [0x0020, 0x0000, 0x0000], [0x0040, 0x0100, 0x0000], [0x0100, 0x0040, 0x0000], [0x0080, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0020, 0x0100, 0x0000], [0x0040, 0x0080, 0x0000], [0x0080, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000], [0x0020, 0x0080, 0x0000], [0x0040, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0080, 0x0000], [0x0040, 0x0008, 0x0000], [0x0020, 0x0040, 0x0000]],
        ],
        // 64KB_S_X (GFX10_SW_64K_S_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0002], [0x0010, 0x0008, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0002], [0x0008, 0x0008, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_D_X (GFX10_SW_64K_D_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0002], [0x0010, 0x0008, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0002], [0x0008, 0x0008, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_R_X (GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0040, 0x0000, 0x0000], [0x0200, 0x0040, 0x0000], [0x0080, 0x0100, 0x0000], [0x0100, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0000, 0x0008, 0x0000], [0x0020, 0x0000, 0x0000], [0x0040, 0x0100, 0x0000], [0x0100, 0x0040, 0x0000], [0x0080, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0020, 0x0100, 0x0000], [0x0040, 0x0080, 0x0000], [0x0080, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000], [0x0020, 0x0080, 0x0000], [0x0040, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0002], [0x0020, 0x0020, 0x0001], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0080, 0x0000], [0x0040, 0x0008, 0x0000], [0x0020, 0x0040, 0x0000]],
        ],
        // 4KB_S3_X (GFX10_SW_4K_S3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0020, 0x0004, 0x0020], [0x0008, 0x0010, 0x0010], [0x0010, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0010, 0x0004, 0x0020], [0x0004, 0x0010, 0x0010], [0x0008, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0004, 0x0010], [0x0004, 0x0010, 0x0008], [0x0008, 0x0008, 0x0004], [0x0000, 0x0008, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0002, 0x0010], [0x0004, 0x0008, 0x0008], [0x0008, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0008, 0x0002, 0x0010], [0x0002, 0x0008, 0x0008], [0x0004, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 64KB_S3_T (GFX10_SW_64K_S3_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0020, 0x0004, 0x0000], [0x0008, 0x0010, 0x0010], [0x0010, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0010], [0x0008, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0004, 0x0000], [0x0004, 0x0010, 0x0008], [0x0008, 0x0008, 0x0004], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0002, 0x0000], [0x0004, 0x0008, 0x0008], [0x0008, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0008, 0x0002, 0x0000], [0x0002, 0x0008, 0x0008], [0x0004, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
        // 64KB_S3_X (GFX10_SW_64K_S3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0020, 0x0004, 0x0020], [0x0008, 0x0010, 0x0010], [0x0010, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0010, 0x0004, 0x0020], [0x0004, 0x0010, 0x0010], [0x0008, 0x0008, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0004, 0x0010], [0x0004, 0x0010, 0x0008], [0x0008, 0x0008, 0x0004], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0002, 0x0010], [0x0004, 0x0008, 0x0008], [0x0008, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0008, 0x0002, 0x0010], [0x0002, 0x0008, 0x0008], [0x0004, 0x0004, 0x0004], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
        // 64KB_D3_X (GFX10_SW_64K_D3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0002], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0000], [0x0020, 0x0020, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0000, 0x0000, 0x0008], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0004], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0000], [0x0020, 0x0024, 0x0000], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0002], [0x0040, 0x0050, 0x0000], [0x0010, 0x0010, 0x0000], [0x0020, 0x0024, 0x0000], [0x0000, 0x0000, 0x0004], [0x0000, 0x0008, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0040, 0x0050, 0x0008], [0x0010, 0x0010, 0x0000], [0x0020, 0x0022, 0x0000], [0x0000, 0x0000, 0x0004], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0040, 0x0050, 0x0008], [0x0010, 0x0012, 0x0000], [0x0022, 0x0020, 0x0000], [0x0000, 0x0000, 0x0004], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
    ],
    // Series X: addrlib's "32 pipes (8 PKRs)" rows.
    [
        // 4KB_S_X (GFX10_SW_4K_S_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0010, 0x0000], [0x0010, 0x0080, 0x0000], [0x0040, 0x0020, 0x0004], [0x0020, 0x0040, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000], [0x0010, 0x0040, 0x0000], [0x0040, 0x0010, 0x0004], [0x0020, 0x0020, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0008, 0x0040, 0x0000], [0x0020, 0x0010, 0x0004], [0x0010, 0x0020, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0040, 0x0004, 0x0000], [0x0008, 0x0020, 0x0000], [0x0020, 0x0008, 0x0004], [0x0010, 0x0010, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0020, 0x0004, 0x0000], [0x0004, 0x0020, 0x0000], [0x0010, 0x0008, 0x0004], [0x0008, 0x0010, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 4KB_D_X (GFX10_SW_4K_D_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0010, 0x0000], [0x0010, 0x0080, 0x0000], [0x0040, 0x0020, 0x0004], [0x0020, 0x0040, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000], [0x0010, 0x0040, 0x0000], [0x0040, 0x0010, 0x0004], [0x0020, 0x0020, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0040, 0x0008, 0x0000], [0x0008, 0x0040, 0x0000], [0x0020, 0x0010, 0x0004], [0x0010, 0x0020, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0040, 0x0004, 0x0000], [0x0008, 0x0020, 0x0000], [0x0020, 0x0008, 0x0004], [0x0010, 0x0010, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0020, 0x0004, 0x0000], [0x0004, 0x0020, 0x0000], [0x0010, 0x0008, 0x0004], [0x0008, 0x0010, 0x0002], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 64KB_S_T (GFX10_SW_64K_S_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0080, 0x0020, 0x0000], [0x0020, 0x0080, 0x0000], [0x0040, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0080, 0x0010, 0x0000], [0x0020, 0x0040, 0x0000], [0x0040, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0000], [0x0020, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0000], [0x0020, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0000], [0x0010, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_D_T (GFX10_SW_64K_D_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0080, 0x0020, 0x0000], [0x0020, 0x0080, 0x0000], [0x0040, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000], [0x0080, 0x0010, 0x0000], [0x0020, 0x0040, 0x0000], [0x0040, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0010, 0x0000], [0x0010, 0x0040, 0x0000], [0x0020, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0040, 0x0008, 0x0000], [0x0010, 0x0020, 0x0000], [0x0020, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0020, 0x0008, 0x0000], [0x0008, 0x0020, 0x0000], [0x0010, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_Z_X (GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0002], [0x0040, 0x0020, 0x0001], [0x0020, 0x0040, 0x0000], [0x0040, 0x0040, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000], [0x0100, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0002], [0x0040, 0x0020, 0x0001], [0x0020, 0x0040, 0x0000], [0x0040, 0x0040, 0x0000], [0x0000, 0x0008, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0002], [0x0040, 0x0020, 0x0001], [0x0020, 0x0040, 0x0000], [0x0040, 0x0040, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0040, 0x0040, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0008, 0x0040, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0040, 0x0008, 0x0000]],
        ],
        // 64KB_S_X (GFX10_SW_64K_S_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0100, 0x0010, 0x0000], [0x0010, 0x0100, 0x0000], [0x0080, 0x0020, 0x0004], [0x0020, 0x0080, 0x0002], [0x0040, 0x0040, 0x0001], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0100, 0x0008, 0x0000], [0x0010, 0x0080, 0x0000], [0x0080, 0x0010, 0x0004], [0x0020, 0x0040, 0x0002], [0x0040, 0x0020, 0x0001], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000], [0x0008, 0x0080, 0x0000], [0x0040, 0x0010, 0x0004], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0080, 0x0004, 0x0000], [0x0008, 0x0040, 0x0000], [0x0040, 0x0008, 0x0004], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0040, 0x0004, 0x0000], [0x0004, 0x0040, 0x0000], [0x0020, 0x0008, 0x0004], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_D_X (GFX10_SW_64K_D_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0100, 0x0010, 0x0000], [0x0010, 0x0100, 0x0000], [0x0080, 0x0020, 0x0004], [0x0020, 0x0080, 0x0002], [0x0040, 0x0040, 0x0001], [0x0040, 0x0000, 0x0000], [0x0000, 0x0080, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0100, 0x0008, 0x0000], [0x0010, 0x0080, 0x0000], [0x0080, 0x0010, 0x0004], [0x0020, 0x0040, 0x0002], [0x0040, 0x0020, 0x0001], [0x0040, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0080, 0x0008, 0x0000], [0x0008, 0x0080, 0x0000], [0x0040, 0x0010, 0x0004], [0x0010, 0x0040, 0x0002], [0x0020, 0x0020, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0040, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0080, 0x0004, 0x0000], [0x0008, 0x0040, 0x0000], [0x0040, 0x0008, 0x0004], [0x0010, 0x0020, 0x0002], [0x0020, 0x0010, 0x0001], [0x0020, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0040, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0040, 0x0004, 0x0000], [0x0004, 0x0040, 0x0000], [0x0020, 0x0008, 0x0004], [0x0008, 0x0020, 0x0002], [0x0010, 0x0010, 0x0001], [0x0010, 0x0000, 0x0000], [0x0000, 0x0020, 0x0000], [0x0020, 0x0000, 0x0000]],
        ],
        // 64KB_R_X (GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0140, 0x0100, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0000, 0x0000], [0x0100, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0140, 0x0100, 0x0000], [0x0000, 0x0008, 0x0000], [0x0000, 0x0040, 0x0000], [0x0080, 0x0080, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0140, 0x0100, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0080, 0x0040, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0140, 0x0100, 0x0000], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0080, 0x0008, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0002, 0x0000], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0004], [0x0040, 0x0020, 0x0002], [0x0020, 0x0040, 0x0001], [0x0108, 0x0100, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0004, 0x0000], [0x0040, 0x0008, 0x0000]],
        ],
        // 4KB_S3_X (GFX10_SW_4K_S3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0040, 0x0004, 0x0040], [0x0008, 0x0020, 0x0020], [0x0020, 0x0010, 0x0008], [0x0010, 0x0008, 0x0010], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0020, 0x0004, 0x0040], [0x0004, 0x0020, 0x0020], [0x0010, 0x0010, 0x0008], [0x0008, 0x0008, 0x0010], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0020, 0x0004, 0x0020], [0x0004, 0x0020, 0x0010], [0x0010, 0x0010, 0x0004], [0x0008, 0x0008, 0x0008], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0020, 0x0002, 0x0020], [0x0004, 0x0010, 0x0010], [0x0010, 0x0008, 0x0004], [0x0008, 0x0004, 0x0008], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0010, 0x0002, 0x0020], [0x0002, 0x0010, 0x0010], [0x0008, 0x0008, 0x0004], [0x0004, 0x0004, 0x0008], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000]],
        ],
        // 64KB_S3_T (GFX10_SW_64K_S3_T_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0000, 0x0004, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0020, 0x0008, 0x0000], [0x0010, 0x0010, 0x0010], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0010, 0x0008, 0x0000], [0x0008, 0x0010, 0x0010], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0004, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0010, 0x0008, 0x0000], [0x0008, 0x0010, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0010, 0x0004, 0x0000], [0x0008, 0x0008, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0008, 0x0004, 0x0000], [0x0004, 0x0008, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
        // 64KB_S3_X (GFX10_SW_64K_S3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0080, 0x0004, 0x0080], [0x0008, 0x0040, 0x0040], [0x0040, 0x0020, 0x0008], [0x0020, 0x0008, 0x0020], [0x0010, 0x0010, 0x0010], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0020, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0040, 0x0004, 0x0080], [0x0004, 0x0040, 0x0040], [0x0020, 0x0020, 0x0008], [0x0010, 0x0008, 0x0020], [0x0008, 0x0010, 0x0010], [0x0000, 0x0000, 0x0010], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0040, 0x0004, 0x0040], [0x0004, 0x0040, 0x0020], [0x0020, 0x0020, 0x0004], [0x0010, 0x0008, 0x0010], [0x0008, 0x0010, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0010, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0040, 0x0002, 0x0040], [0x0004, 0x0020, 0x0020], [0x0020, 0x0010, 0x0004], [0x0010, 0x0004, 0x0010], [0x0008, 0x0008, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0010, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0020, 0x0002, 0x0040], [0x0002, 0x0020, 0x0020], [0x0010, 0x0010, 0x0004], [0x0008, 0x0004, 0x0010], [0x0004, 0x0008, 0x0008], [0x0000, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
        // 64KB_D3_X (GFX10_SW_64K_D3_X_RBPLUS_PATINFO)
        [
            [[0x0001, 0x0000, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0002], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0004], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0000], [0x0040, 0x0024, 0x0000], [0x0020, 0x0040, 0x0000], [0x0080, 0x0000, 0x0008], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010]],
            [[0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0004], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0000], [0x0040, 0x0024, 0x0000], [0x0020, 0x0048, 0x0000], [0x0080, 0x0000, 0x0008], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0010], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0002, 0x0000], [0x0000, 0x0000, 0x0002], [0x0080, 0x0090, 0x0000], [0x0010, 0x0010, 0x0000], [0x0040, 0x0024, 0x0000], [0x0020, 0x0048, 0x0000], [0x0080, 0x0000, 0x0004], [0x0004, 0x0000, 0x0000], [0x0000, 0x0000, 0x0008], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0001], [0x0002, 0x0000, 0x0000], [0x0000, 0x0000, 0x0002], [0x0080, 0x0090, 0x0008], [0x0010, 0x0010, 0x0000], [0x0040, 0x0022, 0x0000], [0x0020, 0x0044, 0x0000], [0x0080, 0x0000, 0x0004], [0x0004, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
            [[0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0000, 0x0000, 0x0000], [0x0001, 0x0000, 0x0000], [0x0000, 0x0000, 0x0001], [0x0000, 0x0001, 0x0000], [0x0000, 0x0000, 0x0002], [0x0080, 0x0090, 0x0008], [0x0010, 0x0012, 0x0000], [0x0042, 0x0020, 0x0000], [0x0020, 0x0044, 0x0000], [0x0080, 0x0000, 0x0004], [0x0004, 0x0000, 0x0000], [0x0000, 0x0008, 0x0000], [0x0008, 0x0000, 0x0000]],
        ],
    ],
];

/// The row of [`XOR_PATTERNS`] for an XOR mode, as addrlib's
/// `GetSwizzlePatternInfo` picks it: thick 3D layouts have their own
/// standard and display patterns; 3D `Z_X` and `R_X` use the 2D ones.
fn xor_family(swizzle: Swizzle, thick: bool) -> Option<usize> {
    Some(match (swizzle.0, thick) {
        (21, false) => 0,
        (22, false) => 1,
        (17, false) => 2,
        (18, false) => 3,
        (24, _) => 4,
        (25, false) => 5,
        (26, false) => 6,
        (27, _) => 7,
        (21, true) => 8,
        (17, true) => 9,
        (25, true) => 10,
        (26, true) => 11,
        _ => return None,
    })
}

/// `ComputeOffsetFromSwizzlePattern`: each address bit is the parity of
/// the coordinate bits its pattern entry names.
fn xor_offset(pattern: &XorPattern, bits: u32, x: u32, y: u32, z: u32) -> u64 {
    pattern[..bits as usize]
        .iter()
        .enumerate()
        .map(|(i, &[px, py, pz])| {
            let parity = (x & u32::from(px)) ^ (y & u32::from(py)) ^ (z & u32::from(pz));
            u64::from(parity.count_ones() & 1) << i
        })
        .sum()
}

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.block == 1
                    && d.dimension == Dimension::Tex2d
                    && d.mips == 1
                    && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || (d.height == 1 && d.block == 1))
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            block_log2: [align.trailing_zeros() as u8, 0, 0],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            table: None,
            xor: None,
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(mips[0].pitch)
                * u64::from(mips[0].rows)
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = [0u64; MAX_MIPS as usize];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes[i as usize] = one * u64::from(block[2]);
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let table = addressable.then(|| {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            swizzle_table(kind, element_log2, block_log2)
        });
        Layout {
            desc: d,
            block,
            block_log2: [
                block[0].trailing_zeros() as u8,
                block[1].trailing_zeros() as u8,
                block[2].trailing_zeros() as u8,
            ],
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            table,
            xor: None,
        }
    }

    /// Enables addressing for an XOR mode (`_X`, `_T`) with the console's
    /// pipe configuration. The addresses are those of a texture whose
    /// title memory starts on a block boundary (no pipe and bank XOR from
    /// the address). Other layouts are left as they are.
    pub fn configure_xor(&mut self, config: PipeConfig) {
        let d = &self.desc;
        if !d.swizzle.xor() || d.samples != 1 {
            return;
        }
        let Some(family) = xor_family(d.swizzle, self.thick) else {
            return;
        };
        let console = match config {
            PipeConfig::Pipes8Packers4 => 0,
            PipeConfig::Pipes32Packers8 => 1,
        };
        let element_log2 = d.element_bytes.trailing_zeros() as usize;
        self.xor = Some(&XOR_PATTERNS[console][family][element_log2]);
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear, the modes without pipe or bank XOR, and the XOR modes once
    /// [`Layout::configure_xor`] has named the console; single-sampled.
    ///
    /// `SW_4KB_R_X` stays unaddressed: GFX10 has no pattern for it.
    ///
    /// shortcut: no addressing for MSAA; titles use it for render targets
    /// and depth, which the host renders.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || self.table.is_some() || self.xor.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            let bz = self.block_log2[2];
            (z >> bz, z & ((1 << bz) - 1))
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        if let Some(pattern) = self.xor {
            return Ok(self.xor_address(pattern, m, x, y, z));
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// `ComputeSurfaceAddrFromCoordMacroTiled` for an XOR mode: the block's
    /// place, then the pattern applied to the whole coordinates (shifted
    /// into the tail for a tail mip), whose bits above the block still
    /// pick the pipe.
    fn xor_address(&self, pattern: &XorPattern, m: &Mip, x: u32, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        let (x, y) = (x + m.tail.map_or(0, |t| t.x), y + m.tail.map_or(0, |t| t.y));
        let (slice, _) = self.split(z);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw) + u64::from(x / bw);
        u64::from(slice) * self.slice_size
            + m.offset
            + (blocks << log2)
            + xor_offset(pattern, log2, x, y, z)
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let axes = &self.table.expect("addressable tiled layout").0.axes;
        let [bw_l2, bh_l2, _] = self.block_log2;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y >> bh_l2) * u64::from(m.pitch >> bw_l2);
        (blocks << log2)
            + u64::from(axes[1][(y & ((1 << bh_l2) - 1)) as usize] | axes[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let axes = &self.table.expect("addressable tiled layout").0.axes;
        let bw_l2 = self.block_log2[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x >> bw_l2) << self.alignment.trailing_zeros())
            + u64::from(axes[0][(x & ((1 << bw_l2) - 1)) as usize])
    }

    /// What a shader needs to detile one subresource exactly as
    /// [`Layout::detile`] does (`victory-gpu`'s card detiling,
    /// `VICTORY_GPU_DETILE`): the same checks, and the numbers its address
    /// arithmetic takes. The pattern tables it reads are
    /// [`Layout::pattern_tables`]. `None` where `detile` would fail, and for
    /// layouts whose offsets do not fit 32 bits (the shader's arithmetic).
    pub fn detile_params(&self, mip: u32, slice: u32) -> Option<DetileParams> {
        let m = self.mips.get(mip as usize)?;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return None;
            }
            0
        } else {
            slice
        };
        if first >= self.slices || !self.addressable() || self.size > u64::from(u32::MAX >> 1) {
            return None;
        }
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        Some(DetileParams {
            linear,
            element_bytes: self.desc.element_bytes,
            width: m.width,
            height: m.height,
            depth: m.depth,
            first,
            slab: if self.thick { self.block[2] } else { 1 },
            slice_size: self.slice_size as u32,
            mip_offset: m.offset as u32,
            pitch: m.pitch,
            block_w: self.block[0],
            block_h: self.block[1],
            block_log2: self.alignment.trailing_zeros(),
            tail_x: m.tail.map_or(0, |t| t.x),
            tail_y: m.tail.map_or(0, |t| t.y),
        })
    }

    /// The byte offsets inside a block of each element coordinate along x,
    /// y and z (block width, height and depth entries; empty for linear).
    pub fn pattern_tables(&self) -> [&[u32]; 3] {
        match self.table {
            Some(t) => [&t.0.axes[0], &t.0.axes[1], &t.0.axes[2]],
            None => [&[], &[], &[]],
        }
    }

    /// Unified 16-bit XOR-parity addressing pattern (`[px, py, pz]` per intra-block
    /// address bit `0..block_log2`) for GPU compute detiling (`vk_gpu_detile`).
    ///
    /// Covers EVERY addressable tiled mode identically:
    /// - XOR modes (`SW_64KB_R_X`, `SW_64KB_S_X`, `SW_64KB_D_X`, `SW_64KB_Z_X`,
    ///   `SW_64KB_S_T`, `SW_64KB_D_T`, `SW_4KB_S_X`, `SW_4KB_D_X`): returns the
    ///   configured console's `XOR_PATTERNS` row directly.
    /// - Non-XOR modes (`SW_64KB_S`, `SW_64KB_D`, `SW_4KB_S`, `SW_4KB_D`,
    ///   `SW_256B_S`, `SW_256B_D`): converts `SWIZZLE_TABLES` bit positions into
    ///   equivalent single-bit parity masks.
    /// - Returns `None` for `LINEAR` or unaddressable layouts.
    pub fn gpu_detile_pattern(&self) -> Option<[[u16; 3]; 16]> {
        if let Some(xor) = self.xor {
            return Some(*xor);
        }
        if self.table.is_none() {
            return None;
        }
        let kind = if self.thick {
            2
        } else {
            usize::from(self.desc.swizzle.display())
        };
        let element_log2 = self.desc.element_bytes.trailing_zeros();
        let block_log2 = self.alignment.trailing_zeros();
        let axes = pattern(kind, element_log2, block_log2);
        let mut out = [[0u16; 3]; 16];
        for (axis, bits) in axes.iter().enumerate() {
            for (coord_bit, &addr_bit) in bits.iter().enumerate() {
                if (addr_bit as usize) < 16 && coord_bit < 16 {
                    out[addr_bit as usize][axis] |= 1u16 << coord_bit;
                }
            }
        }
        Some(out)
    }

    /// The element whose bytes hold byte `offset` of the layout: (mip, x, y,
    /// z), the inverse of [`Layout::offset`] (z is the array slice or the
    /// depth slice). `None` outside the layout, in padding, or where the
    /// layout is not [`Layout::addressable`].
    ///
    /// The slice comes of the slice size and the mip of the mips' ranges;
    /// in a block each address bit is one coordinate's (the modes without
    /// XOR), so the position in the block splits into its x, y and z
    /// patterns. Tail mips, which share one block, are searched. What is
    /// found is checked against [`Layout::offset`].
    pub fn coordinate(&self, offset: u64) -> Option<(u32, u32, u32, u32)> {
        if offset >= self.size || !self.addressable() {
            return None;
        }
        let bpe = u64::from(self.desc.element_bytes);
        let (slice, r) = ((offset / self.slice_size) as u32, offset % self.slice_size);
        let holds = |mip: u32, x: u32, y: u32, z: u32| {
            let at = self.offset(mip, x, y, z).ok()?;
            (at <= offset && offset < at + bpe).then_some((mip, x, y, z))
        };
        let [bw, bh, bd] = self.block;
        let z_of = |z_in: u32| if self.thick { slice * bd + z_in } else { slice };
        for (i, m) in self.mips.iter().enumerate() {
            if m.tail.is_some() {
                continue;
            }
            let i = i as u32;
            if self.desc.swizzle == Swizzle::LINEAR {
                let row = u64::from(m.pitch) * bpe;
                let bytes = row * u64::from(m.rows);
                if (m.offset..m.offset + bytes).contains(&r) {
                    let at = r - m.offset;
                    return holds(i, ((at % row) / bpe) as u32, (at / row) as u32, slice);
                }
                continue;
            }
            let per_row = u64::from(m.pitch / bw);
            let bytes = per_row * u64::from(m.rows / bh) * self.alignment;
            if !(m.offset..m.offset + bytes).contains(&r) {
                continue;
            }
            let at = r - m.offset;
            let block = at >> self.alignment.trailing_zeros();
            let within = (at & (self.alignment - 1)) as u32 & !(self.desc.element_bytes - 1);
            let tables = self.pattern_tables();
            let part = |axis: usize| -> Option<u32> {
                let mask = tables[axis].iter().fold(0, |m, &v| m | v);
                let bits = within & mask;
                tables[axis].iter().position(|&v| v == bits).map(|p| p as u32)
            };
            let (xi, yi, zi) = (part(0)?, part(1)?, part(2).unwrap_or(0));
            let x = (block % per_row) as u32 * bw + xi;
            let y = (block / per_row) as u32 * bh + yi;
            return holds(i, x, y, z_of(zi));
        }
        // The tail: one block at the start of the slice, its mips searched.
        if r >= self.alignment {
            return None;
        }
        let depth = if self.thick { bd } else { 1 };
        for i in self.first_tail_mip..self.mips.len() as u32 {
            let m = &self.mips[i as usize];
            for z_in in 0..depth.min(m.depth.max(1)) {
                for y in 0..m.height {
                    for x in 0..m.width {
                        if let Some(found) = holds(i, x, y, z_of(z_in)) {
                            return Some(found);
                        }
                    }
                }
            }
        }
        None
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true, true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    #[cfg(test)]
    fn detile_single_threaded(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true, false>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false, false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool, const ALLOW_MT: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE { self.bytes_from(mip) } else { self.size };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if let Some(pattern) = self.xor {
            self.walk_xor::<DETILE>(pattern, src, dst, m, first, row_pitch, depth_pitch);
            return Ok(());
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = (base + u64::from(y) * u64::from(m.pitch) * n as u64) as usize;
                    copy_run::<DETILE>(src, dst, tiled_row, linear_row, bytes);
                }
            }
            return Ok(());
        }

        let table = self.table.ok_or(Error::Unsupported)?.0;
        let block_log2 = self.alignment.trailing_zeros();
        let block_bytes = self.alignment as usize;

        if let Some(tail) = m.tail {
            // Mip tails always lie inside a single block of `block_bytes`.
            // The column runs are the same on every row and slice (column bits
            // never overlap the row and depth bits they are or'ed with), so
            // they are found once and equal aligned runs are copied as
            // fixed-size chunks.
            thread_local! {
                static TAIL_RUNS: std::cell::RefCell<Vec<(usize, usize, usize)>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let [tx, ty] = [tail.x as usize, tail.y as usize];
            let w = m.width as usize;
            TAIL_RUNS.with(|runs| {
                let mut runs = runs.borrow_mut();
                runs.clear();
                let mut x = 0;
                while x < w {
                    let o = table.axes[0][tx + x] as usize;
                    let mut k = 1;
                    while x + k < w && table.axes[0][tx + x + k] as usize == o + k * n {
                        k += 1;
                    }
                    runs.push((o, x * n, k * n));
                    x += k;
                }
                // A mip can end partway through the last run. Check the other
                // runs once so each row can copy them as fixed-size chunks.
                let (body, last) = runs.split_at(runs.len().saturating_sub(1));
                let chunk_size = body.first().map(|run| run.2).filter(|&size| {
                    body.iter()
                        .all(|&(offset, _, len)| len == size && offset.is_multiple_of(size))
                });
                for z in 0..depth {
                    let (s, inner) = self.split(first + z);
                    let base = (u64::from(s) * self.slice_size + m.offset) as usize;
                    let z_off = table.axes[2][inner as usize] as usize;
                    let linear_z = z as usize * depth_pitch;
                    for y in 0..m.height as usize {
                        let tiled_row = base + ((table.axes[1][ty + y] as usize) | z_off);
                        let linear_row = linear_z + y * row_pitch;
                        match chunk_size {
                            Some(8) if tiled_row.is_multiple_of(8) => {
                                copy_runs::<8, DETILE>(src, dst, body, tiled_row, linear_row)
                            }
                            Some(16) if tiled_row.is_multiple_of(16) => {
                                copy_runs::<16, DETILE>(src, dst, body, tiled_row, linear_row)
                            }
                            Some(32) if tiled_row.is_multiple_of(32) => {
                                copy_runs::<32, DETILE>(src, dst, body, tiled_row, linear_row)
                            }
                            Some(64) if tiled_row.is_multiple_of(64) => {
                                copy_runs::<64, DETILE>(src, dst, body, tiled_row, linear_row)
                            }
                            Some(128) if tiled_row.is_multiple_of(128) => {
                                copy_runs::<128, DETILE>(src, dst, body, tiled_row, linear_row)
                            }
                            _ => copy_runs::<0, DETILE>(src, dst, body, tiled_row, linear_row),
                        }
                        copy_runs::<0, DETILE>(src, dst, last, tiled_row, linear_row);
                    }
                }
            });
            return Ok(());
        }

        // Process one macro-tile at a time so each block stays hot in L1/L2
        // cache, bounds are checked once per block, and adjacent rows sharing
        // a 64-byte cache line are copied together in a single pass.
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let blocks_per_row = (m.pitch >> self.block_log2[0]) as usize;
        let tile_rows = (m.height as usize).div_ceil(bh);
        let tile_cols = (m.width as usize).div_ceil(bw);

        // One row of macro-tiles (`by`) of slice `z`, into or out of `dst`,
        // whose first byte is linear offset `dst_at` (0: all of it).
        let tile_row = |src: &[u8], dst: &mut [u8], dst_at: usize, z: u32, by: usize| {
            let (s, inner) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size + m.offset) as usize;
            let z_off = table.axes[2][inner as usize] as usize;
            let linear_z = z as usize * depth_pitch;
            let y0 = by * bh;
            let tile_h = (m.height as usize - y0).min(bh);
            let tile_row_base = base + ((by * blocks_per_row) << block_log2);
            for bx in 0..tile_cols {
                let x0 = bx * bw;
                let tile_w = (m.width as usize - x0).min(bw);
                let block_start = tile_row_base + (bx << block_log2);
                let lin_base = linear_z + y0 * row_pitch + x0 * n - dst_at;
                let block = BlockCopy {
                    block_start,
                    block_bytes,
                    lin_base,
                    row_pitch,
                    elem_bytes: n,
                    z_off,
                    table,
                };
                copy_block::<DETILE>(src, dst, &block, tile_w, tile_h, block_log2);
            }
        };

        // Multi-threaded row-band detile for large (>= 16 MiB) mips (`#3635`).
        const PARALLEL_MIN_BYTES: usize = 16 << 20;
        let units = depth as usize * tile_rows;
        let unit_at = |u: usize| (u / tile_rows) * depth_pitch + (u % tile_rows) * bh * row_pitch;
        let total = depth as usize * m.height as usize * bytes;
        // The pitch checks above guarantee that consecutive slices do not overlap.
        let wanted = if DETILE && ALLOW_MT && units >= 8 && total >= PARALLEL_MIN_BYTES {
            std::thread::available_parallelism()
                .map_or(1, |p| p.get())
                .min(4)
                .min(total / (2 << 20))
                .min(units)
        } else {
            1
        };
        let helpers = Helpers::take(&DETILE_HELPERS_BUSY, wanted.saturating_sub(1));
        let workers = 1 + helpers.0;
        if workers <= 1 {
            for u in 0..units {
                tile_row(src, dst, 0, (u / tile_rows) as u32, u % tile_rows);
            }
            return Ok(());
        }
        let per_band = units.div_ceil(workers);
        let end = need;
        let tile_row = &tile_row;
        std::thread::scope(|scope| {
            let mut rest = &mut dst[..end];
            let mut at = 0usize;
            let mut u0 = 0usize;
            while u0 < units {
                let u1 = (u0 + per_band).min(units);
                let band_end = if u1 < units { unit_at(u1) } else { end };
                let (band, tail) = std::mem::take(&mut rest).split_at_mut(band_end - at);
                rest = tail;
                let band_start = at;
                at = band_end;
                let mut run = move || {
                    for u in u0..u1 {
                        tile_row(src, band, band_start, (u / tile_rows) as u32, u % tile_rows);
                    }
                };
                if u1 < units {
                    scope.spawn(run);
                } else {
                    run();
                }
                u0 = u1;
            }
        });
        drop(helpers);
        Ok(())
    }

    /// [`Layout::walk`] for an XOR mode: runs of elements whose x bits land
    /// on consecutive address bits, the rest one element at a time.
    #[allow(clippy::too_many_arguments)]
    fn walk_xor<const DETILE: bool>(
        &self,
        pattern: &XorPattern,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        let n = self.desc.element_bytes as usize;
        let element_log2 = n.trailing_zeros();
        let bits = self.alignment.trailing_zeros() as usize;
        // x bit i is plain when it alone gives address bit element_log2 + i
        // and appears in no other address bit.
        let plain = |i: u32| {
            let at = (element_log2 + i) as usize;
            at < bits
                && pattern[..bits].iter().enumerate().all(|(b, &[px, py, pz])| {
                    let mine = (px >> i) & 1 != 0;
                    if b == at {
                        mine && px == 1 << i && py == 0 && pz == 0
                    } else {
                        !mine
                    }
                })
        };
        let run = 1u32 << (0..16).take_while(|&i| plain(i)).count();
        let tail_x = m.tail.map_or(0, |t| t.x);
        for z in 0..m.depth {
            for y in 0..m.height {
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                let mut x = 0;
                while x < m.width {
                    let len = if (x + tail_x).is_multiple_of(run) && x + run <= m.width {
                        run
                    } else {
                        1
                    };
                    let tiled = self.xor_address(pattern, m, x, y, first + z) as usize;
                    let at = linear_row + x as usize * n;
                    copy_run::<DETILE>(src, dst, tiled, at, len as usize * n);
                    x += len;
                }
            }
        }
    }
}

/// One subresource's detiling as a shader does it ([`Layout::detile_params`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetileParams {
    pub linear: bool,
    pub element_bytes: u32,
    /// The subresource in elements.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The array slice (0 for 3D).
    pub first: u32,
    /// Depth slices a slice of the layout holds (thick 3D: the block's
    /// depth; else 1).
    pub slab: u32,
    pub slice_size: u32,
    pub mip_offset: u32,
    /// The mip's padded width in elements.
    pub pitch: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_log2: u32,
    pub tail_x: u32,
    pub tail_y: u32,
}

impl DetileParams {
    /// The tiled byte offset of element (`x`, `y`, `z`) of the subresource,
    /// by the arithmetic the shader does, with the tables of
    /// [`Layout::pattern_tables`].
    pub fn address(&self, tables: [&[u32]; 3], x: u32, y: u32, z: u32) -> u64 {
        let z = self.first + z;
        let (slice, inner) = (z / self.slab, z % self.slab);
        let base = u64::from(slice) * u64::from(self.slice_size) + u64::from(self.mip_offset);
        let n = u64::from(self.element_bytes);
        if self.linear {
            return base + (u64::from(y) * u64::from(self.pitch) + u64::from(x)) * n;
        }
        let (x, y) = (x + self.tail_x, y + self.tail_y);
        let row = (u64::from(y / self.block_h) * u64::from(self.pitch / self.block_w)) << self.block_log2;
        let column = u64::from(x / self.block_w) << self.block_log2;
        base + row
            + column
            + u64::from(tables[1][(y % self.block_h) as usize] | tables[2][inner as usize])
            + u64::from(tables[0][(x % self.block_w) as usize])
    }
}

/// Process-wide budget of helper threads across concurrent large detiles.
const DETILE_HELPERS: usize = 3;
static DETILE_HELPERS_BUSY: AtomicUsize = AtomicUsize::new(0);

struct Helpers<'a>(usize, &'a AtomicUsize);

impl<'a> Helpers<'a> {
    fn take(busy: &'a AtomicUsize, want: usize) -> Self {
        if want == 0 {
            return Helpers(0, busy);
        }
        let mut now = busy.load(Ordering::Relaxed);
        loop {
            let n = want.min(DETILE_HELPERS.saturating_sub(now));
            if n == 0 {
                return Helpers(0, busy);
            }
            match busy.compare_exchange_weak(now, now + n, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Helpers(n, busy),
                Err(seen) => now = seen,
            }
        }
    }
}

impl Drop for Helpers<'_> {
    fn drop(&mut self) {
        if self.0 > 0 {
            self.1.fetch_sub(self.0, Ordering::AcqRel);
        }
    }
}

struct BlockCopy<'a> {
    block_start: usize,
    block_bytes: usize,
    lin_base: usize,
    row_pitch: usize,
    elem_bytes: usize,
    z_off: usize,
    table: &'a SwizzleTable,
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

/// A row of equal runs is contiguous in linear memory. Treat it as a
/// slice of arrays so only the tiled chunk needs a bounds check per copy.
/// Use the byte ranges for irregular runs and the last run of each row.
fn copy_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
) {
    if N == 0 {
        for &(tiled, linear, len) in runs {
            copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
        }
    } else if DETILE {
        let tiled = src.as_chunks::<N>().0;
        let linear = dst[linear_row..][..runs.len() * N].as_chunks_mut::<N>().0;
        for (out, &(offset, ..)) in linear.iter_mut().zip(runs) {
            *out = tiled[(tiled_row + offset) / N];
        }
    } else {
        let tiled = dst.as_chunks_mut::<N>().0;
        let linear = src[linear_row..][..runs.len() * N].as_chunks::<N>().0;
        for (input, &(offset, ..)) in linear.iter().zip(runs) {
            tiled[(tiled_row + offset) / N] = *input;
        }
    }
}

fn copy_block<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_w: usize,
    tile_h: usize,
    block_log2: u32,
) {
    let table = block.table;
    let full_cols = tile_w / table.run_elems;
    let rem_start = full_cols * table.run_elems;
    let mut ly = 0usize;

    if full_cols > 0 {
        let col_strips = &table.col_strips[..full_cols.min(table.col_strips.len())];
        let strip_ok = !col_strips.is_empty()
            && match table.strip {
                StripKind::Rows4x16 | StripKind::Rows2x32 => block.z_off.is_multiple_of(64),
                StripKind::Rows2x16 => block.z_off.is_multiple_of(32),
                StripKind::SingleRow => false,
            };
        if strip_ok {
            ly = match block_log2 {
                16 => copy_strips::<1024, 2048, DETILE>(src, dst, block, tile_h, col_strips),
                12 => copy_strips::<64, 128, DETILE>(src, dst, block, tile_h, col_strips),
                8 => copy_strips::<4, 8, DETILE>(src, dst, block, tile_h, col_strips),
                _ => 0,
            };
        }

        // Remaining rows (bottom edge or SingleRow patterns) in `run_bytes` chunks.
        let col_runs = &table.col_runs[..full_cols];
        let row_bytes = full_cols * table.run_bytes;
        while ly < tile_h {
            let yz = (table.axes[1][ly] as usize) | block.z_off;
            let lin_row = block.lin_base + ly * block.row_pitch;
            match table.run_bytes {
                32 => copy_row_runs::<32, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 5,
                    lin_row,
                    row_bytes,
                ),
                16 => copy_row_runs::<16, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 4,
                    lin_row,
                    row_bytes,
                ),
                8 => copy_row_runs::<8, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 3,
                    lin_row,
                    row_bytes,
                ),
                4 => copy_row_runs::<4, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 2,
                    lin_row,
                    row_bytes,
                ),
                // `swizzle_tables_select_coalesced_strips_for_all_thin_patterns`
                // checks every table a layout can select.
                other => unreachable!("run_bytes {other} is not 4, 8, 16 or 32"),
            }
            ly += 1;
        }
    }

    // Trailing partial-run elements on the rightmost column of an unaligned width.
    if rem_start < tile_w {
        for y in 0..tile_h {
            let yz = (table.axes[1][y] as usize) | block.z_off;
            let lin_row = block.lin_base + y * block.row_pitch;
            for x in rem_start..tile_w {
                let off = block.block_start + ((table.axes[0][x] as usize) | yz);
                copy_run::<DETILE>(
                    src,
                    dst,
                    off,
                    lin_row + x * block.elem_bytes,
                    block.elem_bytes,
                );
            }
        }
    }
}

fn copy_strips<const LINES64: usize, const CHUNKS32: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_h: usize,
    col_strips: &[u16],
) -> usize {
    let table = block.table;
    let block_end = block.block_start + block.block_bytes;
    let mut ly = 0;
    match table.strip {
        StripKind::Rows4x16 => {
            let end = tile_h & !3;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            }
        }
        StripKind::Rows2x32 => {
            let end = tile_h & !1;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::Rows2x16 => {
            let end = tile_h & !1;
            if DETILE {
                let tile32 = src[block.block_start..block_end].as_chunks::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    detile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile32 = dst[block.block_start..block_end].as_chunks_mut::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    tile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::SingleRow => {}
    }
    ly
}

#[inline(always)]
fn detile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &[[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let (row0, rest) = dst.split_at_mut(row_pitch);
    let (row1, rest) = rest.split_at_mut(row_pitch);
    let (row2, row3) = rest.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<16>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<16>().0;
    let d2 = row2[..strip_bytes].as_chunks_mut::<16>().0;
    let d3 = row3[..strip_bytes].as_chunks_mut::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(d0.len() == n && d1.len() == n && d2.len() == n && d3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks::<16>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
        d2[i] = chunks[2];
        d3[i] = chunks[3];
    }
}

#[inline(always)]
fn tile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &mut [[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let s0 = src[..strip_bytes].as_chunks::<16>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s2 = src[2 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s3 = src[3 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(s0.len() == n && s1.len() == n && s2.len() == n && s3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks_mut::<16>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
        chunks[2] = s2[i];
        chunks[3] = s3[i];
    }
}

#[inline(always)]
fn detile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &[[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let (row0, row1) = dst.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<RUN>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && d0.len() == n && d1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks::<RUN>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
    }
}

#[inline(always)]
fn tile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &mut [[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let s0 = src[..strip_bytes].as_chunks::<RUN>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && s0.len() == n && s1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks_mut::<RUN>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
    }
}

#[inline]
fn copy_row_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    col_runs: &[u16],
    yz_run: usize,
    lin_row: usize,
    row_bytes: usize,
) {
    let block_end = block.block_start + block.block_bytes;
    if DETILE {
        let tiled = src[block.block_start..block_end].as_chunks::<N>().0;
        let mask = tiled.len() - 1;
        let linear = dst[lin_row..][..row_bytes].as_chunks_mut::<N>().0;
        for (out, &col) in linear.iter_mut().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            *out = tiled[idx & mask];
        }
    } else {
        let tiled = dst[block.block_start..block_end].as_chunks_mut::<N>().0;
        let mask = tiled.len() - 1;
        let linear = src[lin_row..][..row_bytes].as_chunks::<N>().0;
        for (input, &col) in linear.iter().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            tiled[idx & mask] = *input;
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 | 190 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET` (`XG12_RESOURCE_MISC_ALLOW_RENDER_TARGET`).
pub const ALLOW_RENDER_TARGET: u32 = 1;
/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL` (`XG12_RESOURCE_MISC_ALLOW_DEPTH_STENCIL`).
pub const ALLOW_DEPTH_STENCIL: u32 = 2;

/// `XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE`: 64 KiB tiles in a swizzle of
/// the driver's choosing, how a reserved (tiled) resource is described
/// (`XGSuggestSwizzleMode`).
pub const LAYOUT_64KB_UNDEFINED: u32 = 2;
/// `XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE`: 64 KiB tiles in the standard
/// swizzle.
pub const LAYOUT_64KB_STANDARD: u32 = 3;

/// The swizzle mode of a D3D12-style description (`XG_RESOURCE_DESC`): its
/// layout field (`XG_TEXTURE_LAYOUT`) and flags. One rule for the console's
/// layout library (`victory-hle`'s `xg`) and the device, which must agree on
/// every texture's size and placement.
///
/// - 0, the library's pick: linear for 1D, the XOR modes for depth and
///   render targets, else 4 KiB standard. shortcut: the rule of the
///   library's older optimal-mode function; the driver's own choice for
///   large textures is not known.
/// - 1: row major (linear).
/// - 2 and 3, 64 KiB tiles: `SW_64KB_S`, the standard swizzle (`S`) in
///   64 KiB blocks without pipe or bank XOR, so a tile's bytes do not depend
///   on where it is mapped. For 3 this is what the layout names; 2 leaves
///   the swizzle to the driver, and titles reach those bytes only through
///   the library (copies, offsets), which uses the same mode. Not for 1D
///   textures, and not for depth and stencil, whose 64 KiB modes here are
///   XOR modes (`None`).
/// - `0x100 | mode`: that mode.
pub fn layout_swizzle(dimension: Dimension, layout: u32, flags: u32) -> Option<Swizzle> {
    Some(match layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if flags & ALLOW_DEPTH_STENCIL != 0 => Swizzle::SW_64KB_Z_X,
        0 if flags & ALLOW_RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        LAYOUT_64KB_UNDEFINED | LAYOUT_64KB_STANDARD
            if dimension != Dimension::Tex1d && flags & ALLOW_DEPTH_STENCIL == 0 =>
        {
            Swizzle::SW_64KB_S
        }
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every XOR mode, on both consoles: elements tiled by `tile` sit where
    /// `offset` says, and `detile` gives the rows back, for arrays, thick
    /// and thin 3D textures, mip tails, and 1- to 16-byte elements.
    #[test]
    fn xor_modes_tile_where_offset_points() {
        let cases = [
            (Dimension::Tex2d, 300u32, 200u32, 3u32, 0u32, 4u32, Swizzle::SW_64KB_R_X),
            (Dimension::Tex2d, 70, 50, 2, 0, 16, Swizzle::SW_4KB_D_X),
            (Dimension::Tex2d, 129, 65, 1, 0, 2, Swizzle::SW_64KB_Z_X),
            (Dimension::Tex2d, 40, 300, 5, 3, 8, Swizzle::SW_64KB_S_X),
            (Dimension::Tex2d, 96, 96, 1, 0, 1, Swizzle::SW_64KB_D_X),
            (Dimension::Tex2d, 64, 64, 2, 0, 4, Swizzle::SW_64KB_S_T),
            (Dimension::Tex2d, 64, 64, 1, 0, 4, Swizzle::SW_64KB_D_T),
            (Dimension::Tex2d, 33, 17, 4, 0, 4, Swizzle::SW_4KB_S_X),
            (Dimension::Tex3d, 64, 32, 16, 0, 8, Swizzle::SW_64KB_S_X),
            (Dimension::Tex3d, 20, 20, 20, 0, 4, Swizzle::SW_4KB_S_X),
            (Dimension::Tex3d, 32, 32, 8, 0, 4, Swizzle::SW_64KB_D_X),
            (Dimension::Tex3d, 50, 30, 6, 0, 4, Swizzle::SW_64KB_R_X),
            (Dimension::Tex3d, 40, 24, 12, 0, 2, Swizzle::SW_64KB_S_T),
        ];
        for config in [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8] {
            for (dimension, width, height, depth, mips, bytes, swizzle) in cases {
                let mips = match mips {
                    0 => {
                        let deep = if dimension == Dimension::Tex3d { depth } else { 1 };
                        32 - width.max(height).max(deep).leading_zeros()
                    }
                    n => n,
                };
                let desc = Desc {
                    dimension,
                    width,
                    height,
                    depth,
                    mips,
                    element_bytes: bytes,
                    block: 1,
                    samples: 1,
                    swizzle,
                };
                let mut layout = Layout::new(&desc).unwrap();
                assert!(!layout.addressable());
                layout.configure_xor(config);
                assert!(layout.addressable(), "{desc:?}");
                let n = bytes as usize;
                let mut tiled = vec![0u8; layout.size as usize];
                let slices = if dimension == Dimension::Tex3d { 1 } else { depth };
                let value = |mip: u32, x: u32, y: u32, z: u32| {
                    let i = u64::from(mip) << 48
                        | u64::from(z) << 32
                        | u64::from(y) << 16
                        | u64::from(x);
                    let mut v = [0u8; 16];
                    v[..8].copy_from_slice(&i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
                    v[8..].copy_from_slice(&(!i).wrapping_mul(0xc2b2_ae3d_27d4_eb4f).to_le_bytes());
                    v
                };
                for mip in 0..mips {
                    let m = layout.mips[mip as usize];
                    let (row, rows) = (m.width as usize * n, m.height as usize);
                    for slice in 0..slices {
                        let mut linear = vec![0u8; row * rows * m.depth as usize];
                        for z in 0..m.depth {
                            for y in 0..m.height {
                                for x in 0..m.width {
                                    let at =
                                        (z as usize * rows + y as usize) * row + x as usize * n;
                                    let v = value(mip, x, y, slice + z);
                                    linear[at..at + n].copy_from_slice(&v[..n]);
                                }
                            }
                        }
                        layout.tile(&mut tiled, mip, slice, &linear, row, row * rows).unwrap();
                        let mut back = vec![0u8; linear.len()];
                        layout.detile(&tiled, mip, slice, &mut back, row, row * rows).unwrap();
                        assert_eq!(back, linear, "{desc:?} mip {mip} slice {slice}");
                    }
                }
                for mip in 0..mips {
                    let m = &layout.mips[mip as usize];
                    let zs = if dimension == Dimension::Tex3d { m.depth } else { depth };
                    for z in 0..zs {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let at = layout.offset(mip, x, y, z).unwrap() as usize;
                                assert_eq!(
                                    tiled[at..at + n],
                                    value(mip, x, y, z)[..n],
                                    "{config:?} {desc:?} mip {mip} ({x}, {y}, {z})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn render_xor_water_matches_both_consoles_with_padded_rows() {
        // Golden FNV-1a digests of every tiled byte from XCL 85e3826's
        // independent GFX10 tiler. Each texel stores its own linear index.
        let desc = Desc { dimension: Dimension::Tex2d, width: 256, height: 256,
            depth: 1, mips: 1, element_bytes: 4, block: 1, samples: 1,
            swizzle: Swizzle::SW_64KB_R_X };
        let pitch = 1040;
        let mut linear = vec![0xfe; 255 * pitch + 1024];
        for y in 0..256usize {
            for x in 0..256usize {
                let at = y * pitch + 4 * x;
                linear[at..at + 4].copy_from_slice(&((y * 256 + x) as u32).to_le_bytes());
            }
        }
        for (cfg, expected) in [(PipeConfig::Pipes8Packers4, 0xc0e94c4e1b16af25),
            (PipeConfig::Pipes32Packers8, 0x49527ce701b6e325)] {
            let mut layout = Layout::new(&desc).unwrap();
            assert!(!layout.addressable());
            layout.configure_xor(cfg);
            let mut tiled = vec![0xbc; layout.size as usize];
            layout.tile(&mut tiled, 0, 0, &linear, pitch, 256 * pitch).unwrap();
            let digest = tiled.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
            assert_eq!(digest, expected);
            for y in 0..256u32 {
                for x in 0..256u32 {
                    let at = layout.offset(0, x, y, 0).unwrap() as usize;
                    assert_eq!(&tiled[at..at + 4], &(y * 256 + x).to_le_bytes());
                }
            }
            let mut round_trip = vec![0xfe; linear.len()];
            layout.detile(&tiled, 0, 0, &mut round_trip, pitch, 256 * pitch).unwrap();
            assert_eq!(round_trip, linear);
        }
    }

    #[test]
    fn layout_fields_name_their_modes() {
        let s = |d, l, f| layout_swizzle(d, l, f);
        assert_eq!(s(Dimension::Tex2d, 0, 0), Some(Swizzle::SW_4KB_S));
        assert_eq!(s(Dimension::Tex2d, 0, ALLOW_RENDER_TARGET), Some(Swizzle::SW_64KB_R_X));
        assert_eq!(s(Dimension::Tex2d, 0, ALLOW_DEPTH_STENCIL), Some(Swizzle::SW_64KB_Z_X));
        assert_eq!(s(Dimension::Tex1d, 0, 0), Some(Swizzle::LINEAR));
        assert_eq!(s(Dimension::Tex2d, 1, 0), Some(Swizzle::LINEAR));
        for layout in [LAYOUT_64KB_UNDEFINED, LAYOUT_64KB_STANDARD] {
            assert_eq!(s(Dimension::Tex2d, layout, 0), Some(Swizzle::SW_64KB_S));
            assert_eq!(s(Dimension::Tex3d, layout, ALLOW_RENDER_TARGET), Some(Swizzle::SW_64KB_S));
            assert_eq!(s(Dimension::Tex2d, layout, ALLOW_DEPTH_STENCIL), None);
            assert_eq!(s(Dimension::Tex1d, layout, 0), None);
        }
        assert_eq!(s(Dimension::Tex2d, 0x11a, 0), Some(Swizzle::SW_64KB_D_X));
        assert_eq!(s(Dimension::Tex2d, 4, 0), None);
    }

    /// Every byte of every element maps back to that element, in layouts of
    /// each kind; what no element covers (padding) maps to nothing. Tail
    /// elements are all looked at where the tail block is small (4 KiB).
    #[test]
    fn coordinates_invert_offsets() {
        let three_d = |w, h, d, mips, bpe, swizzle| Desc { dimension: Dimension::Tex3d, depth: d, ..desc(w, h, mips, bpe, swizzle) };
        let layouts = [
            (desc(64, 48, 4, 4, Swizzle::LINEAR), true),
            (desc(128, 128, 8, 4, Swizzle::SW_4KB_S), true),
            (desc(100, 60, 7, 8, Swizzle::SW_4KB_D), true),
            (Desc { depth: 3, ..desc(64, 64, 7, 4, Swizzle::SW_4KB_S) }, true),
            (desc(256, 256, 9, 2, Swizzle::SW_64KB_S), false),
            (three_d(32, 32, 16, 6, 4, Swizzle::SW_64KB_S), false),
            (three_d(16, 16, 8, 1, 4, Swizzle::LINEAR), true),
        ];
        for (d, whole_tail) in layouts {
            let l = Layout::new(&d).unwrap();
            let bpe = d.element_bytes;
            let mut covered = std::collections::HashSet::new();
            for (mip, m) in l.mips.iter().enumerate() {
                let mip = mip as u32;
                let depth = if d.dimension == Dimension::Tex3d { m.depth } else { d.depth };
                if m.tail.is_some() && !whole_tail {
                    // One element of each tail mip.
                    let at = l.offset(mip, 0, 0, 0).unwrap();
                    assert_eq!(l.coordinate(at), Some((mip, 0, 0, 0)), "{d:?} tail mip {mip}");
                    continue;
                }
                for z in 0..depth {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let at = l.offset(mip, x, y, z).unwrap();
                            for byte in [at, at + u64::from(bpe) - 1] {
                                assert_eq!(l.coordinate(byte), Some((mip, x, y, z)), "{d:?} byte {byte}");
                            }
                            covered.insert(at / u64::from(bpe));
                        }
                    }
                }
            }
            if whole_tail {
                for element in 0..l.size / u64::from(bpe) {
                    let found = l.coordinate(element * u64::from(bpe));
                    assert_eq!(found.is_some(), covered.contains(&element), "{d:?} element {element}: {found:?}");
                }
            }
            assert_eq!(l.coordinate(l.size), None);
        }
        // Not addressable: an XOR mode.
        let xor = Layout::new(&desc(256, 256, 1, 4, Swizzle::SW_64KB_R_X)).unwrap();
        assert_eq!(xor.coordinate(0), None);
    }

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn linear_mips_keep_smallest_first_offsets() {
        let l = Layout::new(&desc(257, 3, 5, 4, Swizzle::LINEAR)).unwrap();
        let footprints: Vec<_> = l.mips.iter().map(|m| (m.pitch, m.rows, m.offset)).collect();
        assert_eq!(
            footprints,
            [
                (320, 3, 2560),
                (192, 2, 1024),
                (128, 1, 512),
                (64, 1, 256),
                (64, 1, 0)
            ]
        );
        assert_eq!((l.first_tail_mip, l.size, l.alignment), (5, 6400, 256));
    }

    #[test]
    fn tiled_standard_mips_fill_the_validated_limit() {
        // Microtiles have no mip tail, so all sixteen scratch slots are used.
        let d = desc(MAX_EXTENT, 1, MAX_MIPS, 4, Swizzle::SW_256B_S);
        let l = Layout::new(&d).unwrap();
        let offsets: Vec<_> = l.mips.iter().map(|m| m.offset).collect();
        assert_eq!(
            offsets,
            [
                525_056, 262_912, 131_840, 66_304, 33_536, 17_152, 8_960, 4_864, 2_816, 1_792,
                1_280, 1_024, 768, 512, 256, 0,
            ]
        );
        assert_eq!(
            (l.first_tail_mip, l.size, l.alignment),
            (MAX_MIPS, 1_049_344, 256)
        );
        for mips in [0, MAX_MIPS + 1] {
            assert_eq!(Layout::new(&Desc { mips, ..d }), Err(Error::Invalid));
        }
    }

    #[test]
    fn tiled_tail_only_mips_keep_their_offsets() {
        let l = Layout::new(&desc(4, 4, 2, 4, Swizzle::SW_64KB_S)).unwrap();
        let offsets: Vec<_> = l
            .mips
            .iter()
            .map(|m| (m.offset, m.tail.unwrap().offset))
            .collect();
        assert_eq!(offsets, [(0, 32768), (0, 16384)]);
        assert_eq!((l.first_tail_mip, l.size, l.alignment), (0, 65536, 65536));
    }

    const RGBA8_TEXTURE: TextureDesc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth_or_array: 1,
        mips: 1,
        format: 28, // R8G8B8A8_UNORM
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };

    const RGBA8_1D_TEXTURE: TextureDesc = TextureDesc {
        dimension: Dimension::Tex1d,
        height: 1,
        swizzle: Swizzle::LINEAR,
        ..RGBA8_TEXTURE
    };

    #[test]
    fn bc_1d_formats_are_rejected() {
        for format in (70..=84).chain(94..=99) {
            let desc = TextureDesc {
                format,
                ..RGBA8_1D_TEXTURE
            };
            assert_eq!(Texture::new(&desc), Err(Error::Invalid), "DXGI {format}");
        }
    }

    #[test]
    fn bc_1d_layouts_are_rejected() {
        for (format_name, block_bytes) in [("BC1", 8), ("BC7", 16)] {
            let layout_desc = Desc {
                dimension: Dimension::Tex1d,
                block: 4,
                ..desc(4, 1, 1, block_bytes, Swizzle::LINEAR)
            };
            assert_eq!(
                Layout::new(&layout_desc),
                Err(Error::Invalid),
                "{format_name}"
            );
        }
    }

    #[test]
    fn bc_1d_validation_preserves_uncompressed_layouts() {
        for (format, width, slices, expected_size) in [(28, 4, 1, 256), (61, 257, 2, 1024)] {
            let texture = Texture::new(&TextureDesc {
                format,
                width,
                depth_or_array: slices,
                ..RGBA8_1D_TEXTURE
            })
            .unwrap();
            assert_eq!((texture.size, texture.alignment), (expected_size, 256));
        }
    }

    #[test]
    fn bc_1d_validation_preserves_2d_and_3d_bc_layouts() {
        for format in [71, 98] {
            let two_d = Texture::new(&TextureDesc {
                format,
                ..RGBA8_TEXTURE
            })
            .unwrap();
            let three_d = Texture::new(&TextureDesc {
                format,
                dimension: Dimension::Tex3d,
                depth_or_array: 2,
                swizzle: Swizzle::LINEAR,
                ..RGBA8_TEXTURE
            })
            .unwrap();
            assert_eq!((two_d.size, two_d.alignment), (4096, 4096), "DXGI {format}");
            assert_eq!(
                (three_d.size, three_d.alignment),
                (512, 256),
                "DXGI {format}"
            );
        }
    }

    #[test]
    fn bc_1d_validation_preserves_height_restrictions() {
        for (format, height) in [(28, 0), (28, 2), (71, 2)] {
            let desc = TextureDesc {
                format,
                height,
                ..RGBA8_1D_TEXTURE
            };
            assert_eq!(
                Texture::new(&desc),
                Err(Error::Invalid),
                "DXGI {format}, height {height}"
            );
        }
    }

    #[test]
    fn bc_formats_accept_single_sample_layouts() {
        for format in (70..=84).chain(94..=99) {
            let desc = TextureDesc {
                format,
                ..RGBA8_TEXTURE
            };
            assert!(Texture::new(&desc).is_ok(), "DXGI format {format}");
        }
    }

    #[test]
    fn bc_formats_reject_multisampled_layouts() {
        // DXGI BC1 through BC5, then BC6H and BC7.
        for format in (70..=84).chain(94..=99) {
            for samples in [2, 4, 8] {
                let desc = TextureDesc {
                    format,
                    samples,
                    swizzle: Swizzle::SW_64KB_R_X,
                    ..RGBA8_TEXTURE
                };
                assert_eq!(
                    Texture::new(&desc),
                    Err(Error::Invalid),
                    "DXGI format {format} with {samples} samples"
                );
            }
        }
    }

    #[test]
    fn uncompressed_formats_keep_multisample_layout_rules() {
        let color = TextureDesc {
            samples: 4,
            swizzle: Swizzle::SW_64KB_R_X,
            ..RGBA8_TEXTURE
        };
        assert!(Texture::new(&color).is_ok());

        let packed = TextureDesc {
            format: 24, // R10G10B10A2_UNORM
            ..color
        };
        assert!(Texture::new(&packed).is_ok());

        let depth = TextureDesc {
            format: 40, // D32_FLOAT
            swizzle: Swizzle::SW_64KB_Z_X,
            ..color
        };
        assert!(Texture::new(&depth).is_ok());

        let linear = TextureDesc {
            swizzle: Swizzle::LINEAR,
            ..color
        };
        assert_eq!(Texture::new(&linear), Err(Error::Invalid));
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    #[test]
    fn console_formats_have_layouts() {
        for (dxgi, bytes) in [(189, 4), (190, 1), (191, 4)] {
            assert_eq!(
                format(dxgi),
                Some(Format {
                    bytes,
                    block: 1,
                    stencil: false
                })
            );
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                let tables = l.pattern_tables();
                assert_eq!(tables[0].len() as u32, w);
                assert_eq!(tables[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                assert_eq!(tiled[at..at + n], linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(back[base + plane - 11..base + plane].iter().all(|&b| b == 0xcc));
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for n in [1, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    depth: 2,
                    ..desc(73, 39, 7, n, swizzle)
                })
                .unwrap();
                let n = n as usize;
                let tiled: Vec<_> = (0..l.size)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                let mut retiled = vec![0xbb; tiled.len()];
                let mut expected_tiled = retiled.clone();
                for slice in 0..l.slices {
                    for (mip, m) in l.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 3;
                        // Keep padding between rows, with exactly the active
                        // bytes in the last row.
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut linear = vec![0xcc; len];
                        let mut expected = linear.clone();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let src = l.offset(mip, x, y, slice).unwrap() as usize;
                                let dst = y as usize * pitch + x as usize * n;
                                expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                                expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                            }
                        }
                        l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                            .unwrap();
                        assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                        l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                            .unwrap();
                    }
                }
                assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
                let t1 = first.pattern_tables();
                assert_eq!(t1[0], expected[0].as_slice());
                assert_eq!(t1[1], expected[1].as_slice());
                assert_eq!(t1[2], expected[2].as_slice());
                assert!(std::ptr::eq(first.table.unwrap().0, second.table.unwrap().0));
                assert!(std::ptr::eq(first.table.unwrap().0, first.clone().table.unwrap().0));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
            let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, swizzle) }).unwrap();
            assert_eq!(l.bytes_from(0), l.size);
            let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
            assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
            assert!(needs[3] * 4 < l.size, "{needs:?}");
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
            for mip in 1..9 {
                let m = l.mips[mip as usize];
                let pitch = m.width as usize * 8;
                let read = |tiled: &[u8]| {
                    let mut linear = vec![0; pitch * m.height as usize];
                    l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
                };
                let len = l.bytes_from(mip) as usize;
                assert_eq!(read(&tiled[..len]), read(&tiled));
                assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
            }
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    /// The shader's arithmetic ([`DetileParams::address`]) lands every
    /// element where [`Layout::offset`] does, in every addressable mode,
    /// mip tails, arrays and thick 3D included.
    #[test]
    fn detile_params_address_every_element_as_offset_does() {
        let mut cases = vec![
            Desc { block: 4, ..desc(4096, 4096, 13, 16, Swizzle::SW_64KB_S) },
            Desc { block: 4, ..desc(1000, 600, 10, 8, Swizzle::SW_64KB_D) },
            Desc { block: 4, ..desc(256, 256, 9, 16, Swizzle::SW_4KB_S) },
            desc(300, 200, 9, 4, Swizzle::SW_4KB_D),
            desc(129, 65, 8, 1, Swizzle::SW_64KB_S),
            desc(77, 33, 7, 2, Swizzle::SW_256B_S),
            desc(64, 64, 7, 8, Swizzle::SW_256B_D),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            Desc { depth: 6, ..desc(128, 128, 8, 4, Swizzle::SW_4KB_S) },
            Desc { dimension: Dimension::Tex3d, depth: 16, ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S) },
            Desc { dimension: Dimension::Tex3d, depth: 40, ..desc(33, 20, 6, 2, Swizzle::SW_64KB_S) },
            Desc { dimension: Dimension::Tex3d, depth: 5, ..desc(20, 12, 3, 4, Swizzle::LINEAR) },
        ];
        for e in 0..5 {
            cases.push(desc(97, 61, 7, 1 << e, Swizzle::SW_64KB_S));
        }
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let tables = l.pattern_tables();
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..l.mips.len() as u32 {
                    let p = l.detile_params(mip, slice).unwrap();
                    let step = (p.width / 64).max(1);
                    for z in 0..p.depth {
                        for y in (0..p.height).step_by(step as usize) {
                            for x in 0..p.width {
                                assert_eq!(
                                    p.address(tables, x, y, z),
                                    l.offset(mip, x, y, slice + z).unwrap(),
                                    "{d:?} mip {mip} slice {slice} ({x},{y},{z})"
                                );
                            }
                        }
                    }
                }
            }
        }
        let xor = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_64KB_S_X)).unwrap();
        assert_eq!(xor.detile_params(0, 0), None);
    }

    #[test]
    fn block_log2_matches_block_and_tile_detile_round_trips() {
        for (dim, swizzle, bpe, width, height, depth) in [
            (Dimension::Tex2d, Swizzle::LINEAR, 4, 37, 19, 1),
            (Dimension::Tex2d, Swizzle::SW_64KB_S, 4, 128, 64, 1),
            (Dimension::Tex2d, Swizzle::SW_64KB_D, 16, 64, 32, 1),
            (Dimension::Tex3d, Swizzle::SW_64KB_S, 4, 32, 16, 12),
        ] {
            let layout = Layout::new(&Desc {
                dimension: dim,
                width,
                height,
                depth,
                mips: 2,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle,
            })
            .unwrap();
            for i in 0..3 {
                assert_eq!(1u32 << layout.block_log2[i], layout.block[i]);
            }
            let row_pitch = width as usize * bpe as usize;
            let depth_pitch = row_pitch * height as usize;
            let linear: Vec<u8> = (0..(depth_pitch * depth as usize))
                .map(|i| ((i * 31 + 7) & 0xff) as u8)
                .collect();
            let mut tiled = vec![0u8; layout.size as usize];
            layout
                .tile(&mut tiled, 0, 0, &linear, row_pitch, depth_pitch)
                .unwrap();
            let mut round = vec![0u8; linear.len()];
            layout
                .detile(&tiled, 0, 0, &mut round, row_pitch, depth_pitch)
                .unwrap();
            assert_eq!(round, linear);
        }
    }

    fn desc_full(
        dimension: Dimension,
        [width, height, depth]: [u32; 3],
        mips: u32,
        element_bytes: u32,
        block: u32,
        swizzle: Swizzle,
    ) -> Desc {
        Desc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        }
    }

    fn fill_pattern(buf: &mut [u8], seed: u64) {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        for chunk in buf.chunks_mut(8) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let bytes = x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn verify_layout(d: Desc, extra_row_pad: usize) {
        let layout = Layout::new(&d).expect("valid layout");
        assert!(layout.addressable());
        let mut tiled = vec![0u8; layout.size as usize];
        fill_pattern(&mut tiled, 0x1234_5678);
        let bpe = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            layout.slices
        };

        for mip in 0..d.mips {
            let m = &layout.mips[mip as usize];
            let row_bytes = m.width as usize * bpe;
            let row_pitch = (row_bytes + extra_row_pad).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            let linear_len = depth_pitch * m.depth as usize;
            let mut linear = vec![0xAAu8; linear_len];

            for slice in 0..slices {
                linear.fill(0xAA);
                layout
                    .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
                    .unwrap();
                let mut retiled = vec![0x5Au8; layout.size as usize];
                layout
                    .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
                    .unwrap();

                for z in 0..m.depth {
                    let z_arg = if d.dimension == Dimension::Tex3d {
                        z
                    } else {
                        slice
                    };
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let off = layout.offset(mip, x, y, z_arg).unwrap() as usize;
                            let lin = z as usize * depth_pitch
                                + y as usize * row_pitch
                                + x as usize * bpe;
                            assert_eq!(
                                &linear[lin..lin + bpe],
                                &tiled[off..off + bpe],
                                "detile {d:?} m={mip} ({x},{y},{z})"
                            );
                            assert_eq!(
                                &retiled[off..off + bpe],
                                &tiled[off..off + bpe],
                                "tile {d:?} m={mip} ({x},{y},{z})"
                            );
                        }
                    }
                }

                // Also verify detile on a truncated buffer of exact `bytes_from(mip)` length.
                let min_bytes = layout.bytes_from(mip) as usize;
                if min_bytes < tiled.len() {
                    let mut linear_min = vec![0x55u8; linear_len];
                    layout
                        .detile(
                            &tiled[..min_bytes],
                            mip,
                            slice,
                            &mut linear_min,
                            row_pitch,
                            depth_pitch,
                        )
                        .unwrap();
                    for z in 0..m.depth {
                        for y in 0..m.height {
                            let row = z as usize * depth_pitch + y as usize * row_pitch;
                            assert_eq!(
                                &linear_min[row..row + row_bytes],
                                &linear[row..row + row_bytes]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_across_2d_swizzles_sizes_and_mips() {
        let swizzles = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        // Power-of-two, odd, non-block-aligned, partial/multi macro-tiles, and mip tails.
        let shapes: &[(u32, u32, u32, u32)] = &[
            (1, 1, 1, 1),
            (3, 5, 1, 1),
            (13, 7, 1, 4),
            (65, 67, 1, 7),
            (128, 128, 2, 8),
            (260, 132, 1, 5),
        ];
        for swizzle in swizzles {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                let blk = if bpe >= 8 { 4 } else { 1 };
                for &(w, h, depth, mips) in shapes {
                    verify_layout(
                        desc_full(
                            Dimension::Tex2d,
                            [w * blk, h * blk, depth],
                            mips,
                            bpe,
                            blk,
                            swizzle,
                        ),
                        0,
                    );
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_for_non_minimal_pitch_and_odd_blocks() {
        for swizzle in [
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
        ] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(
                    desc_full(Dimension::Tex2d, [197, 131, 1], 4, bpe, 1, swizzle),
                    512,
                );
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_for_3d_thick_and_1d() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(
                    desc_full(Dimension::Tex3d, [35, 19, 19], 4, bpe, 1, swizzle),
                    0,
                );
            }
        }
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_4KB_S,
            Swizzle::SW_64KB_S,
        ] {
            for &bpe in &[1u32, 4, 16] {
                verify_layout(
                    desc_full(Dimension::Tex1d, [137, 1, 3], 3, bpe, 1, swizzle),
                    0,
                );
            }
        }
    }

    #[test]
    fn detile_and_tile_handle_unaligned_slices_and_tight_pitches() {
        let layout = Layout::new(&desc_full(
            Dimension::Tex2d,
            [133, 71, 1],
            1,
            4,
            1,
            Swizzle::SW_64KB_S,
        ))
        .unwrap();
        let m = &layout.mips[0];
        let row_pitch = m.width as usize * 4 + 3;
        let depth_pitch = row_pitch * m.height as usize;
        let mut tiled_buf = vec![0u8; layout.size as usize + 3];
        fill_pattern(&mut tiled_buf, 0xABCD_EF01);
        let tiled = &tiled_buf[1..1 + layout.size as usize];
        let mut linear_buf = vec![0xEEu8; depth_pitch + 3];
        let linear = &mut linear_buf[1..1 + depth_pitch];
        let mut retiled_buf = vec![0x33u8; layout.size as usize + 3];
        let retiled = &mut retiled_buf[1..1 + layout.size as usize];

        layout
            .detile(tiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        layout
            .tile(retiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        for y in 0..m.height {
            for x in 0..m.width {
                let off = layout.offset(0, x, y, 0).unwrap() as usize;
                let lin = y as usize * row_pitch + x as usize * 4;
                assert_eq!(&linear[lin..lin + 4], &tiled[off..off + 4]);
                assert_eq!(&retiled[off..off + 4], &tiled[off..off + 4]);
            }
        }
    }

    #[test]
    fn swizzle_tables_select_coalesced_strips_for_all_thin_patterns() {
        for block_idx in 0..3 {
            for elem_log2 in 0..5 {
                assert_eq!(
                    SWIZZLE_TABLES[0][elem_log2][block_idx].strip,
                    StripKind::Rows4x16
                );
            }
            assert_eq!(SWIZZLE_TABLES[1][0][block_idx].strip, StripKind::SingleRow);
            assert_eq!(SWIZZLE_TABLES[1][1][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][2][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][3][block_idx].strip, StripKind::Rows2x16);
            assert_eq!(SWIZZLE_TABLES[1][4][block_idx].strip, StripKind::Rows2x32);
        }
        // Every table a layout can select copies whole runs (`copy_block`
        // has no per-element row path); thick ones copy a row at a time.
        // Thick tables exist for 4 KiB and 64 KiB blocks only.
        for (kind, by_element) in SWIZZLE_TABLES.iter().enumerate() {
            for by_block in by_element {
                for (block_idx, table) in by_block.iter().enumerate() {
                    if kind == 2 && block_idx == 0 {
                        continue;
                    }
                    assert!(
                        matches!(table.run_bytes, 4 | 8 | 16 | 32),
                        "kind {kind} block {block_idx}: run_bytes {}",
                        table.run_bytes
                    );
                    if kind == 2 {
                        assert_eq!(table.strip, StripKind::SingleRow, "thick block {block_idx}");
                    }
                }
            }
        }
    }

    /// Reference element-run walk kept as an oracle for the macro-tile copies.
    /// Its offsets come from `pattern` and `spread` directly, not from the
    /// swizzle tables, so a wrong table entry shows up as a difference.
    fn reference_walk<const DETILE: bool>(
        l: &Layout,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = l.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if l.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= l.slices {
            return Err(Error::Invalid);
        }
        if !l.addressable() {
            return Err(Error::Unsupported);
        }
        let n = l.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }
        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE { l.bytes_from(mip) } else { l.size };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if l.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let (s, _) = l.split(first + z);
                let base = u64::from(s) * l.slice_size + m.offset;
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = base + u64::from(y) * u64::from(m.pitch) * n as u64;
                    copy_run::<DETILE>(src, dst, tiled_row as usize, linear_row, bytes);
                }
            }
            return Ok(());
        }
        let kind = if l.thick {
            2
        } else {
            usize::from(l.desc.swizzle.display())
        };
        let block_log2 = l.desc.swizzle.block_log2().expect("tiled swizzle");
        let pattern = pattern(kind, l.desc.element_bytes.trailing_zeros(), block_log2)
            .map(|bits| spread(&bits));
        let log2 = l.alignment.trailing_zeros();
        let [bw_l2, bh_l2, _] = l.block_log2;
        let row = |y: u32, z: u32| {
            let y = y + m.tail.map_or(0, |t| t.y);
            let blocks = u64::from(y >> bh_l2) * u64::from(m.pitch >> bw_l2);
            (blocks << log2)
                + u64::from(pattern[1][(y & ((1 << bh_l2) - 1)) as usize] | pattern[2][z as usize])
        };
        let column = |x: u32| {
            let x = x + m.tail.map_or(0, |t| t.x);
            (u64::from(x >> bw_l2) << log2)
                + u64::from(pattern[0][(x & ((1 << bw_l2) - 1)) as usize])
        };
        let mut runs = Vec::new();
        let mut first_linear = 0;
        let mut first_tiled = column(0) as usize;
        for x in 1..m.width {
            let offset = column(x) as usize;
            let at = x as usize * n;
            if offset != first_tiled + (at - first_linear) {
                runs.push((first_tiled, first_linear, at - first_linear));
                first_tiled = offset;
                first_linear = at;
            }
        }
        runs.push((first_tiled, first_linear, bytes - first_linear));
        for z in 0..depth {
            let (s, inner) = l.split(first + z);
            let base = u64::from(s) * l.slice_size + m.offset;
            for y in 0..m.height {
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                let tiled_row = (base + row(y, inner)) as usize;
                for &(tiled, linear, len) in &runs {
                    copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
                }
            }
        }
        Ok(())
    }

    /// Xorshift64: a seeded, reproducible source of test layouts.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len() as u64) as usize]
        }
    }

    /// Mips in a full chain for the largest side.
    fn full_chain(sides: &[u32]) -> u32 {
        32 - sides.iter().copied().max().unwrap_or(1).leading_zeros()
    }

    /// Any description, valid or not: `Layout::new` sorts them out.
    fn random_desc(rng: &mut Rng) -> Desc {
        let dimension = rng.pick(&[Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d]);
        let width = 1 + rng.below(300) as u32;
        let height = match dimension {
            Dimension::Tex1d => 1,
            _ => 1 + rng.below(300) as u32,
        };
        let depth = match dimension {
            Dimension::Tex3d => 1 + rng.below(40) as u32,
            _ => 1 + rng.below(4) as u32,
        };
        let sides: &[u32] = match dimension {
            Dimension::Tex3d => &[width, height, depth],
            _ => &[width, height],
        };
        let mips = 1 + rng.below(u64::from(full_chain(sides))) as u32;
        let samples = if rng.below(16) == 0 {
            rng.pick(&[2, 4])
        } else {
            1
        };
        Desc {
            samples,
            ..desc_full(
                dimension,
                [width, height, depth],
                mips,
                rng.pick(&[1, 2, 4, 8, 16]),
                rng.pick(&[1, 4]),
                Swizzle(rng.below(30) as u32),
            )
        }
    }

    /// The first byte where two buffers differ, for a readable failure.
    fn assert_same_bytes(got: &[u8], want: &[u8], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if got == want {
            return;
        }
        if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{what}: first difference at byte {at}: got {:#04x}, want {:#04x}",
                got[at], want[at]
            );
        }
    }

    /// Detiles and tiles every mip (and one past the last) of `l` with the
    /// macro-tile walk and the reference, over random pitches, buffer lengths
    /// (exact, one short, whole texture) and slices (one past the last
    /// included), and compares the results and the whole buffers: bytes
    /// outside the subresource and in row padding must stay untouched.
    fn check_against_reference(l: &Layout, rng: &mut Rng) {
        let n = l.desc.element_bytes as usize;
        let slices = if l.desc.dimension == Dimension::Tex3d {
            1
        } else {
            l.slices
        };
        let mut tiled_full = vec![0u8; l.size as usize];
        fill_pattern(&mut tiled_full, rng.next());
        for mip in 0..=l.desc.mips {
            let (width, height, depth) = l
                .mips
                .get(mip as usize)
                .map_or((1, 1, 1), |m| (m.width, m.height, m.depth));
            let bytes = width as usize * n;
            let from = l.bytes_from(mip) as usize;
            for trial in 0..2 {
                let row_pitch = bytes + rng.pick(&[0, 3, 256]);
                let depth_pitch = row_pitch * height as usize + rng.pick(&[0, 5]);
                let need =
                    (depth as usize - 1) * depth_pitch + (height as usize - 1) * row_pitch + bytes;
                // Trial 0 fits; trial 1 may be short or name a missing slice.
                let (linear_len, tiled_len, slice) = if trial == 0 {
                    let slice = rng.below(u64::from(slices)) as u32;
                    (need, rng.pick(&[from, l.size as usize]), slice)
                } else {
                    let slice = rng.below(u64::from(slices) + 1) as u32;
                    let tiled_len = rng.pick(&[from.saturating_sub(1), from, l.size as usize]);
                    (need - rng.pick(&[0, 1]), tiled_len, slice)
                };
                let ctx = format!(
                    "{:?} mip={mip} slice={slice} row_pitch={row_pitch} \
                     depth_pitch={depth_pitch} linear_len={linear_len} tiled_len={tiled_len}",
                    l.desc
                );
                let tiled = &tiled_full[..tiled_len];

                let mut want = vec![0xAAu8; linear_len];
                let mut got = want.clone();
                let want_result =
                    reference_walk::<true>(l, tiled, &mut want, mip, slice, row_pitch, depth_pitch);
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.detile(tiled, mip, slice, &mut got, row_pitch, depth_pitch)
                }))
                .unwrap_or_else(|_| panic!("detile panicked: {ctx}"));
                assert_eq!(got_result, want_result, "detile result: {ctx}");
                assert_same_bytes(&got, &want, &format!("detile bytes: {ctx}"));

                let mut linear = vec![0u8; linear_len];
                fill_pattern(&mut linear, rng.next());
                let mut want = tiled.to_vec();
                let mut got = want.clone();
                let want_result = reference_walk::<false>(
                    l,
                    &linear,
                    &mut want,
                    mip,
                    slice,
                    row_pitch,
                    depth_pitch,
                );
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.tile(&mut got, mip, slice, &linear, row_pitch, depth_pitch)
                }))
                .unwrap_or_else(|_| panic!("tile panicked: {ctx}"));
                assert_eq!(got_result, want_result, "tile result: {ctx}");
                assert_same_bytes(&got, &want, &format!("tile bytes: {ctx}"));
            }
        }
    }

    #[test]
    fn detile_and_tile_match_reference_walk() {
        const SHAPES_2D: [[u32; 2]; 10] = [
            [1, 1],
            [2, 3],
            [15, 17],
            [16, 16],
            [17, 4],
            [255, 257],
            [256, 256],
            [257, 129],
            [1024, 4],
            [4, 1024],
        ];
        const SHAPES_3D: [[u32; 3]; 4] = [[1, 1, 1], [8, 8, 8], [33, 17, 9], [64, 32, 33]];
        let mut rng = Rng(0x1716_5eed_d00d_f00d);
        let check = |d: Desc, rng: &mut Rng| match Layout::new(&d) {
            Ok(l) => {
                check_against_reference(&l, rng);
                1
            }
            Err(_) => 0,
        };
        let mut checked = 0;
        for swizzle in [0, 1, 2, 5, 6, 9, 10].map(Swizzle) {
            for element_bytes in [1, 2, 4, 8, 16] {
                for block in [1, 4] {
                    for [w, h] in SHAPES_2D {
                        for mips in [1, full_chain(&[w, h])] {
                            let d = desc_full(
                                Dimension::Tex2d,
                                [w, h, 1],
                                mips,
                                element_bytes,
                                block,
                                swizzle,
                            );
                            checked += check(d, &mut rng);
                        }
                    }
                    for shape in SHAPES_3D {
                        for mips in [1, full_chain(&shape)] {
                            let d = desc_full(
                                Dimension::Tex3d,
                                shape,
                                mips,
                                element_bytes,
                                block,
                                swizzle,
                            );
                            checked += check(d, &mut rng);
                        }
                    }
                }
            }
        }
        // 7 swizzles x 5 sizes x 2 blocks x 10 shapes x 2 chains, plus the
        // 3D shapes of the 3 swizzles 3D textures can use.
        assert_eq!(checked, 7 * 5 * 2 * 10 * 2 + 3 * 5 * 2 * 4 * 2);
        checked = 0;
        for _ in 0..500 {
            let d = random_desc(&mut rng);
            checked += check(d, &mut rng);
        }
        assert!(
            checked > 100,
            "only {checked} random descriptions were valid"
        );
    }

    fn verify_mt_roundtrip(d: Desc, extra_pitch: usize, ready: &dyn Fn()) {
        let layout = Layout::new(&d).expect("valid layout");
        let m = &layout.mips[0];
        let n = d.element_bytes as usize;
        let row_bytes = m.width as usize * n;
        let row_pitch = row_bytes + extra_pitch;
        let depth_pitch = row_pitch * m.height as usize;

        let mut tiled = vec![0u8; layout.size as usize];
        for (i, b) in tiled.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        let mut linear = vec![0xAAu8; depth_pitch * m.depth as usize];
        ready();
        layout
            .detile(&tiled, 0, 0, &mut linear, row_pitch, depth_pitch)
            .expect("mt detile");

        // Compare against scalar `offset()` sampling and also check full bit-exact
        // round-trip through single-threaded `tile` -> `detile`.
        let step_x = (m.width / 17).max(1);
        let step_y = (m.height / 17).max(1);
        for z in 0..m.depth {
            for y in (0..m.height).step_by(step_y as usize) {
                for x in (0..m.width).step_by(step_x as usize) {
                    let off = layout.offset(0, x, y, z).unwrap() as usize;
                    let lin = z as usize * depth_pitch + y as usize * row_pitch + x as usize * n;
                    assert_eq!(&linear[lin..lin + n], &tiled[off..off + n]);
                }
            }
        }
        // Also verify bit-exact equality against the single-threaded scalar path.
        let mut scalar = vec![0xAAu8; depth_pitch * m.depth as usize];
        layout
            .detile_single_threaded(&tiled, 0, 0, &mut scalar, row_pitch, depth_pitch)
            .expect("scalar detile");
        assert_eq!(linear, scalar);

        let mut retiled = vec![0u8; layout.size as usize];
        layout
            .tile(&mut retiled, 0, 0, &linear, row_pitch, depth_pitch)
            .expect("tile");
        let mut redetiled = vec![0xAAu8; depth_pitch * m.depth as usize];
        layout
            .detile(&retiled, 0, 0, &mut redetiled, row_pitch, depth_pitch)
            .expect("re-detile");
        assert_eq!(redetiled, linear);
    }

    #[test]
    fn detile_of_a_large_mip_bands_its_tile_rows() {
        for (height, extra_pitch) in [(2048, 0), (2048, 64), (2051, 32)] {
            verify_mt_roundtrip(
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 2048,
                    height,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
                extra_pitch,
                &|| {},
            );
        }
    }

    #[test]
    fn detile_of_a_3d_mip_bands_rows_across_its_slices() {
        for extra_pitch in [0, 64] {
            verify_mt_roundtrip(
                Desc {
                    dimension: Dimension::Tex3d,
                    width: 256,
                    height: 256,
                    depth: 64,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
                extra_pitch,
                &|| {},
            );
        }
    }

    #[test]
    fn detile_helpers_are_bounded_across_callers() {
        let busy = AtomicUsize::new(0);
        let a = Helpers::take(&busy, 3);
        assert_eq!(a.0, 3);
        let b = Helpers::take(&busy, 3);
        assert_eq!(b.0, 0);
        drop(a);
        let c = Helpers::take(&busy, 2);
        let d = Helpers::take(&busy, 3);
        assert_eq!((c.0, d.0), (2, 1));
        drop((b, c, d));
        assert_eq!(busy.load(Ordering::SeqCst), 0);

        let peak = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..2000 {
                        let h = Helpers::take(&busy, 3);
                        peak.fetch_max(busy.load(Ordering::SeqCst), Ordering::SeqCst);
                        drop(h);
                    }
                });
            }
        });
        assert!(peak.load(Ordering::SeqCst) <= DETILE_HELPERS);
        assert_eq!(busy.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn large_detiles_at_once_share_the_helpers() {
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for extra_pitch in [0, 64, 0, 64] {
                let start = &start;
                s.spawn(move || {
                    verify_mt_roundtrip(
                        Desc {
                            dimension: Dimension::Tex2d,
                            width: 2048,
                            height: 2048,
                            depth: 1,
                            mips: 1,
                            element_bytes: 4,
                            block: 1,
                            samples: 1,
                            swizzle: Swizzle::SW_64KB_S,
                        },
                        extra_pitch,
                        &|| {
                            start.wait();
                        },
                    );
                });
            }
        });
    }
}
