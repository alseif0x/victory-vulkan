//! Milestone M13 hardware integration tests on native Linux Vulkan 1.3/1.4:
//! Verifies [`IndirectClamper`] end-to-end on real GPU hardware across all four
//! indirect command kinds (`Draw`, `Indexed`, `Dispatch`, `Mesh`), `count_bda`
//! active-count bounding, non-tight strides, multi-workgroup dispatches,
//! `barrier_after_clamp` + real `vkCmdDispatchIndirect` execution, and
//! multi-slice 3D texture upload via `VulkanTexture::upload_from_host_region`.

use std::ffi::c_void;

use victory_vulkan::{
    CommandRing, GpuBackend, IndirectClamper, IndirectKind, TextureDesc, TextureKind,
    VulkanBackend, VulkanTexture, vk,
};

struct AlignedHost {
    ptr: *mut c_void,
    len: usize,
}

impl AlignedHost {
    fn new(align: usize, size: usize) -> Self {
        let len = size.next_multiple_of(align.max(4096));
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { libc::posix_memalign(&mut ptr, align, len) }, 0);
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self { ptr, len }
    }

    fn u32_slice_mut(&mut self, byte_offset: usize, words: usize) -> &mut [u32] {
        assert!(byte_offset.is_multiple_of(4));
        assert!(byte_offset + words * 4 <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(byte_offset).cast::<u32>(), words) }
    }

    fn u32_slice(&self, byte_offset: usize, words: usize) -> &[u32] {
        assert!(byte_offset.is_multiple_of(4));
        assert!(byte_offset + words * 4 <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(byte_offset).cast::<u32>(), words) }
    }
}

impl Drop for AlignedHost {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr) };
    }
}

#[test]
fn m13_indirect_clamper_all_kinds_and_bounds() {
    let backend = match VulkanBackend::new(16) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M13 indirect clamper test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");
    let clamper = IndirectClamper::new(dev.clone()).expect("IndirectClamper::new");
    let narrow_clamper =
        IndirectClamper::with_widest_dispatch_x(dev.clone(), 65_535).expect("narrow clamper");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let mut host = AlignedHost::new(align, 64 * 1024);
    let region =
        unsafe { backend.register_host_memory(host.ptr, host.len) }.expect("register_host_memory");
    let base_bda = region.device_address;

    // Layout inside host region:
    let off_draw_src = 0usize; // 7 records * 32 B src stride (arbitrary > 16 B)
    let off_draw_dst = 1024usize; // 7 records * 16 B dst stride
    let off_idx_src = 2048usize; // 6 records * 40 B src stride (arbitrary > 20 B)
    let off_idx_dst = 3072usize; // 6 records * 20 B dst stride
    let off_disp_src = 4096usize; // 11 records * 16 B src stride
    let off_disp_dst = 5120usize; // 11 records * 12 B dst stride
    let off_disp_narrow_dst = 6144usize; // 11 records * 12 B dst stride
    let off_mesh_src = 7168usize; // 5 records * 12 B src stride
    let off_mesh_dst = 8192usize; // 5 records * 12 B dst stride
    let off_mesh_compact_src = 9216usize; // 4 records * 4 B src stride
    let off_mesh_compact_dst = 10240usize; // 4 records * 12 B dst stride

    // 1. DRAW records (src_stride = 32 B = 8 u32s, dst_stride = 16 B = 4 u32s).
    let draw_cases: [[u32; 4]; 7] = [
        [0xFFFF_FFFF, 0xFFFF_FFFF, 7, 9], // unfilled slot -> [0, 0, 7, 9]
        [0, 42, 1, 2],                    // vtx == 0 -> [0, 0, 1, 2]
        [36, 0, 3, 4],                    // inst == 0 -> [0, 0, 3, 4]
        [1 << 23, 1, 11, 22],             // vtx >= 2^23 -> [0, 0, 11, 22]
        [(1 << 23) - 1, 100, 5, 6],       // max_inst = 2^26 / (2^23 - 1) = 8
        [3_000, 4, 10, 20],               // valid -> preserved
        [1_000, 0xFFFF_FFFF, 30, 40],     // huge inst -> clamped to 2^26 / 1000 = 67108
    ];
    {
        let s = host.u32_slice_mut(off_draw_src, draw_cases.len() * 8);
        for (i, c) in draw_cases.iter().enumerate() {
            s[i * 8..i * 8 + 4].copy_from_slice(c);
            s[i * 8 + 4..i * 8 + 8].fill(0xDEAD_C0DE);
        }
        host.u32_slice_mut(off_draw_dst, draw_cases.len() * 4 + 4)
            .fill(0xBAAD_F00D);
    }

    // 2. INDEXED records (src_stride = 40 B = 10 u32s, dst_stride = 20 B = 5 u32s).
    let idx_cases: [[u32; 5]; 6] = [
        [0xFFFF_FFFF, 0xFFFF_FFFF, 10, (-4i32) as u32, 5], // unfilled -> [0, 0, 10, -4, 5]
        [1 << 23, 2, 1, 2, 3],                             // idx_cnt >= 2^23 -> [0, 0, 1, 2, 3]
        [0, 10, 7, 8, 9],                                  // idx_cnt == 0 -> [0, 0, 7, 8, 9]
        [600, 0, 11, 12, 13],                              // inst == 0 -> [0, 0, 11, 12, 13]
        [1_800, 3, 60, (-16i32) as u32, 2],                // valid -> preserved
        [1_024, 1_000_000, 100, 200, 300],                 // huge inst -> clamped to 2^26 / 1024 = 65536
    ];
    {
        let s = host.u32_slice_mut(off_idx_src, idx_cases.len() * 10);
        for (i, c) in idx_cases.iter().enumerate() {
            s[i * 10..i * 10 + 5].copy_from_slice(c);
            s[i * 10 + 5..i * 10 + 10].fill(0xCAFE_F00D);
        }
        host.u32_slice_mut(off_idx_dst, idx_cases.len() * 5 + 5)
            .fill(0xBAAD_F00D);
    }

    // 3. DISPATCH records (src_stride = 16 B = 4 u32s, dst_stride = 12 B = 3 u32s).
    let disp_cases: [[u32; 3]; 11] = [
        [0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF], // unfilled -> [0, 0, 0]
        [0xFFFF_FFFF, 1, 1],                     // unfilled X -> [0, 0, 0]
        [1, 0xFFFF_FFFF, 1],                     // unfilled Y -> [0, 0, 0]
        [1, 1, 0xFFFF_FFFF],                     // unfilled Z -> [0, 0, 0]
        [0, 16, 1],                              // zero dim -> [0, 0, 0]
        [64, 32, 2],                             // valid -> [64, 32, 2]
        [1_024, 1_024, 1],                       // exact 2^20 budget -> [1024, 1024, 1]
        [115_200, 1, 1],                         // wide X tile list -> [115200, 1, 1] on wide GPU / [65535, 1, 1] on narrow
        [2_000_000, 1, 1],                       // X > 2^20 -> clamped to [65535, 1, 1]
        [2, 100_000, 1],                         // Y > 65535 -> clamped to [2, 65535, 1]
        [2_048, 2_048, 1],                       // product > 2^20 -> [0, 0, 0]
    ];
    {
        let s = host.u32_slice_mut(off_disp_src, disp_cases.len() * 4);
        for (i, c) in disp_cases.iter().enumerate() {
            s[i * 4..i * 4 + 3].copy_from_slice(c);
            s[i * 4 + 3] = 0x1111_2222;
        }
        host.u32_slice_mut(off_disp_dst, disp_cases.len() * 3 + 3)
            .fill(0xBAAD_F00D);
        host.u32_slice_mut(off_disp_narrow_dst, disp_cases.len() * 3 + 3)
            .fill(0xBAAD_F00D);
    }

    // 4. MESH records (src_stride = 12 B = 3 u32s, dst_stride = 12 B = 3 u32s).
    let mesh_cases: [[u32; 3]; 5] = [
        [128, 0xDEAD_BEEF, 0xCAFE_BABE],         // valid X -> [128, 1, 1]
        [65_535, 0x1234_5678, 0x8765_4321],      // exact max -> [65535, 1, 1]
        [65_536, 1, 1],                          // > 65535 -> [0, 0, 0]
        [0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF], // unfilled -> [0, 0, 0]
        [0, 0xDEAD_BEEF, 0xCAFE_BABE],           // zero X -> [0, 0, 0]
    ];
    {
        let s = host.u32_slice_mut(off_mesh_src, mesh_cases.len() * 3);
        for (i, c) in mesh_cases.iter().enumerate() {
            s[i * 3..i * 3 + 3].copy_from_slice(c);
        }
        host.u32_slice_mut(off_mesh_dst, mesh_cases.len() * 3 + 3)
            .fill(0xBAAD_F00D);
    }

    // 4b. Compact 4-byte MESH source array -> 12-byte Vulkan dst.
    let mesh_compact: [u32; 4] = [1, 512, 65_536, 0xFFFF_FFFF];
    host.u32_slice_mut(off_mesh_compact_src, 4)
        .copy_from_slice(&mesh_compact);
    host.u32_slice_mut(off_mesh_compact_dst, 4 * 3)
        .fill(0xBAAD_F00D);

    // Record all clamps in a single batched submission.
    {
        let mut rec = ring.begin().expect("begin clamp batch");
        clamper.record_clamp(
            &mut rec,
            base_bda + off_draw_src as u64,
            base_bda + off_draw_dst as u64,
            0,
            IndirectKind::Draw,
            32,
            16,
            draw_cases.len() as u32,
        );
        clamper.record_clamp(
            &mut rec,
            base_bda + off_idx_src as u64,
            base_bda + off_idx_dst as u64,
            0,
            IndirectKind::Indexed,
            40,
            20,
            idx_cases.len() as u32,
        );
        clamper.record_clamp(
            &mut rec,
            base_bda + off_disp_src as u64,
            base_bda + off_disp_dst as u64,
            0,
            IndirectKind::Dispatch,
            16,
            12,
            disp_cases.len() as u32,
        );
        narrow_clamper.record_clamp(
            &mut rec,
            base_bda + off_disp_src as u64,
            base_bda + off_disp_narrow_dst as u64,
            0,
            IndirectKind::Dispatch,
            16,
            12,
            disp_cases.len() as u32,
        );
        clamper.record_clamp(
            &mut rec,
            base_bda + off_mesh_src as u64,
            base_bda + off_mesh_dst as u64,
            0,
            IndirectKind::Mesh,
            12,
            12,
            mesh_cases.len() as u32,
        );
        clamper.record_clamp(
            &mut rec,
            base_bda + off_mesh_compact_src as u64,
            base_bda + off_mesh_compact_dst as u64,
            0,
            IndirectKind::Mesh,
            4,
            12,
            mesh_compact.len() as u32,
        );
        IndirectClamper::barrier_after_clamp(&mut rec);
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait().expect("submit clamp batch");
    }

    // Verify DRAW outputs and trailing sentinel.
    let draw_expected: [[u32; 4]; 7] = [
        [0, 0, 7, 9],
        [0, 0, 1, 2],
        [0, 0, 3, 4],
        [0, 0, 11, 22],
        [(1 << 23) - 1, 8, 5, 6],
        [3_000, 4, 10, 20],
        [1_000, 67_108, 30, 40],
    ];
    let draw_out = host.u32_slice(off_draw_dst, draw_cases.len() * 4 + 4);
    for (i, exp) in draw_expected.iter().enumerate() {
        assert_eq!(
            &draw_out[i * 4..i * 4 + 4],
            exp,
            "DRAW case {i} mismatch"
        );
    }
    assert_eq!(
        &draw_out[draw_cases.len() * 4..],
        &[0xBAAD_F00D; 4],
        "DRAW wrote past max_count"
    );
    // Verify source buffer was NOT mutated.
    assert_eq!(
        &host.u32_slice(off_draw_src, 4),
        &[0xFFFF_FFFF, 0xFFFF_FFFF, 7, 9]
    );

    // Verify INDEXED outputs and trailing sentinel.
    let idx_expected: [[u32; 5]; 6] = [
        [0, 0, 10, (-4i32) as u32, 5],
        [0, 0, 1, 2, 3],
        [0, 0, 7, 8, 9],
        [0, 0, 11, 12, 13],
        [1_800, 3, 60, (-16i32) as u32, 2],
        [1_024, 65_536, 100, 200, 300],
    ];
    let idx_out = host.u32_slice(off_idx_dst, idx_cases.len() * 5 + 5);
    for (i, exp) in idx_expected.iter().enumerate() {
        assert_eq!(
            &idx_out[i * 5..i * 5 + 5],
            exp,
            "INDEXED case {i} mismatch"
        );
    }
    assert_eq!(
        &idx_out[idx_cases.len() * 5..],
        &[0xBAAD_F00D; 5],
        "INDEXED wrote past max_count"
    );

    // Verify DISPATCH outputs (default wide + explicit narrow 65535).
    let wide_expected_x = if clamper.widest_dispatch_x() >= 115_200 {
        115_200
    } else {
        65_535
    };
    let disp_expected: [[u32; 3]; 11] = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [64, 32, 2],
        [1_024, 1_024, 1],
        [wide_expected_x, 1, 1],
        [65_535, 1, 1],
        [2, 65_535, 1],
        [0, 0, 0],
    ];
    let disp_out = host.u32_slice(off_disp_dst, disp_cases.len() * 3 + 3);
    for (i, exp) in disp_expected.iter().enumerate() {
        assert_eq!(
            &disp_out[i * 3..i * 3 + 3],
            exp,
            "DISPATCH case {i} mismatch"
        );
    }
    assert_eq!(&disp_out[disp_cases.len() * 3..], &[0xBAAD_F00D; 3]);

    let disp_narrow_out = host.u32_slice(off_disp_narrow_dst, disp_cases.len() * 3 + 3);
    assert_eq!(
        &disp_narrow_out[7 * 3..7 * 3 + 3],
        &[65_535, 1, 1],
        "narrow clamper must cap X=115200 to 65535"
    );

    // Verify MESH outputs and trailing sentinel.
    let mesh_expected: [[u32; 3]; 5] = [
        [128, 1, 1],
        [65_535, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ];
    let mesh_out = host.u32_slice(off_mesh_dst, mesh_cases.len() * 3 + 3);
    for (i, exp) in mesh_expected.iter().enumerate() {
        assert_eq!(
            &mesh_out[i * 3..i * 3 + 3],
            exp,
            "MESH case {i} mismatch"
        );
    }
    assert_eq!(&mesh_out[mesh_cases.len() * 3..], &[0xBAAD_F00D; 3]);

    let mesh_compact_out = host.u32_slice(off_mesh_compact_dst, 4 * 3);
    assert_eq!(
        mesh_compact_out,
        &[1, 1, 1, 512, 1, 1, 0, 0, 0, 0, 0, 0]
    );

    drop(region);
}

#[test]
fn m13_indirect_clamper_count_bda_and_multi_workgroup() {
    let backend = match VulkanBackend::new(16) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M13 count_bda test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");
    let clamper = IndirectClamper::new(dev.clone()).expect("IndirectClamper::new");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let mut host = AlignedHost::new(align, 64 * 1024);
    let region =
        unsafe { backend.register_host_memory(host.ptr, host.len) }.expect("register_host_memory");
    let base_bda = region.device_address;

    // 130 records spans 3 workgroups of 64 (130.div_ceil(64) == 3).
    let max_count: usize = 130;
    let active_count: usize = 70;
    let off_count = 0usize;
    let off_zero_count = 64usize;
    let off_src = 256usize; // 130 * 20 B = 2600 B
    let off_dst = 4096usize; // 130 * 20 B + sentinel
    let off_dst_zero = 8192usize; // 130 * 16 B + sentinel

    host.u32_slice_mut(off_count, 1)[0] = active_count as u32;
    host.u32_slice_mut(off_zero_count, 1)[0] = 0;

    {
        let src = host.u32_slice_mut(off_src, max_count * 5);
        for i in 0..max_count {
            let base = i * 5;
            src[base] = 100 + i as u32; // idx_cnt
            src[base + 1] = 2; // inst
            src[base + 2] = i as u32; // i0
            src[base + 3] = 7; // v0
            src[base + 4] = 9; // b0
        }
        host.u32_slice_mut(off_dst, (max_count + 2) * 5)
            .fill(0xBAAD_F00D);
        host.u32_slice_mut(off_dst_zero, (max_count + 2) * 4)
            .fill(0xBAAD_F00D);
    }

    {
        let mut rec = ring.begin().expect("begin count_bda");
        clamper.record_clamp(
            &mut rec,
            base_bda + off_src as u64,
            base_bda + off_dst as u64,
            base_bda + off_count as u64,
            IndirectKind::Indexed,
            20,
            20,
            max_count as u32,
        );
        clamper.record_clamp(
            &mut rec,
            base_bda + off_src as u64,
            base_bda + off_dst_zero as u64,
            base_bda + off_zero_count as u64,
            IndirectKind::Draw,
            20,
            16,
            max_count as u32,
        );
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait().expect("submit count_bda");
    }

    let dst = host.u32_slice(off_dst, (max_count + 2) * 5);
    for i in 0..active_count {
        let got = &dst[i * 5..i * 5 + 5];
        assert_eq!(got, &[100 + i as u32, 2, i as u32, 7, 9], "active slot {i}");
    }
    for i in active_count..max_count {
        let got = &dst[i * 5..i * 5 + 5];
        assert_eq!(got, &[0, 0, 0, 0, 0], "inactive slot {i} must be zeroed");
    }
    assert_eq!(
        &dst[max_count * 5..],
        &[0xBAAD_F00D; 10],
        "count_bda clamp must not overwrite past max_count"
    );

    // count == 0 zeroes every slot [0..max_count) without touching past max_count.
    let dst_zero = host.u32_slice(off_dst_zero, (max_count + 2) * 4);
    assert!(dst_zero[..max_count * 4].iter().all(|&w| w == 0));
    assert_eq!(&dst_zero[max_count * 4..], &[0xBAAD_F00D; 8]);

    drop(region);
}

#[test]
fn m13_clamped_dispatch_indirect_executes_safely_on_gpu() {
    let backend = match VulkanBackend::new(16) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M13 dispatch_indirect test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let mut ring = CommandRing::with_slots(dev.clone(), 2).expect("CommandRing");
    let clamper = IndirectClamper::new(dev.clone()).expect("IndirectClamper::new");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let mut host = AlignedHost::new(align, 16 * 1024);
    let region =
        unsafe { backend.register_host_memory(host.ptr, host.len) }.expect("register_host_memory");
    let base_bda = region.device_address;

    // Slot 0: toxic 0xFFFFFFFF unfilled dispatch -> clamped to [0, 0, 0] (safe no-op!).
    // Slot 1: valid [1, 1, 1] dispatch -> preserved and executed via vkCmdDispatchIndirect!
    let off_src = 0usize;
    let off_dst = 256usize;
    host.u32_slice_mut(off_src, 6)
        .copy_from_slice(&[0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 1, 1, 1]);

    {
        let mut rec = ring.begin().expect("begin dispatch_indirect");
        clamper.record_clamp(
            &mut rec,
            base_bda + off_src as u64,
            base_bda + off_dst as u64,
            0,
            IndirectKind::Dispatch,
            12,
            12,
            2,
        );
        IndirectClamper::barrier_after_clamp(&mut rec);

        // Execute slot 0 (which was 0xFFFFFFFF and is now clamped to [0, 0, 0]).
        // If clamping failed, dispatching 0xFFFFFFFF^3 workgroups would hang/TDR the GPU.
        rec.dispatch_indirect(region.buffer, off_dst as u64);

        // Separate DRAW_INDIRECT read of slot 0 from slot 1's idempotent compute write.
        rec.memory_barrier(
            vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::INDIRECT_COMMAND_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );

        // Execute slot 1 (clamped to [1, 1, 1]) via vkCmdDispatchIndirect using the
        // already-bound clamp pipeline (idempotent re-clamp of the 2 records).
        rec.dispatch_indirect(region.buffer, (off_dst + 12) as u64);

        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait()
            .expect("submit clamped dispatch_indirect");
    }

    assert_eq!(host.u32_slice(off_dst, 6), &[0, 0, 0, 1, 1, 1]);
    drop(region);
}

#[test]
fn m13_upload_from_host_region_uploads_all_3d_slices() {
    let backend = match VulkanBackend::new(16) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M13 3D texture upload test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing");

    let (w, h, d) = (4u32, 4u32, 4u32);
    let tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: w,
            height: h,
            depth: d,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::R32_UINT,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("3D VulkanTexture");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let voxel_count = (w * h * d) as usize;
    let mut host = AlignedHost::new(align, 8192);
    let region =
        unsafe { backend.register_host_memory(host.ptr, host.len) }.expect("register_host_memory");

    let off_in = 0usize;
    let off_out = 1024usize;
    {
        let src = host.u32_slice_mut(off_in, voxel_count);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let idx = ((z * h + y) * w + x) as usize;
                    src[idx] = (z << 16) | (y << 8) | x | 0xA000_0000;
                }
            }
        }
    }

    tex.upload_from_host_region(&region, off_in as u64, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .expect("upload_from_host_region(3D)");

    {
        let mut rec = ring.begin().expect("begin 3D readback");
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(off_out as u64)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            });
        rec.copy_image_to_buffer(
            tex.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            region.buffer,
            &[copy],
        );
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        rec.submit_and_wait().expect("submit 3D readback");
    }

    assert_eq!(
        host.u32_slice(off_out, voxel_count),
        host.u32_slice(off_in, voxel_count),
        "all 3D depth slices must match uploaded data"
    );

    drop(region);
}
