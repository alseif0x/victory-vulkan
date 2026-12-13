//! Milestone M7 hardware integration test on native Linux Vulkan 1.3/1.4:
//! Proves `VramAllocator` bypasses desktop GPU `maxMemoryAllocationCount` (4,096) by
//! allocating 5,000 simultaneous live `VulkanTexture`s from a handful of `64 MiB`
//! `VkDeviceMemory` blocks, verifying free-list range coalescing/reuse across 2,500
//! interleaved frees + re-allocations, and verifying pixel integrity at non-zero block offsets.

use std::ffi::c_void;
use std::time::Instant;

use victory_vulkan::{GpuBackend, VulkanBackend, VulkanTexture, vk};

#[test]
fn m7_vram_suballocator_5000_live_textures_and_reuse() {
    let backend = VulkanBackend::new(16).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();

    // 1. Allocate 5,000 simultaneous live 64x64 RGBA8 textures (> 4,096 maxMemoryAllocationCount!).
    let t0 = Instant::now();
    let mut textures: Vec<VulkanTexture> = Vec::with_capacity(5_000);
    for _ in 0..5_000 {
        let tex = VulkanTexture::new_2d(
            dev.clone(),
            64,
            64,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .expect("VulkanTexture::new_2d failed");
        textures.push(tex);
    }
    let alloc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let stats_5k = dev.vram.stats();
    assert_eq!(stats_5k.live_allocations, 5_000);
    assert!(
        stats_5k.block_count <= 8,
        "Expected <= 8 64 MiB blocks for 5,000 64x64 textures, got {}",
        stats_5k.block_count
    );

    // Verify a sub-allocated texture at a non-zero offset inside a shared block works end-to-end.
    let probe_tex = textures
        .iter()
        .find(|t| t.memory_offset > 0)
        .expect("at least one texture must sit at a non-zero block offset");
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let img_bytes: usize = 64 * 64 * 4;
    let total = (img_bytes * 2).next_multiple_of(align);
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { libc::posix_memalign(&mut raw_ptr, align, total) },
        0
    );
    let host_u8 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total) };
    for i in 0..(64 * 64) {
        let p = i * 4;
        host_u8[p] = (i & 0xFF) as u8;
        host_u8[p + 1] = ((i >> 4) & 0xFF) as u8;
        host_u8[p + 2] = 0xA5;
        host_u8[p + 3] = 0xFF;
    }
    host_u8[img_bytes..img_bytes * 2].fill(0);
    let region = unsafe { backend.register_host_memory(raw_ptr, total) }
        .expect("register_host_memory failed");
    probe_tex
        .upload_from_host_region(&region, 0, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .expect("upload to sub-allocated texture failed");
    probe_tex
        .dynamic_render_clear_and_readback([0.25, 0.5, 0.75, 1.0], &region, img_bytes as u64)
        .expect("readback from sub-allocated texture failed");
    let out_px = &host_u8[img_bytes..img_bytes + 4];
    assert!(
        (63..=64).contains(&out_px[0])
            && (127..=128).contains(&out_px[1])
            && (191..=192).contains(&out_px[2])
            && out_px[3] == 255,
        "sub-allocated texture pixel mismatch: {out_px:?}"
    );
    drop(region);
    unsafe { libc::free(raw_ptr) };

    // 2. Free 2,500 interleaved textures and re-allocate 2,500 new ones: must reuse 0 new blocks!
    let mut idx = 0usize;
    textures.retain(|_| {
        let keep = idx.is_multiple_of(2);
        idx += 1;
        keep
    });
    assert_eq!(textures.len(), 2_500);
    let stats_mid = dev.vram.stats();
    assert_eq!(stats_mid.live_allocations, 2_500);

    let t1 = Instant::now();
    for _ in 0..2_500 {
        textures.push(
            VulkanTexture::new_2d(
                dev.clone(),
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("re-alloc VulkanTexture failed"),
        );
    }
    let realloc_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let stats_after = dev.vram.stats();
    assert_eq!(stats_after.live_allocations, 5_000);
    assert_eq!(
        stats_after.block_count, stats_5k.block_count,
        "Expected 100% free-list reuse with 0 extra vkAllocateMemory blocks"
    );

    println!(
        "[M7] VramAllocator PASS: 5,000 live textures in {} blocks ({} MiB reserved, {} MiB used) \
         in {alloc_ms:.2} ms | 2,500 interleaved free+realloc reused 0 extra blocks in {realloc_ms:.2} ms",
        stats_after.block_count,
        stats_after.total_block_bytes >> 20,
        stats_after.used_bytes >> 20,
    );

    drop(textures);
    let stats_end = dev.vram.stats();
    assert_eq!(stats_end.live_allocations, 0);
    assert_eq!(stats_end.used_bytes, 0);
}
