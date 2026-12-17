//! Cross-platform Vulkan 1.3/1.4 capability + zero-copy + descriptor-buffer probe.
//!
//! Designed to be cross-compiled to `x86_64-pc-windows-msvc` and executed inside
//! Wine/Proton (`winevulkan`) or natively on Linux/Windows to verify every required
//! extension end-to-end before hooking into `victory-gpu`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::mem::size_of;
use std::time::Instant;

use ash::vk;
use victory_vulkan::shader::{DxilConverter, create_bda_compute_pipeline};
use victory_vulkan::{CommandRing, DescriptorBufferHeap, GpuBackend, VulkanBackend};

// Precompiled Vulkan 1.3 SPIR-V of `shaders/bda_zerocopy.comp` (431 words).
const BDA_COMP_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000003e, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000b, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0007000f, 0x00000005, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000000b, 0x00000014, 0x00060010, 0x00000004, 0x00000011, 0x00000100, 0x00000001,
    0x00000001, 0x00030003, 0x00000002, 0x000001cc, 0x00070004, 0x415f4c47, 0x675f4252, 0x735f7570,
    0x65646168, 0x6e695f72, 0x00343674, 0x00070004, 0x455f4c47, 0x625f5458, 0x65666675, 0x65725f72,
    0x65726566, 0x0065636e, 0x00080004, 0x455f4c47, 0x735f5458, 0x616c6163, 0x6c625f72, 0x5f6b636f,
    0x6f79616c, 0x00007475, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008,
    0x00000069, 0x00080005, 0x0000000b, 0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69,
    0x00000044, 0x00060005, 0x00000012, 0x68737550, 0x736e6f43, 0x746e6174, 0x00000073, 0x00050006,
    0x00000012, 0x00000000, 0x5f637273, 0x00727470, 0x00050006, 0x00000012, 0x00000001, 0x5f747364,
    0x00727470, 0x00050006, 0x00000012, 0x00000002, 0x6e756f63, 0x00000074, 0x00050006, 0x00000012,
    0x00000003, 0x5f726f78, 0x0079656b, 0x00030005, 0x00000014, 0x00006370, 0x00040005, 0x00000021,
    0x42323355, 0x00006675, 0x00050006, 0x00000021, 0x00000000, 0x61746164, 0x00000000, 0x00030005,
    0x00000023, 0x00637273, 0x00030005, 0x00000029, 0x00747364, 0x00040047, 0x0000000b, 0x0000000b,
    0x0000001c, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x00000012, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000012,
    0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000012, 0x00000003, 0x00000023, 0x00000014,
    0x00040047, 0x00000020, 0x00000006, 0x00000004, 0x00030047, 0x00000021, 0x00000002, 0x00050048,
    0x00000021, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000023, 0x000014ec, 0x00030047,
    0x00000029, 0x000014ec, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
    0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017,
    0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
    0x0000000d, 0x00000001, 0x00000006, 0x00040015, 0x00000011, 0x00000040, 0x00000000, 0x0006001e,
    0x00000012, 0x00000011, 0x00000011, 0x00000006, 0x00000006, 0x00040020, 0x00000013, 0x00000009,
    0x00000012, 0x0004003b, 0x00000013, 0x00000014, 0x00000009, 0x00040015, 0x00000015, 0x00000020,
    0x00000001, 0x0004002b, 0x00000015, 0x00000016, 0x00000002, 0x00040020, 0x00000017, 0x00000009,
    0x00000006, 0x00020014, 0x0000001a, 0x00030027, 0x0000001f, 0x000014e5, 0x0003001d, 0x00000020,
    0x00000006, 0x0003001e, 0x00000021, 0x00000020, 0x00040020, 0x0000001f, 0x000014e5, 0x00000021,
    0x00040020, 0x00000022, 0x00000007, 0x0000001f, 0x0004002b, 0x00000015, 0x00000024, 0x00000000,
    0x00040020, 0x00000025, 0x00000009, 0x00000011, 0x0004002b, 0x00000015, 0x0000002a, 0x00000001,
    0x00040020, 0x00000032, 0x000014e5, 0x00000006, 0x0004002b, 0x00000015, 0x00000035, 0x00000003,
    0x0004002b, 0x00000006, 0x00000039, 0x00000001, 0x0004002b, 0x00000006, 0x0000003c, 0x00000100,
    0x0006002c, 0x00000009, 0x0000003d, 0x0000003c, 0x00000039, 0x00000039, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008,
    0x00000007, 0x0004003b, 0x00000022, 0x00000023, 0x00000007, 0x0004003b, 0x00000022, 0x00000029,
    0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
    0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x00000010,
    0x00000008, 0x00050041, 0x00000017, 0x00000018, 0x00000014, 0x00000016, 0x0004003d, 0x00000006,
    0x00000019, 0x00000018, 0x000500ae, 0x0000001a, 0x0000001b, 0x00000010, 0x00000019, 0x000300f7,
    0x0000001d, 0x00000000, 0x000400fa, 0x0000001b, 0x0000001c, 0x0000001d, 0x000200f8, 0x0000001c,
    0x000100fd, 0x000200f8, 0x0000001d, 0x00050041, 0x00000025, 0x00000026, 0x00000014, 0x00000024,
    0x0004003d, 0x00000011, 0x00000027, 0x00000026, 0x00040078, 0x0000001f, 0x00000028, 0x00000027,
    0x0003003e, 0x00000023, 0x00000028, 0x00050041, 0x00000025, 0x0000002b, 0x00000014, 0x0000002a,
    0x0004003d, 0x00000011, 0x0000002c, 0x0000002b, 0x00040078, 0x0000001f, 0x0000002d, 0x0000002c,
    0x0003003e, 0x00000029, 0x0000002d, 0x0004003d, 0x0000001f, 0x0000002e, 0x00000029, 0x0004003d,
    0x00000006, 0x0000002f, 0x00000008, 0x0004003d, 0x0000001f, 0x00000030, 0x00000023, 0x0004003d,
    0x00000006, 0x00000031, 0x00000008, 0x00060041, 0x00000032, 0x00000033, 0x00000030, 0x00000024,
    0x00000031, 0x0006003d, 0x00000006, 0x00000034, 0x00000033, 0x00000002, 0x00000004, 0x00050041,
    0x00000017, 0x00000036, 0x00000014, 0x00000035, 0x0004003d, 0x00000006, 0x00000037, 0x00000036,
    0x000500c6, 0x00000006, 0x00000038, 0x00000034, 0x00000037, 0x00050080, 0x00000006, 0x0000003a,
    0x00000038, 0x00000039, 0x00060041, 0x00000032, 0x0000003b, 0x0000002e, 0x00000024, 0x0000002f,
    0x0005003e, 0x0000003b, 0x0000003a, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
];

fn main() -> anyhow::Result<()> {
    let backend = VulkanBackend::new(64)?;
    let dev = backend.device.clone();
    let c = &dev.caps;
    println!(
        "GPU: {} | Vulkan {}.{}.{} | hostAlign={} B | descBufAlign={} B",
        c.device_name,
        vk::api_version_major(c.api_version),
        vk::api_version_minor(c.api_version),
        vk::api_version_patch(c.api_version),
        c.min_imported_host_pointer_alignment,
        c.descriptor_buffer_offset_alignment,
    );
    println!(
        "Extensions: ext_mem_host={} bda={} desc_buf={} desc_idx={} mutable={} dyn_render={} timeline={} mesh={} ray_query={} push_desc={} swapchain={} win32_surf={} xlib_surf={}",
        c.has_external_memory_host,
        c.has_buffer_device_address,
        c.has_descriptor_buffer,
        c.has_descriptor_indexing,
        c.has_mutable_descriptor_type,
        c.has_dynamic_rendering,
        c.has_timeline_semaphore,
        c.has_mesh_shader,
        c.has_ray_query,
        c.has_push_descriptor,
        c.has_swapchain,
        c.has_win32_surface,
        c.has_xlib_surface,
    );
    println!(
        "Descriptor sizes: SSBO={} B, UBO={} B, SampledImg={} B, StorageImg={} B, Sampler={} B, MaxMutable={} B",
        c.storage_buffer_descriptor_size,
        c.uniform_buffer_descriptor_size,
        c.sampled_image_descriptor_size,
        c.storage_image_descriptor_size,
        c.sampler_descriptor_size,
        c.max_resource_descriptor_size,
    );

    // Test VK_EXT_external_memory_host zero-copy import + REAL GPU compute read/write on 16 MiB host RAM!
    let align = c.min_imported_host_pointer_alignment.max(4096) as usize;
    let size = 16 * 1024 * 1024usize;
    let half = size / 2;
    let count = (half / 4) as u32;
    let layout = Layout::from_size_align(size, align)?;
    let ptr = unsafe { alloc_zeroed(layout) };
    assert!(!ptr.is_null());

    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u32>(), size / 4) };
    for i in 0..(count as usize) {
        slice[i] = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x1357_2468;
        slice[count as usize + i] = 0;
    }

    let t0 = Instant::now();
    let region = unsafe { backend.register_host_memory(ptr.cast::<c_void>(), size)? };
    let import_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let src_bda = backend.translate_gpu_address(ptr as usize, half).expect("src_bda");
    let dst_bda = backend.translate_gpu_address(ptr as usize + half, half).expect("dst_bda");
    println!(
        "Zero-Copy Host Import PASS: 16 MiB imported in {import_ms:.2} ms (memType={}, src BDA=0x{:x}, dst BDA=0x{:x})",
        region.memory_type_index, src_bda, dst_bda
    );

    #[repr(C)]
    struct PushArgs {
        src_ptr: u64,
        dst_ptr: u64,
        count: u32,
        xor_key: u32,
    }
    let (pipe_layout, pipeline) =
        create_bda_compute_pipeline(&dev, BDA_COMP_SPV, "main", size_of::<PushArgs>() as u32)?;
    let mut ring = CommandRing::new(dev.clone())?;
    let args = PushArgs {
        src_ptr: src_bda,
        dst_ptr: dst_bda,
        count,
        xor_key: 0xa5a5_5a5a,
    };
    let pc = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&args).cast::<u8>(), size_of::<PushArgs>()) };
    let t_gpu = Instant::now();
    ring.dispatch_compute_sync(pipeline, pipe_layout, pc, [count.div_ceil(256), 1, 1])?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
    for i in 0..(count as usize) {
        let expected = (slice[i] ^ 0xa5a5_5a5a).wrapping_add(1);
        assert_eq!(slice[count as usize + i], expected, "GPU zero-copy mismatch at {i}");
    }
    println!(
        "Zero-Copy GPU Compute Read+Write PASS: verified {count}/{count} dwords directly in Windows/Wine process RAM in {gpu_ms:.2} ms (0 memcpy!)"
    );
    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(pipe_layout, None);
    }

    // Test VK_EXT_descriptor_buffer write if supported.
    if c.has_descriptor_buffer {
        let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::STORAGE_BUFFER, 256)?;
        heap.write_storage_buffer(42, dst_bda, half as u64)?;
        println!(
            "DescriptorBufferHeap PASS: 256 slots (stride={} B, BDA=0x{:x}), wrote slot 42 directly into mapped GPU memory!",
            heap.stride, heap.device_address
        );
    }

    drop(backend.host_memory.forget(ptr as usize));
    drop(region);
    unsafe { dealloc(ptr, layout) };
    let (maj, min, pat) = DxilConverter::api_version();
    println!("dxil-spirv C API version (in-process): {maj}.{min}.{pat}");
    println!("WINEVULKAN PROBE: ALL CHECKS PASSED!");
    Ok(())
}
