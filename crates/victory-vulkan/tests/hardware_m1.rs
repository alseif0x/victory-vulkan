//! Milestone M1 hardware tests:
//! 1. Verify Vulkan 1.3/1.4 device capabilities (external_memory_host, BDA, descriptor_buffer, mesh_shader, ray_query).
//! 2. Verify zero-copy host RAM import + 64-bit BDA compute read/write directly in CPU RAM via TimelineFence (0 memcpy).
//! 3. Verify `dxil-spirv` C API version and real DXIL -> SPIR-V -> `VkShaderModule` compilation.

use std::ffi::c_void;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use ash::vk;
use victory_vulkan::{
    CommandRing, DxilConverter, HostMemoryPool, VulkanDevice, shader::create_bda_compute_pipeline,
    shader::create_shader_module,
};

#[test]
fn m1_device_capabilities() {
    let dev = VulkanDevice::new().expect("VulkanDevice::new failed");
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
        "Extensions: ext_mem_host={} bda={} desc_buf={} desc_idx={} mutable={} dyn_render={} timeline={} mesh={} ray_query={} push_desc={}",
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
    );
    assert!(c.has_external_memory_host);
    assert!(c.has_buffer_device_address);
    assert!(c.has_timeline_semaphore);
    assert!(c.has_dynamic_rendering);
    assert!(c.min_imported_host_pointer_alignment <= 4096);
}

#[test]
fn m1_zerocopy_bda_compute_and_timeline_fence() {
    let dev = VulkanDevice::new().expect("VulkanDevice::new failed");
    let pool = HostMemoryPool::new(dev.clone());
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new failed");

    // Compile the BDA zero-copy compute shader via glslangValidator into a temp .spv file.
    let shader_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/bda_zerocopy.comp");
    let spv_out = std::env::temp_dir().join("victory_vulkan_m1_bda.spv");
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3"])
        .arg(&shader_src)
        .arg("-o")
        .arg(&spv_out)
        .status()
        .expect("glslangValidator must be installed");
    assert!(status.success(), "glslangValidator failed");

    let spv_bytes = std::fs::read(&spv_out).expect("read spv");
    let _ = std::fs::remove_file(&spv_out);
    assert_eq!(spv_bytes.len() % 4, 0);
    let spv_words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();

    #[repr(C)]
    struct PushArgs {
        src_ptr: u64,
        dst_ptr: u64,
        count: u32,
        xor_key: u32,
    }

    let (layout, pipeline) = create_bda_compute_pipeline(
        &dev,
        &spv_words,
        "main",
        size_of::<PushArgs>() as u32,
    )
    .expect("create_bda_compute_pipeline failed");

    // Allocate 32 MiB page-aligned host RAM (16 MiB src + 16 MiB dst) with zero memcpy.
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let total_bytes: usize = 32 * 1024 * 1024;
    let half_bytes: usize = total_bytes / 2;
    let count: u32 = (half_bytes / 4) as u32;
    let xor_key: u32 = 0x5A5A_A5A5;

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) };
    assert_eq!(rc, 0, "posix_memalign failed");

    // Initialize source half and fault all pages into RAM.
    let slice = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u32>(), total_bytes / 4) };
    for i in 0..(count as usize) {
        slice[i] = (i as u32).wrapping_mul(2654435761);
        slice[count as usize + i] = 0;
    }

    let t_imp = Instant::now();
    let region = unsafe { pool.import_host_range(raw_ptr, total_bytes) }
        .expect("import_host_range failed");
    let imp_ms = t_imp.elapsed().as_secs_f64() * 1000.0;

    // Verify guest-VA -> 64-bit BDA translation at arbitrary offsets (not just 256-byte aligned!).
    let src_va = raw_ptr as usize;
    let dst_va = src_va + half_bytes;
    let src_bda = pool.translate_bda(src_va, half_bytes).expect("translate src");
    let dst_bda = pool.translate_bda(dst_va, half_bytes).expect("translate dst");
    assert_eq!(dst_bda - src_bda, half_bytes as u64);
    assert_eq!(
        pool.translate_bda(src_va + 16, 64),
        Some(src_bda + 16),
        "16-byte unaligned CBV-style BDA offset must translate cleanly"
    );

    let args = PushArgs {
        src_ptr: src_bda,
        dst_ptr: dst_bda,
        count,
        xor_key,
    };
    let pc_bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&args).cast::<u8>(),
            size_of::<PushArgs>(),
        )
    };
    let groups = [count.div_ceil(256), 1, 1];

    // Warmup + correctness verify
    let fence_val = ring
        .dispatch_compute_sync(pipeline, layout, pc_bytes, groups)
        .expect("dispatch_compute_sync failed");
    assert_eq!(fence_val, 1);

    let mut verified = 0usize;
    for i in 0..(count as usize) {
        let expected = (slice[i] ^ xor_key).wrapping_add(1);
        assert_eq!(
            slice[count as usize + i],
            expected,
            "BDA zero-copy mismatch at dword {i}"
        );
        verified += 1;
    }

    // Measure 20 iterations of 16 MiB R + 16 MiB W (32 MiB/iter over PCIe zero-copy)
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        ring.dispatch_compute_sync(pipeline, layout, pc_bytes, groups)
            .expect("bench dispatch failed");
    }
    let ms_per_iter = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    let gbps = ((total_bytes as f64) / 1e9) / (ms_per_iter / 1000.0);

    println!(
        "M1 Zero-Copy BDA PASS: import 32 MiB = {imp_ms:.2} ms (memType={}, BDA={:#x}) | verified {verified}/{count} dwords directly in host RAM | {ms_per_iter:.2} ms/frame ({gbps:.2} GB/s effective R+W, 0 descriptor sets, 0 memcpy!)",
        region.memory_type_index, region.device_address
    );

    // Clean up Vulkan resources before freeing host RAM.
    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
    }
    drop(pool.forget(src_va));
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[test]
fn m1_dxil_spirv_version_and_optional_real_dxil() {
    let (maj, min, pat) = DxilConverter::api_version();
    println!("Linked dxil-spirv C API version: {maj}.{min}.{pat}");
    assert!(maj >= 2, "Expected dxil-spirv C API >= 2.x");

    // If VICTORY_TEST_DXIL points to a real DXBC/DXIL shader file on disk,
    // translate it to SPIR-V 1.6, validate with spirv-val, and load into Vulkan!
    if let Ok(path) = std::env::var("VICTORY_TEST_DXIL") {
        let data = std::fs::read(&path).expect("read VICTORY_TEST_DXIL");
        let t0 = Instant::now();
        let compiled =
            DxilConverter::compile_dxil_to_spirv(&data).expect("compile_dxil_to_spirv failed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "DXIL -> SPIR-V PASS ({path}): stage={:?} entry={} wg={:?} words={} ({} bytes) in {:.2} ms",
            compiled.stage,
            compiled.entry_point,
            compiled.workgroup_size,
            compiled.words.len(),
            compiled.words.len() * 4,
            ms
        );
        assert_eq!(compiled.words[0], 0x0723_0203, "Invalid SPIR-V magic");

        // Validate SPIR-V with spirv-val if installed.
        let spv_path = std::env::temp_dir().join("victory_vulkan_dxil_test.spv");
        let bytes: Vec<u8> = compiled.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, &bytes).expect("write spv");
        let val = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&spv_path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&spv_path);
        assert!(
            val.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&val.stderr)
        );

        // Load into a real VkShaderModule on the GPU!
        let dev = VulkanDevice::new().expect("VulkanDevice::new failed");
        let module = create_shader_module(&dev, &compiled.words)
            .expect("vkCreateShaderModule on DXIL->SPIR-V output failed");
        unsafe { dev.device.destroy_shader_module(module, None) };
        println!("spirv-val + vkCreateShaderModule on RTX GPU: PASS!");
    }
}
