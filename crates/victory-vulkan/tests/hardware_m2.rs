//! Milestone M2 hardware tests:
//! 1. `VK_EXT_descriptor_buffer` bindless heap indexing directly into `VK_EXT_external_memory_host` RAM.
//! 2. Zero-copy host->`VkImage` upload + `VK_KHR_dynamic_rendering` pass + zero-copy readback.
//! 3. 100-shader real DXIL -> SPIR-V 1.6 batch compilation & `VkShaderModule` audit.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use ash::vk;
use victory_vulkan::{
    CommandRing, DescriptorBufferHeap, DxilConverter, GpuBackend, VulkanBackend, VulkanDevice,
    VulkanTexture,
    shader::{create_descriptor_buffer_compute_pipeline, create_shader_module},
};

#[test]
fn m2_descriptor_buffer_zerocopy_compute() {
    let backend = VulkanBackend::new(1024).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let c = backend.capabilities();
    println!(
        "Descriptor sizes (RTX): SSBO={} B, UBO={} B, SampledImg={} B, StorageImg={} B, Sampler={} B, MaxMutable={} B",
        c.storage_buffer_descriptor_size,
        c.uniform_buffer_descriptor_size,
        c.sampled_image_descriptor_size,
        c.storage_image_descriptor_size,
        c.sampler_descriptor_size,
        c.max_resource_descriptor_size,
    );

    // Create a typed STORAGE_BUFFER descriptor buffer heap (matching GLSL `buffer StorageHeap heap[]`).
    let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::STORAGE_BUFFER, 64)
        .expect("DescriptorBufferHeap::new failed");
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new failed");

    let shader_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/desc_buf_compute.comp");
    let spv_out = std::env::temp_dir().join("victory_vulkan_m2_descbuf.spv");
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
    let spv_words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();

    #[repr(C)]
    struct PushArgs {
        src_slot: u32,
        dst_slot: u32,
        count: u32,
        add_val: u32,
    }

    let (layout, pipeline) = create_descriptor_buffer_compute_pipeline(
        &dev,
        &spv_words,
        "main",
        &[heap.set_layout],
        size_of::<PushArgs>() as u32,
    )
    .expect("create_descriptor_buffer_compute_pipeline failed");

    // Import 8 MiB host RAM zero-copy (4 MiB src + 4 MiB dst).
    let align = c.min_imported_host_pointer_alignment.max(4096) as usize;
    let total_bytes = 8 * 1024 * 1024;
    let half_bytes = total_bytes / 2;
    let count = (half_bytes / 4) as u32;

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);
    let slice = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u32>(), total_bytes / 4) };
    for i in 0..(count as usize) {
        slice[i] = i as u32 * 3 + 7;
        slice[count as usize + i] = 0;
    }

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");
    let src_bda = backend
        .translate_gpu_address(raw_ptr as usize, half_bytes)
        .expect("src_bda");
    let dst_bda = backend
        .translate_gpu_address(raw_ptr as usize + half_bytes, half_bytes)
        .expect("dst_bda");

    // Write descriptors straight into mapped GPU memory at arbitrary bindless slots 11 and 42!
    heap.write_storage_buffer(11, src_bda, half_bytes as u64)
        .expect("write slot 11");
    heap.write_storage_buffer(42, dst_bda, half_bytes as u64)
        .expect("write slot 42");

    let args = PushArgs {
        src_slot: 11,
        dst_slot: 42,
        count,
        add_val: 1000,
    };
    let pc_bytes = unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(&args).cast::<u8>(), size_of::<PushArgs>())
    };

    let t0 = Instant::now();
    ring.dispatch_descriptor_buffer_compute_sync(
        pipeline,
        layout,
        &heap,
        pc_bytes,
        [count.div_ceil(256), 1, 1],
    )
    .expect("dispatch_descriptor_buffer_compute_sync failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    for i in 0..(count as usize) {
        assert_eq!(slice[count as usize + i], slice[i] + 1000, "mismatch at {i}");
    }
    println!(
        "M2 DescriptorBuffer + Zero-Copy PASS: slots [11->42], verified {count}/{count} dwords directly in host RAM in {elapsed_ms:.2} ms (0 VkDescriptorPool, 0 vkUpdateDescriptorSets, 0 memcpy!)"
    );

    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
    }
    drop(backend.host_memory.forget(raw_ptr as usize));
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[test]
fn m2_zerocopy_vkimage_and_dynamic_rendering() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();

    let width = 256u32;
    let height = 256u32;
    let img_bytes = (width * height * 4) as usize;
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let total_bytes = (img_bytes * 2).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);
    let host_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total_bytes) };
    // Fill source half with pattern [10, 20, 30, 255] and zero destination half.
    for px in host_bytes[..img_bytes].as_chunks_mut::<4>().0 {
        *px = [10, 20, 30, 255];
    }
    host_bytes[img_bytes..img_bytes * 2].fill(0);

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");

    let tex = VulkanTexture::new_2d(
        dev.clone(),
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED,
    )
    .expect("VulkanTexture::new_2d failed");

    // 1. Direct Host RAM -> DEVICE_LOCAL VkImage upload (0 CPU staging copies!)
    tex.upload_from_host_region(&region, 0, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("upload_from_host_region failed");

    // 2. VK_KHR_dynamic_rendering clear to RGBA(1.0, 0.5, 0.25, 1.0) + direct zero-copy readback
    tex.dynamic_render_clear_and_readback([1.0, 0.5, 0.25, 1.0], &region, img_bytes as u64)
        .expect("dynamic_render_clear_and_readback failed");

    let dst = &host_bytes[img_bytes..img_bytes * 2];
    for (idx, px) in dst.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(px[0], 255, "R mismatch at pixel {idx}");
        assert!((px[1] as i16 - 128).abs() <= 1, "G mismatch at pixel {idx}: {}", px[1]);
        assert!((px[2] as i16 - 64).abs() <= 1, "B mismatch at pixel {idx}: {}", px[2]);
        assert_eq!(px[3], 255, "A mismatch at pixel {idx}");
    }
    println!(
        "M2 Zero-Copy VkImage + VK_KHR_dynamic_rendering PASS: {width}x{height} RGBA8 uploaded directly from host RAM, cleared via dynamic rendering (0 VkRenderPass), and verified {0}/{0} pixels directly back in host RAM!",
        width * height
    );

    drop(tex);
    drop(backend.host_memory.forget(raw_ptr as usize));
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[test]
fn m2_dxil_spirv_batch_audit() {
    let Ok(dir) = std::env::var("VICTORY_TEST_DXIL_DIR") else {
        println!("Skipping batch DXIL audit (set VICTORY_TEST_DXIL_DIR to run)");
        return;
    };
    let limit: usize = std::env::var("VICTORY_TEST_DXIL_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);

    let dev = VulkanDevice::new().expect("VulkanDevice::new failed");
    let mut tested = 0usize;
    let mut ok_count = 0usize;
    let mut vk_ok_count = 0usize;
    let mut by_stage: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut first_errors: Vec<String> = Vec::new();
    let t_all = Instant::now();

    fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>, limit: usize) {
        if out.len() >= limit {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            if out.len() >= limit {
                break;
            }
            let p = entry.path();
            if p.is_dir() {
                walk(&p, out, limit);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }

    let mut files = Vec::new();
    walk(Path::new(&dir), &mut files, limit * 2);

    for path in files {
        if tested >= limit {
            break;
        }
        let Ok(raw) = std::fs::read(&path) else { continue };
        let Some(pos) = raw.windows(4).position(|w| w == b"DXBC") else {
            continue;
        };
        let dxbc = &raw[pos..];
        tested += 1;
        match DxilConverter::compile_dxil_to_spirv(dxbc) {
            Ok(compiled) => {
                ok_count += 1;
                let entry = by_stage
                    .entry(format!("{:?}", compiled.stage))
                    .or_insert((0, 0));
                entry.0 += 1;
                match create_shader_module(&dev, &compiled.words) {
                    Ok(m) => {
                        vk_ok_count += 1;
                        entry.1 += 1;
                        unsafe { dev.device.destroy_shader_module(m, None) };
                    }
                    Err(e) => {
                        if first_errors.len() < 5 {
                            first_errors.push(format!("vkCreateShaderModule({:?}): {e}", compiled.stage));
                        }
                    }
                }
            }
            Err(e) => {
                if first_errors.len() < 5 {
                    first_errors.push(format!("compile: {e}"));
                }
            }
        }
    }

    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = if tested > 0 { total_ms / tested as f64 } else { 0.0 };
    println!(
        "M2 100-Shader DXIL -> SPIR-V -> VkShaderModule Audit: tested={tested}, dxil-spirv OK={ok_count}/{tested} ({:.1}%), VkShaderModule OK={vk_ok_count}/{tested} ({:.1}%), avg={avg_ms:.2} ms/shader",
        if tested > 0 { ok_count as f64 * 100.0 / tested as f64 } else { 0.0 },
        if tested > 0 { vk_ok_count as f64 * 100.0 / tested as f64 } else { 0.0 },
    );
    for (stage, (spv_ok, vk_ok)) in &by_stage {
        println!("  Stage {stage:<14}: dxil-spirv OK={spv_ok:3}, VkShaderModule OK={vk_ok:3}");
    }
    for err in &first_errors {
        println!("  Sample error: {err}");
    }
    assert!(tested > 0, "No DXBC files found in {dir}");
    assert!(
        vk_ok_count * 100 / tested >= 85,
        "Expected >= 85% real DXIL shaders to compile to VkShaderModule, got {vk_ok_count}/{tested}"
    );
}

#[test]
fn m2_fast_ssbo_and_raw_slot_bit_exact() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 128)
        .expect("DescriptorBufferHeap::new(MUTABLE_EXT) failed");
    println!(
        "M28 fast_ssbo: active={} label={} probes={}",
        heap.fast_ssbo_active(),
        heap.fast_ssbo_label(),
        heap.fast_ssbo_probe_summary()
    );

    let ext_db = dev
        .ext_descriptor_buffer
        .as_ref()
        .expect("VK_EXT_descriptor_buffer unavailable");
    let desc_len = dev.caps.storage_buffer_descriptor_size;
    let base = heap.device_address;
    let offsets = [0u64, 16, 48, 64, 128, 256, 512, 4096];
    let ranges = [16u64, 256, 4096, 65_536, 16 << 20, 256 << 20];

    let mut checked = 0usize;
    for &off in &offsets {
        for &range in &ranges {
            let addr = base.wrapping_add(off);
            let slot = (checked % 48) as u32;
            let twin = slot + 64;
            heap.write_storage_buffer_pair(slot, Some(twin), addr, range)
                .expect("write_storage_buffer_pair");
            let got_slot = heap.read_raw_slot(slot).expect("read_raw_slot(slot)");
            let got_twin = heap.read_raw_slot(twin).expect("read_raw_slot(twin)");

            let mut expected = [0u8; 64];
            let addr_info = vk::DescriptorAddressInfoEXT::default()
                .address(addr)
                .range(range)
                .format(vk::Format::UNDEFINED);
            let get_info = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .data(vk::DescriptorDataEXT {
                    p_storage_buffer: &addr_info,
                });
            unsafe { ext_db.get_descriptor(&get_info, &mut expected[..desc_len]) };
            assert_eq!(got_slot, expected, "fast_ssbo mismatch at addr={addr:#x} range={range:#x}");
            assert_eq!(got_twin, expected, "twin mismatch at addr={addr:#x} range={range:#x}");
            checked += 1;
            if checked >= 32 {
                break;
            }
        }
        if checked >= 32 {
            break;
        }
    }
    assert_eq!(checked, 32);

    let tex = VulkanTexture::new_2d(
        dev.clone(),
        32,
        32,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )
    .expect("VulkanTexture::new_2d failed");
    let encoded = heap
        .encode_image_descriptor(
            vk::DescriptorType::SAMPLED_IMAGE,
            tex.view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("encode_image_descriptor");
    heap.write_raw_slot(10, &encoded).expect("write_raw_slot");
    heap.write_sampled_image(11, tex.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("write_sampled_image");
    assert_eq!(
        heap.read_raw_slot(10),
        heap.read_raw_slot(11),
        "encode_image_descriptor + write_raw_slot mismatch vs write_sampled_image"
    );
    drop(tex);
    println!(
        "M28 fast_ssbo & raw_slot PASS: verified {checked} SSBO pairs + image descriptor cache bit-exact (label={})",
        heap.fast_ssbo_label()
    );
}
