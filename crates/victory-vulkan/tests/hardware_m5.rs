//! Milestone M5 hardware integration tests on native Linux Vulkan 1.3/1.4:
//! 1. Dual-heap `VK_EXT_descriptor_buffer` (Set 0 `MUTABLE_EXT` + Set 1 `SAMPLER`):
//!    uploads a 64x64 RGBA8 checkerboard directly from zero-copy host RAM into a
//!    `VulkanTexture`, samples it via Set 0 `SAMPLED_IMAGE` + Set 1 `SAMPLER`, and
//!    writes all 4,096 pixels back into zero-copy host RAM via Set 0 `STORAGE_BUFFER`,
//!    while exercising UBO, UniformTexelBuffer, StorageTexelBuffer, StorageImage, and Null writes.
//! 2. `VulkanTexture::new` covering 2D-Array (mipmapped), Cube (mutable SRGB view),
//!    3D volume, and D32_SFLOAT_S8_UINT depth-stencil + stencil-aspect views.

use std::ffi::c_void;
use std::mem::size_of;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use victory_vulkan::shader::create_descriptor_buffer_compute_pipeline;
use victory_vulkan::{
    CommandRing, DescriptorBufferHeap, GpuBackend, TextureDesc, TextureKind, VulkanBackend,
    VulkanTexture, vk,
};

fn compile_glsl(path: &std::path::Path, out_name: &str) -> Vec<u32> {
    let spv_out = std::env::temp_dir().join(out_name);
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3"])
        .arg(path)
        .arg("-o")
        .arg(&spv_out)
        .status()
        .expect("glslangValidator must be installed");
    assert!(status.success(), "glslangValidator failed for {}", path.display());
    let spv_bytes = std::fs::read(&spv_out).expect("read SPIR-V");
    let _ = std::fs::remove_file(&spv_out);
    spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

#[test]
fn m5_dual_heap_descriptor_buffer_texture_sampling() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.has_descriptor_buffer && dev.caps.has_mutable_descriptor_type);

    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 256)
        .expect("res_heap");
    let samp_heap =
        DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 64).expect("samp_heap");
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing");

    let shader_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders/dual_heap_sample.comp");
    let spv = compile_glsl(&shader_src, "victory_vulkan_m5_dual_heap.spv");

    #[repr(C)]
    struct PushArgs {
        tex_slot: u32,
        samp_slot: u32,
        out_slot: u32,
        width: u32,
        height: u32,
    }

    let (layout, pipeline) = create_descriptor_buffer_compute_pipeline(
        &dev,
        &spv,
        "main",
        &[res_heap.set_layout, samp_heap.set_layout],
        size_of::<PushArgs>() as u32,
    )
    .expect("create_descriptor_buffer_compute_pipeline(dual heap) failed");

    let width = 64u32;
    let height = 64u32;
    let src_img_bytes = (width * height * 4) as usize;
    let out_vec4_bytes = (width * height * 16) as usize;
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let out_off = src_img_bytes.next_multiple_of(align);
    let total_bytes = (out_off + out_vec4_bytes).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);
    let host_u8 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total_bytes) };
    host_u8.fill(0);

    // Fill 64x64 RGBA8 checkerboard directly in host RAM.
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            let checker = ((x / 8) + (y / 8)) % 2 == 0;
            let px = if checker {
                [255u8, 64, 32, 255]
            } else {
                [16u8, 128, 255, 255]
            };
            host_u8[idx..idx + 4].copy_from_slice(&px);
        }
    }

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");
    let out_bda = backend
        .translate_gpu_address(raw_ptr as usize + out_off, out_vec4_bytes)
        .expect("out_bda");

    // Upload 64x64 texture straight from zero-copy host RAM -> VRAM.
    let tex = VulkanTexture::new_2d(
        dev.clone(),
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE,
    )
    .expect("VulkanTexture::new_2d failed");
    tex.upload_from_host_region(&region, 0, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("upload_from_host_region failed");

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    let sampler = unsafe { dev.device.create_sampler(&sampler_info, None) }.expect("create_sampler");

    // Populate ALL descriptor types in Set 0 (MUTABLE_EXT) + Set 1 (SAMPLER).
    res_heap
        .write_sampled_image(5, tex.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("write_sampled_image");
    res_heap
        .write_storage_buffer(17, out_bda, out_vec4_bytes as u64)
        .expect("write_storage_buffer");
    res_heap
        .write_uniform_buffer(21, out_bda, 256)
        .expect("write_uniform_buffer");
    res_heap
        .write_uniform_texel_buffer(22, out_bda, 256, vk::Format::R32_UINT)
        .expect("write_uniform_texel_buffer");
    res_heap
        .write_storage_texel_buffer(23, out_bda, 256, vk::Format::R32_UINT)
        .expect("write_storage_texel_buffer");
    res_heap
        .write_storage_image(24, tex.view, vk::ImageLayout::GENERAL)
        .expect("write_storage_image");
    res_heap.write_null(25).expect("write_null");
    samp_heap.write_sampler(3, sampler).expect("write_sampler");

    let args = PushArgs {
        tex_slot: 5,
        samp_slot: 3,
        out_slot: 17,
        width,
        height,
    };
    let pc = unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(&args).cast::<u8>(), size_of::<PushArgs>())
    };

    let t0 = Instant::now();
    ring.dispatch_dual_heap_compute_sync(
        pipeline,
        layout,
        &res_heap,
        &samp_heap,
        pc,
        [width.div_ceil(8), height.div_ceil(8), 1],
    )
    .expect("dispatch_dual_heap_compute_sync failed");
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let out_f32 = unsafe {
        std::slice::from_raw_parts(
            raw_ptr.cast::<u8>().add(out_off).cast::<f32>(),
            (width * height * 4) as usize,
        )
    };
    for y in 0..height {
        for x in 0..width {
            let p = ((y * width + x) * 4) as usize;
            let checker = ((x / 8) + (y / 8)) % 2 == 0;
            let exp = if checker {
                [1.0f32, 64.0 / 255.0, 32.0 / 255.0, 1.0]
            } else {
                [16.0 / 255.0, 128.0 / 255.0, 1.0, 1.0]
            };
            for c in 0..4 {
                assert!(
                    (out_f32[p + c] - exp[c]).abs() < 0.01,
                    "Mismatch at ({x},{y}) ch {c}: got {}, expected {}",
                    out_f32[p + c],
                    exp[c]
                );
            }
        }
    }

    println!(
        "M5 Dual-Heap DescriptorBuffer PASS: Set0[5=SAMPLED_IMAGE, 17=SSBO, 21=UBO, 22=UTB, 23=STB, 24=STORAGE_IMAGE, 25=NULL] + Set1[3=SAMPLER] sampled {0}/{0} pixels directly to zero-copy host RAM in {dt_ms:.2} ms!",
        width * height
    );

    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_sampler(sampler, None);
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
    }
    drop(tex);
    drop(backend.host_memory.forget(raw_ptr as usize));
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[test]
fn m5_texture_2d_array_cube_3d_and_depth_views() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 32)
        .expect("res_heap");

    // 1. 2D Array with 4 layers x 3 mips + single-layer/mip auxiliary view.
    let arr = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex2DArray,
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 3,
            array_layers: 4,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("2DArray texture failed");
    let slice_view = arr
        .create_subresource_view(
            vk::ImageViewType::TYPE_2D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 1,
                level_count: 1,
                base_array_layer: 2,
                layer_count: 1,
            },
        )
        .expect("2DArray slice view failed");
    res_heap
        .write_sampled_image(0, arr.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("write 2DArray");
    res_heap
        .write_sampled_image(1, slice_view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("write slice_view");

    // 2. Mutable Cube map (6 faces) with SRGB alias view.
    let cube = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Cube,
            width: 32,
            height: 32,
            depth: 1,
            mip_levels: 2,
            array_layers: 6,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: true,
        },
    )
    .expect("Cube texture failed");
    let cube_srgb_view = cube
        .create_subresource_view(
            vk::ImageViewType::CUBE,
            vk::Format::R8G8B8A8_SRGB,
            vk::ImageAspectFlags::COLOR,
            vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 2,
                base_array_layer: 0,
                layer_count: 6,
            },
        )
        .expect("Cube SRGB alias view failed");
    res_heap
        .write_sampled_image(2, cube_srgb_view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("write cube_srgb");

    // 3. 3D Volume texture (32x32x16).
    let vol = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: 32,
            height: 32,
            depth: 16,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("3D volume texture failed");
    res_heap
        .write_storage_image(3, vol.view, vk::ImageLayout::GENERAL)
        .expect("write 3D storage");

    // 4. Depth-Stencil D32_SFLOAT_S8_UINT + separate Stencil-only view.
    let ds = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex2D,
            width: 128,
            height: 128,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::D32_SFLOAT_S8_UINT,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("D32S8 texture failed");
    let stencil_view = ds
        .create_subresource_view(
            vk::ImageViewType::TYPE_2D,
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageAspectFlags::STENCIL,
            vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::STENCIL,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        )
        .expect("Stencil-only view failed");
    res_heap
        .write_sampled_image(4, ds.view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        .expect("write depth view");
    res_heap
        .write_sampled_image(5, stencil_view, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        .expect("write stencil view");

    println!(
        "M5 Multi-Dimensional VulkanTexture PASS: 2DArray(64x64x4,3mips), Mutable Cube(32x32x6,SRGB alias), 3D(32x32x16), and D32S8(depth+stencil views) all written to DescriptorBufferHeap!"
    );

    unsafe {
        dev.device.destroy_image_view(stencil_view, None);
        dev.device.destroy_image_view(cube_srgb_view, None);
        dev.device.destroy_image_view(slice_view, None);
    }
    drop(ds);
    drop(vol);
    drop(cube);
    drop(arr);
}
