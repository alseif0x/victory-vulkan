//! Milestone M5b hardware integration tests on native Linux Vulkan 1.3/1.4:
//! 1. Multi-slot async `CommandRing` + `CommandRecorder`:
//!    Records 6 back-to-back async frames through a 3-slot ring, each combining:
//!    - Pass 1: Compute dispatch via `VK_EXT_descriptor_buffer` writing zero-copy host RAM
//!    - Pass 2: Dynamic Rendering Vertex+Pixel indexed draw with depth test (`D32_SFLOAT`)
//!      proving near green quad (z=0.5) occludes far red quad (z=0.8) in the left scissor half
//!    - Pass 3: Dynamic Rendering `LOAD_OP::LOAD` + `VK_EXT_mesh_shader` overlay in the right
//!      scissor half, preserving left half pixels
//!    - Zero-copy image-to-host-RAM readback and verification across all 6 async frames.
//! 2. `VulkanSwapchain::acquire_next` + `CommandRecorder::blit_image` + `submit_with_semaphores`
//!    + `VulkanSwapchain::present` + `recreate` resize on a live X11 window.

use std::ffi::c_void;
use std::mem::size_of;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use victory_vulkan::shader::create_descriptor_buffer_compute_pipeline;
use victory_vulkan::{
    ColorAttachment, CommandRing, DepthAttachment, DescriptorBufferHeap, GeometryStage, GpuBackend,
    GraphicsPipelineCreate, GraphicsPipelineState, PipelineCache, TextureDesc, TextureKind,
    VulkanBackend, VulkanPipeline, VulkanSwapchain, VulkanTexture, vk,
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
    assert!(
        status.success(),
        "glslangValidator failed for {}",
        path.display()
    );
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
fn m5b_multipass_async_command_ring() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.has_descriptor_buffer && dev.caps.has_mesh_shader);

    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 256)
        .expect("res_heap");
    let samp_heap =
        DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 64).expect("samp_heap");
    let cache = PipelineCache::new(dev.clone(), None).expect("PipelineCache");
    let mut ring = CommandRing::with_slots(dev.clone(), 3).expect("CommandRing::with_slots");
    assert_eq!(ring.slot_count(), 3);

    let shaders_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let comp_spv = compile_glsl(
        &shaders_dir.join("desc_buf_compute.comp"),
        "victory_m5b_comp.spv",
    );
    let vert_spv = compile_glsl(
        &shaders_dir.join("indexed_quad.vert"),
        "victory_m5b_vert.spv",
    );
    let frag_spv = compile_glsl(
        &shaders_dir.join("solid_color.frag"),
        "victory_m5b_frag.spv",
    );
    let mesh_spv = compile_glsl(
        &shaders_dir.join("fullscreen_triangle.mesh"),
        "victory_m5b_mesh.spv",
    );

    // 1. Compute pipeline (DescriptorBuffer Set 0).
    let (comp_layout, comp_pso) = create_descriptor_buffer_compute_pipeline(
        &dev,
        &comp_spv,
        "main",
        &[res_heap.set_layout],
        16,
    )
    .expect("compute pipeline");

    // 2. Graphics Vertex+Pixel pipeline with depth test + vertex input (binding 0, vec3 pos).
    let blend = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let vs_state = GraphicsPipelineState {
        color_formats: vec![vk::Format::R8G8B8A8_UNORM],
        depth_format: vk::Format::D32_SFLOAT,
        stencil_format: vk::Format::UNDEFINED,
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        polygon_mode: vk::PolygonMode::FILL,
        cull_mode: vk::CullModeFlags::NONE,
        front_face: vk::FrontFace::CLOCKWISE,
        depth_clamp_enable: false,
        depth_bias_enable: false,
        depth_bias_constant_factor: 0.0,
        depth_bias_clamp: 0.0,
        depth_bias_slope_factor: 0.0,
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_op: vk::CompareOp::LESS_OR_EQUAL,
        depth_bounds_test_enable: false,
        stencil_test_enable: false,
        stencil_front: vk::StencilOpState::default(),
        stencil_back: vk::StencilOpState::default(),
        blend_attachments: vec![blend],
        vertex_bindings: vec![
            vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(12)
                .input_rate(vk::VertexInputRate::VERTEX),
        ],
        vertex_attributes: vec![
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0),
        ],
        dynamic_vertex_stride: false,
        sample_count: vk::SampleCountFlags::TYPE_1,
    };
    let vs_pso = VulkanPipeline::new_graphics(
        dev.clone(),
        Some(&cache),
        res_heap.set_layout,
        samp_heap.set_layout,
        &GraphicsPipelineCreate {
            geometry: GeometryStage::Vertex {
                spirv: &vert_spv,
                entry_point: "main",
            },
            pixel: Some((&frag_spv, "main")),
            push_constant_bytes: 16,
            static_samplers: &[],
            state: &vs_state,
        },
    )
    .expect("vs_pso");

    // 3. Mesh+Pixel pipeline (fullscreen_triangle.mesh outputs location 0 vec4 color!).
    let ms_state = GraphicsPipelineState {
        depth_format: vk::Format::UNDEFINED,
        depth_test_enable: false,
        depth_write_enable: false,
        vertex_bindings: Vec::new(),
        vertex_attributes: Vec::new(),
        ..vs_state
    };
    let ms_pso = VulkanPipeline::new_graphics(
        dev.clone(),
        Some(&cache),
        res_heap.set_layout,
        samp_heap.set_layout,
        &GraphicsPipelineCreate {
            geometry: GeometryStage::Mesh {
                spirv: &mesh_spv,
                entry_point: "main",
            },
            pixel: Some((&frag_spv, "main")),
            push_constant_bytes: 16,
            static_samplers: &[],
            state: &ms_state,
        },
    )
    .expect("ms_pso");

    // Allocate zero-copy host RAM for: compute output, vertex buffer, index buffer, pixel readback.
    let width = 128u32;
    let height = 128u32;
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let comp_count = 1024usize;
    let comp_bytes = comp_count * 4;
    let vb_off = comp_bytes.next_multiple_of(align);
    let ib_off = (vb_off + 256).next_multiple_of(align);
    let readback_off = (ib_off + 256).next_multiple_of(align);
    let readback_bytes = (width * height * 4) as usize;
    let total_bytes = (readback_off + readback_bytes).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) },
        0
    );
    let host_u8 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total_bytes) };
    host_u8.fill(0);
    // Initialize compute buffer with 0..comp_count so 6 async frames adding 100 produce i + 600.
    let comp_init = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u32>(), comp_count) };
    for (i, slot) in comp_init.iter_mut().enumerate() {
        *slot = i as u32;
    }

    // Vertices: 0..4 = near quad at z=0.5, 4..8 = far quad at z=0.8.
    let verts: [[f32; 3]; 8] = [
        [-1.0, -1.0, 0.5],
        [1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
        [-1.0, 1.0, 0.5],
        [-1.0, -1.0, 0.8],
        [1.0, -1.0, 0.8],
        [1.0, 1.0, 0.8],
        [-1.0, 1.0, 0.8],
    ];
    let vb_bytes = unsafe {
        std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), size_of::<[[f32; 3]; 8]>())
    };
    host_u8[vb_off..vb_off + vb_bytes.len()].copy_from_slice(vb_bytes);

    let indices: [u16; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let ib_bytes = unsafe {
        std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), size_of::<[u16; 12]>())
    };
    host_u8[ib_off..ib_off + ib_bytes.len()].copy_from_slice(ib_bytes);

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory");
    let comp_bda = backend
        .translate_gpu_address(raw_ptr as usize, comp_bytes)
        .expect("comp_bda");
    res_heap
        .write_storage_buffer(7, comp_bda, comp_bytes as u64)
        .expect("write_storage_buffer");

    // Create color + depth targets.
    let color_tex = VulkanTexture::new_2d(
        dev.clone(),
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("color_tex");
    let depth_tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex2D,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            mutable_format: false,
        },
    )
    .expect("depth_tex");

    let color_sub = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let depth_sub = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .level_count(1)
        .layer_count(1);
    let full_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    let left_scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: width / 2,
            height,
        },
    };
    let right_scissor = vk::Rect2D {
        offset: vk::Offset2D {
            x: (width / 2) as i32,
            y: 0,
        },
        extent: vk::Extent2D {
            width: width / 2,
            height,
        },
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };

    let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    let orange: [f32; 4] = [1.0, 0.5, 0.0, 1.0];
    let green_bytes: [u8; 16] = unsafe { std::mem::transmute(green) };
    let red_bytes: [u8; 16] = unsafe { std::mem::transmute(red) };
    let orange_bytes: [u8; 16] = unsafe { std::mem::transmute(orange) };

    // Submit 6 back-to-back async frames through the 3-slot ring.
    let t0 = Instant::now();
    let mut last_val = 0u64;
    for _frame_idx in 1u32..=6 {
        let mut rec = ring.begin().expect("ring.begin");

        // Pass 1: Compute into zero-copy host RAM via DescriptorBufferHeap (in-place +100).
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, comp_pso);
        rec.bind_resource_heap(vk::PipelineBindPoint::COMPUTE, comp_layout, &res_heap)
            .expect("bind_resource_heap");
        let comp_pc = [7u32, 7u32, comp_count as u32, 100u32];
        rec.push_victory_abi(comp_layout, vk::ShaderStageFlags::COMPUTE, &[], &comp_pc)
            .expect("push_victory_abi");
        rec.dispatch((comp_count as u32).div_ceil(256), 1, 1);
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::VERTEX_INPUT
                | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                | vk::AccessFlags2::HOST_READ,
        );

        // Transition color & depth targets for dynamic rendering.
        rec.image_barrier(
            color_tex.image,
            color_sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        rec.image_barrier(
            depth_tex.image,
            depth_sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );

        // Pass 2: Dynamic Rendering Vertex+Pixel + Index Buffer + Depth Test (left half).
        rec.begin_rendering(
            full_area,
            &[ColorAttachment::clear(color_tex.view, [0.0, 0.0, 0.25, 1.0])],
            Some(&DepthAttachment::clear(depth_tex.view, 1.0, false)),
        );
        rec.set_viewport(viewport);
        rec.set_scissor(left_scissor);
        rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        rec.bind_graphics_pipeline(&vs_pso);
        rec.bind_vertex_buffers(0, &[region.buffer], &[vb_off as u64]);
        rec.bind_index_buffer(region.buffer, ib_off as u64, vk::IndexType::UINT16);
        // Near green quad at z=0.5.
        rec.push_constants(
            vs_pso.layout,
            vk::ShaderStageFlags::ALL_GRAPHICS,
            0,
            &green_bytes,
        );
        rec.draw_indexed(6, 1, 0, 0, 0);
        // Far red quad at z=0.8 (must be rejected by depth test!).
        rec.push_constants(
            vs_pso.layout,
            vk::ShaderStageFlags::ALL_GRAPHICS,
            0,
            &red_bytes,
        );
        rec.draw_indexed(6, 1, 6, 0, 0);
        rec.end_rendering();

        // Pass 3: Dynamic Rendering LOAD_OP::LOAD + VK_EXT_mesh_shader (right half).
        rec.begin_rendering(
            full_area,
            &[ColorAttachment::load(color_tex.view)],
            None,
        );
        rec.set_viewport(viewport);
        rec.set_scissor(right_scissor);
        rec.bind_graphics_pipeline(&ms_pso);
        rec.push_constants(
            ms_pso.layout,
            vk::ShaderStageFlags::ALL_GRAPHICS,
            0,
            &orange_bytes,
        );
        rec.draw_mesh_tasks(1, 1, 1).expect("draw_mesh_tasks");
        rec.end_rendering();

        // Copy rendered texture directly into zero-copy host RAM.
        rec.image_barrier(
            color_tex.image,
            color_sub,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(readback_off as u64)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        rec.copy_image_to_buffer(
            color_tex.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            region.buffer,
            &[copy],
        );
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );

        last_val = rec.submit().expect("async submit failed");
    }
    ring.wait(last_val).expect("ring.wait");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Verify Pass 1 compute results (frame 6: seed = 600).
    let comp_out = unsafe { std::slice::from_raw_parts(raw_ptr.cast::<u32>(), comp_count) };
    for (i, &v) in comp_out.iter().enumerate() {
        assert_eq!(v, 600 + i as u32, "compute mismatch at {i}");
    }

    // Verify Pass 2 left-half pixel (x=16, y=64): MUST be pure green (red quad depth-rejected!).
    let px_at = |x: u32, y: u32| -> [u8; 4] {
        let idx = readback_off + ((y * width + x) * 4) as usize;
        [host_u8[idx], host_u8[idx + 1], host_u8[idx + 2], host_u8[idx + 3]]
    };
    let left_px = px_at(16, 64);
    assert_eq!(
        left_px,
        [0, 255, 0, 255],
        "left half should be green (depth test rejected far red quad)"
    );

    // Verify Pass 3 right-half pixel (x=96, y=64): exact orange from mesh shader + push constant.
    let right_px = px_at(96, 64);
    assert!(
        right_px[0] == 255
            && (127..=128).contains(&right_px[1])
            && right_px[2] == 0
            && right_px[3] == 255,
        "right half should be orange [255, 127..128, 0, 255] from mesh shader, got {right_px:?}"
    );
    println!(
        "[M5b] 6 async multi-pass frames (Compute + Depth-Tested Indexed VS/PS + Load-Op Mesh/PS) \
         through 3-slot ring in {elapsed_ms:.2} ms | left={left_px:?} right={right_px:?}"
    );

    unsafe {
        dev.device.destroy_pipeline(comp_pso, None);
        dev.device.destroy_pipeline_layout(comp_layout, None);
    }
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[cfg(target_os = "linux")]
#[test]
fn m5b_swapchain_acquire_blit_present_and_recreate() {
    if std::env::var_os("DISPLAY").is_none() {
        println!("[M5b] Skipping live X11 swapchain test (no DISPLAY)");
        return;
    }

    #[link(name = "X11")]
    unsafe extern "C" {
        fn XOpenDisplay(display_name: *const std::ffi::c_char) -> *mut c_void;
        fn XDefaultScreen(display: *mut c_void) -> i32;
        fn XRootWindow(display: *mut c_void, screen: i32) -> u64;
        fn XCreateSimpleWindow(
            display: *mut c_void,
            parent: u64,
            x: i32,
            y: i32,
            width: u32,
            height: u32,
            border_width: u32,
            border: u64,
            background: u64,
        ) -> u64;
        fn XMapWindow(display: *mut c_void, window: u64) -> i32;
        fn XFlush(display: *mut c_void) -> i32;
        fn XDestroyWindow(display: *mut c_void, window: u64) -> i32;
        fn XCloseDisplay(display: *mut c_void) -> i32;
    }

    let dpy = unsafe { XOpenDisplay(std::ptr::null()) };
    assert!(!dpy.is_null(), "XOpenDisplay failed");
    let screen = unsafe { XDefaultScreen(dpy) };
    let root = unsafe { XRootWindow(dpy, screen) };
    let win = unsafe { XCreateSimpleWindow(dpy, root, 0, 0, 256, 256, 0, 0, 0) };
    unsafe {
        XMapWindow(dpy, win);
        XFlush(dpy);
    }

    let backend = VulkanBackend::new(16).expect("VulkanBackend");
    let dev = backend.device.clone();
    let mut ring = CommandRing::with_slots(dev.clone(), 3).expect("CommandRing");
    let mut sc = unsafe { VulkanSwapchain::from_xlib(dev.clone(), dpy.cast(), win, 256, 256) }
        .expect("VulkanSwapchain::from_xlib");

    let src = VulkanTexture::new_2d(
        dev.clone(),
        256,
        256,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("src texture");

    let sub = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);

    let t0 = Instant::now();
    for i in 0..4u32 {
        if i == 3 {
            sc.recreate(320, 240).expect("swapchain recreate");
        }
        let acq = sc.acquire_next().expect("acquire_next");
        let mut rec = ring.begin().expect("ring.begin");

        // Clear source texture to a dynamic color.
        rec.image_barrier(
            src.image,
            sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        rec.begin_rendering(
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 256,
                    height: 256,
                },
            },
            &[ColorAttachment::clear(
                src.view,
                [0.1 * i as f32, 0.7, 0.3, 1.0],
            )],
            None,
        );
        rec.end_rendering();

        // Blit source texture -> acquired swapchain image and transition to PRESENT_SRC_KHR.
        rec.image_barrier(
            src.image,
            sub,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        rec.image_barrier(
            acq.image,
            sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let blit = vk::ImageBlit::default()
            .src_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: 256,
                    y: 256,
                    z: 1,
                },
            ])
            .dst_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: acq.extent.width as i32,
                    y: acq.extent.height as i32,
                    z: 1,
                },
            ]);
        rec.blit_image(
            src.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            acq.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[blit],
            vk::Filter::LINEAR,
        );
        rec.image_barrier(
            acq.image,
            sub,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::NONE,
        );

        let _val = rec
            .submit_with_semaphores(
                Some((acq.image_available, vk::PipelineStageFlags2::TRANSFER)),
                Some((acq.render_finished, vk::PipelineStageFlags2::TRANSFER)),
            )
            .expect("submit_with_semaphores");
        let _ = sc
            .present(acq.image_index, acq.render_finished)
            .expect("swapchain.present");
    }
    ring.wait_idle().expect("ring.wait_idle");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[M5b] Live X11 VulkanSwapchain acquire+blit+present+recreate: 4 frames in {ms:.2} ms (final extent={}x{})",
        sc.extent.width, sc.extent.height
    );

    drop(sc);
    drop(src);
    drop(ring);
    unsafe {
        XDestroyWindow(dpy, win);
        XCloseDisplay(dpy);
    }
}

#[test]
fn hardware_plane_compositor_blends_overlay_over_base() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend");
    let dev = backend.device.clone();
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing");
    let mut comp = victory_vulkan::PlaneCompositor::new(dev.clone(), vk::Format::R8G8B8A8_UNORM)
        .expect("PlaneCompositor");

    let base = VulkanTexture::new_2d(
        dev.clone(),
        32,
        32,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
    )
    .expect("base");
    let over = VulkanTexture::new_2d(
        dev.clone(),
        64,
        64,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
    )
    .expect("over");
    let out = VulkanTexture::new_2d(
        dev.clone(),
        32,
        32,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("out");

    let sub = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);

    // Clear base = (1.0, 0.0, 0.0, 1.0) and premultiplied overlay = (0.0, 0.5, 0.0, 0.5).
    // Expected composite = o.rgb + s.rgb * (1 - o.a) = (0.5, 0.5, 0.0, 1.0) ~= (128, 128, 0, 255).
    let mut rec = ring.begin().expect("begin");
    for (img, view, w, h, col) in [
        (base.image, base.view, 32, 32, [1.0, 0.0, 0.0, 1.0]),
        (over.image, over.view, 64, 64, [0.0, 0.5, 0.0, 0.5]),
    ] {
        rec.image_barrier(
            img,
            sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        rec.begin_rendering(
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: w, height: h },
            },
            &[ColorAttachment::clear(view, col)],
            None,
        );
        rec.end_rendering();
        rec.image_barrier(
            img,
            sub,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
    }
    rec.image_barrier(
        out.image,
        sub,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    comp.compose(
        &mut rec,
        out.view,
        vk::Extent2D {
            width: 32,
            height: 32,
        },
        Some(base.view),
        [0.0, 0.0, 1.0, 1.0],
        Some(over.view),
        [0.0, 0.0, 1.0, 1.0],
    );
    rec.image_barrier(
        out.image,
        sub,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let total_bytes = (32usize * 32 * 4).next_multiple_of(align);
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) },
        0
    );
    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory");
    let copy = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: 32,
            height: 32,
            depth: 1,
        });
    rec.copy_image_to_buffer(
        out.image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        region.buffer,
        &[copy],
    );
    rec.host_readback_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
    );
    rec.submit().expect("submit");
    ring.wait_idle().expect("wait_idle");

    let buf = unsafe { std::slice::from_raw_parts(raw_ptr.cast::<u8>(), 32 * 32 * 4) };
    let px = [buf[0], buf[1], buf[2], buf[3]];
    drop(region);
    unsafe { libc::free(raw_ptr) };
    assert!(
        (px[0] as i32 - 128).abs() <= 2
            && (px[1] as i32 - 128).abs() <= 2
            && px[2] <= 2
            && px[3] == 255,
        "unexpected blended pixel: {px:?}"
    );
}
