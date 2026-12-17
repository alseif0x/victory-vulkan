//! Milestone M3 hardware integration tests on native Linux Vulkan 1.3/1.4:
//! 1. Real DXIL Compute shader compiled through `dxil-spirv` and executed directly
//!    against `DescriptorBufferHeap` + `HostMemoryPool` (zero-copy host RAM).
//! 2. Real `VK_EXT_mesh_shader` + real SM 6.6 `ResourceDescriptorHeap` DXIL Pixel
//!    shader rendered via `VK_KHR_dynamic_rendering` (0 `VkRenderPass`) and verified
//!    pixel-for-pixel via zero-copy readback to host RAM.
//! 3. Live X11 `VK_KHR_swapchain` presentation using `VK_KHR_dynamic_rendering`
//!    + `VK_EXT_mesh_shader` + real SM 6.6 DXIL Pixel shader.

use std::ffi::{CString, c_int, c_uint, c_ulong, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ash::vk;
use victory_vulkan::cmd::{CommandRing, MeshDrawParams};
use victory_vulkan::descriptors::DescriptorBufferHeap;
use victory_vulkan::shader::{
    CompileOptions, DxilConverter, MeshPipelineDesc, ShaderStage,
    create_descriptor_buffer_compute_pipeline, create_mesh_graphics_pipeline,
};
use victory_vulkan::swapchain::VulkanSwapchain;
use victory_vulkan::{GpuBackend, VulkanBackend, VulkanTexture};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn compile_glsl_to_spirv(path: &std::path::Path, out_name: &str) -> Vec<u32> {
    let spv_out = std::env::temp_dir().join(out_name);
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3"])
        .arg(path)
        .arg("-o")
        .arg(&spv_out)
        .status()
        .expect("glslangValidator must be installed");
    assert!(status.success(), "glslangValidator failed for {}", path.display());
    let spv_bytes = std::fs::read(&spv_out).expect("read compiled SPIR-V");
    let _ = std::fs::remove_file(&spv_out);
    assert_eq!(spv_bytes.len() % 4, 0);
    spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

#[test]
fn m3_dxil_compute_real_execution_on_descriptor_buffer() {
    let dxil_path = workspace_root()
        .join("third_party/dxil-spirv/shaders/asm/control-flow-frozen-loop-shared-merge-with-outer-loop.dxil");
    assert!(dxil_path.exists(), "Missing DXIL fixture: {}", dxil_path.display());

    let dxil_bytes = std::fs::read(&dxil_path).expect("read DXIL fixture");
    let opts = CompileOptions {
        bindless_tables: true,
        root_constant_words: 8,
    };
    let compiled = DxilConverter::compile_dxil_to_spirv_with_options(&dxil_bytes, &opts)
        .expect("dxil-spirv compilation failed");
    assert_eq!(compiled.stage, ShaderStage::Compute);

    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::STORAGE_BUFFER, 64)
        .expect("DescriptorBufferHeap::new failed");
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new failed");

    let (layout, pipeline) = create_descriptor_buffer_compute_pipeline(
        &dev,
        &compiled.words,
        &compiled.entry_point,
        &[heap.set_layout],
        32, // 8 root-constant u32 words
    )
    .expect("create_descriptor_buffer_compute_pipeline(DXIL) failed");

    // Allocate 2 page-aligned zero-copy host RAM buffers (4 KiB each):
    // - slot 7:  loop executes 2 iterations -> writes buf[6] = 0, buf[7] = 1, keeps buf[8] sentinel.
    // - slot 19: early-break path -> leaves buf[6] = 0xDEAD_BEEF untouched.
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let buf_bytes = align;
    let total_bytes = buf_bytes * 2;
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);

    let u32_per_buf = buf_bytes / 4;
    let mem = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u32>(), total_bytes / 4) };
    mem.fill(0);

    // Buffer A (slot 7): buf[0]=1 enters loop; buf[2..=4]=0 skips break; buf[5]=1 iterates twice.
    let buf_a = &mut mem[..u32_per_buf];
    buf_a[0] = 1;
    buf_a[5] = 1;
    buf_a[6] = 0xDEAD_BEEF;
    buf_a[7] = 0xDEAD_BEEF;
    buf_a[8] = 0xCAFE_BABE;

    // Buffer B (slot 19): buf[0]=1, buf[2]=1, buf[4]=0 -> immediate break on iteration 0.
    let buf_b = &mut mem[u32_per_buf..];
    buf_b[0] = 1;
    buf_b[2] = 1;
    buf_b[4] = 0;
    buf_b[6] = 0xDEAD_BEEF;

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");
    let bda_a = backend
        .translate_gpu_address(raw_ptr as usize, buf_bytes)
        .expect("bda_a");
    let bda_b = backend
        .translate_gpu_address(raw_ptr as usize + buf_bytes, buf_bytes)
        .expect("bda_b");

    heap.write_storage_buffer(7, bda_a, buf_bytes as u64)
        .expect("write slot 7");
    heap.write_storage_buffer(19, bda_b, buf_bytes as u64)
        .expect("write slot 19");

    // Dispatch 1: root constant 0 = slot 7.
    let rc_a: [u32; 8] = [7, 0, 0, 0, 0, 0, 0, 0];
    let rc_a_bytes = unsafe { std::slice::from_raw_parts(rc_a.as_ptr().cast::<u8>(), 32) };
    let t0 = Instant::now();
    ring.dispatch_descriptor_buffer_compute_sync(pipeline, layout, &heap, rc_a_bytes, [1, 1, 1])
        .expect("dispatch DXIL compute (slot 7) failed");
    let dt_a = t0.elapsed().as_secs_f64() * 1000.0;

    // Dispatch 2: root constant 0 = slot 19.
    let rc_b: [u32; 8] = [19, 0, 0, 0, 0, 0, 0, 0];
    let rc_b_bytes = unsafe { std::slice::from_raw_parts(rc_b.as_ptr().cast::<u8>(), 32) };
    ring.dispatch_descriptor_buffer_compute_sync(pipeline, layout, &heap, rc_b_bytes, [1, 1, 1])
        .expect("dispatch DXIL compute (slot 19) failed");

    assert_eq!(mem[6], 0, "DXIL compute slot 7 expected buf[6] == 0");
    assert_eq!(mem[7], 1, "DXIL compute slot 7 expected buf[7] == 1");
    assert_eq!(mem[8], 0xCAFE_BABE, "DXIL compute slot 7 corrupted sentinel");
    assert_eq!(
        mem[u32_per_buf + 6],
        0xDEAD_BEEF,
        "DXIL compute slot 19 should have broken early before writing buf[6]"
    );

    println!(
        "M3 Real DXIL Compute PASS: compiled via dxil-spirv ({} words), dispatched on DescriptorBufferHeap slots [7 & 19] in {dt_a:.2} ms directly over zero-copy host RAM!",
        compiled.words.len()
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
fn m3_mesh_shader_plus_real_sm66_dxil_pixel_dynamic_rendering() {
    let mesh_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders/fullscreen_triangle.mesh");
    let mesh_spv = compile_glsl_to_spirv(&mesh_src, "victory_vulkan_m3_mesh.spv");

    // Real SM 6.6 ResourceDescriptorHeap Pixel Shader from dxil-spirv test suite:
    //   idx = floatBitsToUint(heap[1][1]) >> 2;
    //   SV_Target = vec4(heap[0][idx]);
    let ps_path = workspace_root()
        .join("third_party/dxil-spirv/shaders/asm/cbv.no-legacy-cbuf-layout.sm66-heaps-single-alias.bc.dxil");
    assert!(ps_path.exists(), "Missing SM 6.6 DXIL PS fixture: {}", ps_path.display());
    let ps_dxil = std::fs::read(&ps_path).expect("read SM 6.6 DXIL PS");
    let ps_compiled = DxilConverter::compile_dxil_to_spirv_with_options(
        &ps_dxil,
        &CompileOptions {
            bindless_tables: false,
            root_constant_words: 8,
        },
    )
    .expect("dxil-spirv SM 6.6 PS failed");
    assert_eq!(ps_compiled.stage, ShaderStage::Pixel);

    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.has_mesh_shader, "GPU must support VK_EXT_mesh_shader");

    let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::STORAGE_BUFFER, 32)
        .expect("DescriptorBufferHeap::new failed");
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new failed");

    let (layout, pipeline) = create_mesh_graphics_pipeline(
        &dev,
        &MeshPipelineDesc {
            mesh_spirv: &mesh_spv,
            mesh_entry: "main",
            pixel_spirv: &ps_compiled.words,
            pixel_entry: &ps_compiled.entry_point,
            set_layouts: &[heap.set_layout],
            push_constant_bytes: 32,
            color_format: vk::Format::R8G8B8A8_UNORM,
        },
    )
    .expect("create_mesh_graphics_pipeline failed");

    let width = 128u32;
    let height = 128u32;
    let img_bytes = (width * height * 4) as usize;
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let cbv_bytes = 64 * 1024usize; // 64 KiB each for SM 6.6 BindlessCBV slots 0 & 1
    let readback_off = cbv_bytes * 2;
    let total_bytes = (readback_off + img_bytes).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);
    let host_u8 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total_bytes) };
    host_u8.fill(0);

    // Slot 0 (CBV float table): put 0.75f at float index 5.
    // Slot 1 (CBV index table): put byte offset (5 * 4 = 20u32) at dword index 1.
    let cbv0 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<f32>(), cbv_bytes / 4) };
    cbv0[5] = 0.75f32;
    let cbv1 = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>().add(cbv_bytes).cast::<u32>(), cbv_bytes / 4)
    };
    cbv1[1] = 5u32 * 4u32;

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");
    let bda0 = backend
        .translate_gpu_address(raw_ptr as usize, cbv_bytes)
        .expect("bda0");
    let bda1 = backend
        .translate_gpu_address(raw_ptr as usize + cbv_bytes, cbv_bytes)
        .expect("bda1");

    heap.write_storage_buffer(0, bda0, cbv_bytes as u64)
        .expect("write slot 0");
    heap.write_storage_buffer(1, bda1, cbv_bytes as u64)
        .expect("write slot 1");

    let tex = VulkanTexture::new_2d(
        dev.clone(),
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("VulkanTexture::new_2d failed");

    let zeros_pc = [0u8; 32];
    let t0 = Instant::now();
    ring.draw_mesh_to_texture_and_readback(
        &tex,
        &MeshDrawParams {
            pipeline,
            layout,
            heap: Some(&heap),
            push_constants: &zeros_pc,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            groups: [1, 1, 1],
        },
        &region,
        readback_off as u64,
    )
    .expect("draw_mesh_to_texture_and_readback failed");
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 0.75 * 255 = 191.25 -> 191 in RGBA8_UNORM across all 16,384 pixels!
    let readback = &host_u8[readback_off..readback_off + img_bytes];
    for (idx, px) in readback.as_chunks::<4>().0.iter().enumerate() {
        for (ch, &val) in px.iter().enumerate() {
            assert!(
                (val as i16 - 191).abs() <= 1,
                "Pixel {idx} ch {ch} mismatch: got {val}, expected ~191 (0.75f from SM 6.6 ResourceDescriptorHeap)"
            );
        }
    }

    println!(
        "M3 Mesh Shader + SM 6.6 DXIL Pixel PASS: vkCmdDrawMeshTasksEXT + dynamic_rendering ({width}x{height}) verified {0}/{0} pixels == RGBA(191,191,191,191) from zero-copy ResourceDescriptorHeap[0/1] in {dt_ms:.2} ms!",
        width * height
    );

    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
    }
    drop(tex);
    drop(backend.host_memory.forget(raw_ptr as usize));
    drop(region);
    unsafe { libc::free(raw_ptr) };
}

#[test]
fn m3_x11_swapchain_dynamic_rendering_present() {
    if std::env::var("DISPLAY").is_err() {
        println!("Skipping X11 swapchain test (DISPLAY is not set)");
        return;
    }

    // Dynamically load libX11.so.6 so the crate keeps zero hard X11 link dependencies.
    let lib_name = CString::new("libX11.so.6").unwrap();
    let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW) };
    if lib.is_null() {
        println!("Skipping X11 swapchain test (libX11.so.6 not available)");
        return;
    }

    type XOpenDisplayFn = unsafe extern "C" fn(*const i8) -> *mut c_void;
    type XDefaultScreenFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type XDefaultRootWindowFn = unsafe extern "C" fn(*mut c_void) -> c_ulong;
    type XCreateSimpleWindowFn = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> c_ulong;
    type XMapWindowFn = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type XFlushFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type XDestroyWindowFn = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type XCloseDisplayFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> T {
        let cname = CString::new(name).unwrap();
        let sym = unsafe { libc::dlsym(lib, cname.as_ptr()) };
        assert!(!sym.is_null(), "Missing X11 symbol {name}");
        unsafe { std::mem::transmute_copy(&sym) }
    }

    let x_open_display: XOpenDisplayFn = unsafe { load_sym(lib, "XOpenDisplay") };
    let x_default_screen: XDefaultScreenFn = unsafe { load_sym(lib, "XDefaultScreen") };
    let x_default_root: XDefaultRootWindowFn = unsafe { load_sym(lib, "XDefaultRootWindow") };
    let x_create_simple: XCreateSimpleWindowFn = unsafe { load_sym(lib, "XCreateSimpleWindow") };
    let x_map_window: XMapWindowFn = unsafe { load_sym(lib, "XMapWindow") };
    let x_flush: XFlushFn = unsafe { load_sym(lib, "XFlush") };
    let x_destroy_window: XDestroyWindowFn = unsafe { load_sym(lib, "XDestroyWindow") };
    let x_close_display: XCloseDisplayFn = unsafe { load_sym(lib, "XCloseDisplay") };

    let dpy = unsafe { x_open_display(std::ptr::null()) };
    if dpy.is_null() {
        println!("Skipping X11 swapchain test (XOpenDisplay returned null)");
        unsafe { libc::dlclose(lib) };
        return;
    }
    let _screen = unsafe { x_default_screen(dpy) };
    let root = unsafe { x_default_root(dpy) };
    let width = 320u32;
    let height = 240u32;
    let window = unsafe { x_create_simple(dpy, root, 0, 0, width, height, 0, 0, 0) };
    assert_ne!(window, 0, "XCreateSimpleWindow failed");
    unsafe {
        x_map_window(dpy, window);
        x_flush(dpy);
    }

    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.has_xlib_surface && dev.caps.has_swapchain);

    let mut swapchain = unsafe {
        VulkanSwapchain::from_xlib(
            dev.clone(),
            dpy.cast::<vk::Display>(),
            window as vk::Window,
            width,
            height,
        )
    }
    .expect("VulkanSwapchain::from_xlib failed");

    let mesh_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders/fullscreen_triangle.mesh");
    let mesh_spv = compile_glsl_to_spirv(&mesh_src, "victory_vulkan_m3_sc_mesh.spv");

    let ps_path = workspace_root()
        .join("third_party/dxil-spirv/shaders/asm/cbv.no-legacy-cbuf-layout.sm66-heaps-single-alias.bc.dxil");
    let ps_dxil = std::fs::read(&ps_path).expect("read SM 6.6 DXIL PS");
    let ps_compiled = DxilConverter::compile_dxil_to_spirv_with_options(
        &ps_dxil,
        &CompileOptions {
            bindless_tables: false,
            root_constant_words: 8,
        },
    )
    .expect("dxil-spirv SM 6.6 PS failed");

    let heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::STORAGE_BUFFER, 16)
        .expect("DescriptorBufferHeap::new failed");
    let (layout, pipeline) = create_mesh_graphics_pipeline(
        &dev,
        &MeshPipelineDesc {
            mesh_spirv: &mesh_spv,
            mesh_entry: "main",
            pixel_spirv: &ps_compiled.words,
            pixel_entry: &ps_compiled.entry_point,
            set_layouts: &[heap.set_layout],
            push_constant_bytes: 32,
            color_format: swapchain.format,
        },
    )
    .expect("create_mesh_graphics_pipeline(swapchain) failed");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let cbv_bytes = 64 * 1024usize;
    let total_bytes = (cbv_bytes * 2).next_multiple_of(align);
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total_bytes) }, 0);
    unsafe { std::ptr::write_bytes(raw_ptr.cast::<u8>(), 0, total_bytes) };
    let cbv0 = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<f32>(), cbv_bytes / 4) };
    cbv0[2] = 0.5f32;
    let cbv1 = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>().add(cbv_bytes).cast::<u32>(), cbv_bytes / 4)
    };
    cbv1[1] = 2u32 * 4u32;

    let region = unsafe { backend.register_host_memory(raw_ptr, total_bytes) }
        .expect("register_host_memory failed");
    heap.write_storage_buffer(
        0,
        backend.translate_gpu_address(raw_ptr as usize, cbv_bytes).unwrap(),
        cbv_bytes as u64,
    )
    .unwrap();
    heap.write_storage_buffer(
        1,
        backend
            .translate_gpu_address(raw_ptr as usize + cbv_bytes, cbv_bytes)
            .unwrap(),
        cbv_bytes as u64,
    )
    .unwrap();

    let zeros_pc = [0u8; 32];
    let t0 = Instant::now();
    for _ in 0..3 {
        swapchain
            .present_mesh_frame(&MeshDrawParams {
                pipeline,
                layout,
                heap: Some(&heap),
                push_constants: &zeros_pc,
                clear_color: [0.05, 0.05, 0.1, 1.0],
                groups: [1, 1, 1],
            })
            .expect("present_mesh_frame failed");
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "M3 X11 VK_KHR_swapchain PASS: presented 3 frames ({}x{}, {:?}, {} swapchain images) via VK_EXT_mesh_shader + SM 6.6 DXIL PS + VK_KHR_dynamic_rendering in {dt_ms:.2} ms!",
        swapchain.extent.width,
        swapchain.extent.height,
        swapchain.format,
        swapchain.images.len()
    );

    unsafe {
        let _ = dev.device.device_wait_idle();
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
    }
    drop(swapchain);
    drop(backend.host_memory.forget(raw_ptr as usize));
    drop(region);
    unsafe {
        libc::free(raw_ptr);
        x_destroy_window(dpy, window);
        x_close_display(dpy);
        libc::dlclose(lib);
    }
}
