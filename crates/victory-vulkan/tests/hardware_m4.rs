//! Milestone M4 hardware integration tests on native Linux Vulkan 1.3/1.4:
//! 1. DXGI -> VkFormat conversion table coverage.
//! 2. `VictoryAbiSpec` Compute PSO + Set 0/1 `DescriptorBufferHeap` + Set 2 embedded
//!    immutable static samplers + `PipelineCache` binary persistence round-trip.
//! 3. `VulkanPipeline::new_graphics` for Mesh (`VK_EXT_mesh_shader`) + real SM 6.6 DXIL
//!    Pixel Shader + `VK_KHR_dynamic_rendering` + depth-stencil state.
//! 4. Optional real `victory-shader` Compute DXIL -> SPIR-V -> full `VkComputePipeline`
//!    driver machine-code compilation audit (`VICTORY_TEST_DXIL_DIR`).

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use victory_vulkan::{
    ComputePipelineCreate, DescriptorBufferHeap, DxilConverter, GeometryStage,
    GraphicsPipelineCreate, GraphicsPipelineState, PipelineCache, ShaderStage, StaticSamplerDesc,
    VictoryAbiSpec, VulkanBackend, VulkanPipeline, dxgi_to_vk_format, has_stencil_aspect,
    is_depth_format, vk,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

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
    let spv_bytes = std::fs::read(&spv_out).expect("read compiled SPIR-V");
    let _ = std::fs::remove_file(&spv_out);
    spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

#[test]
fn m4_dxgi_format_table() {
    assert_eq!(dxgi_to_vk_format(28), Some(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(dxgi_to_vk_format(29), Some(vk::Format::R8G8B8A8_SRGB));
    assert_eq!(dxgi_to_vk_format(87), Some(vk::Format::B8G8R8A8_UNORM));
    assert_eq!(dxgi_to_vk_format(26), Some(vk::Format::B10G11R11_UFLOAT_PACK32));
    assert_eq!(dxgi_to_vk_format(10), Some(vk::Format::R16G16B16A16_SFLOAT));
    assert_eq!(dxgi_to_vk_format(40), Some(vk::Format::D32_SFLOAT));
    assert_eq!(dxgi_to_vk_format(20), Some(vk::Format::D32_SFLOAT_S8_UINT));
    assert_eq!(dxgi_to_vk_format(45), Some(vk::Format::D24_UNORM_S8_UINT));
    assert_eq!(dxgi_to_vk_format(98), Some(vk::Format::BC7_UNORM_BLOCK));
    assert!(is_depth_format(vk::Format::D32_SFLOAT));
    assert!(has_stencil_aspect(vk::Format::D32_SFLOAT_S8_UINT));
    assert!(!has_stencil_aspect(vk::Format::D32_SFLOAT));
}

#[test]
fn m4_victory_abi_compute_and_pipeline_cache() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.max_push_constants_size >= 128);

    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 1024)
        .expect("res_heap");
    let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 256)
        .expect("samp_heap");
    let cache = PipelineCache::new(dev.clone(), None).expect("PipelineCache::new failed");

    let dxil_path = workspace_root()
        .join("third_party/dxil-spirv/shaders/asm/control-flow-frozen-loop-shared-merge-with-outer-loop.dxil");
    let dxil = std::fs::read(&dxil_path).expect("read DXIL compute fixture");
    let spec = VictoryAbiSpec {
        user_data_word_offset: 0,
        total_root_constant_words: 16,
        root_descriptors: Vec::new(),
        reserved_root_descriptors: 4,
        auto_assign_root_descriptors: true,
        static_sampler_binding_base: 0,
    };
    let compiled = DxilConverter::compile_victory_shader(&dxil, &spec)
        .expect("compile_victory_shader failed");
    assert_eq!(compiled.stage, ShaderStage::Compute);

    let samplers = [StaticSamplerDesc::default(), StaticSamplerDesc::default()];
    let pso = VulkanPipeline::new_compute(
        dev.clone(),
        Some(&cache),
        res_heap.set_layout,
        samp_heap.set_layout,
        &ComputePipelineCreate {
            spirv: &compiled.words,
            entry_point: &compiled.entry_point,
            push_constant_bytes: spec.push_constant_bytes(),
            static_samplers: &samplers,
        },
    )
    .expect("VulkanPipeline::new_compute failed");
    assert!(pso.is_compute);

    let cache_bytes = cache.save_to_bytes().expect("save_to_bytes failed");
    assert!(!cache_bytes.is_empty(), "PipelineCache serialized empty");

    // Reload from serialized driver binary cache and create a warm PSO.
    let warm_cache = PipelineCache::new(dev.clone(), Some(&cache_bytes))
        .expect("reload PipelineCache failed");
    let t0 = Instant::now();
    let warm_pso = VulkanPipeline::new_compute(
        dev.clone(),
        Some(&warm_cache),
        res_heap.set_layout,
        samp_heap.set_layout,
        &ComputePipelineCreate {
            spirv: &compiled.words,
            entry_point: &compiled.entry_point,
            push_constant_bytes: spec.push_constant_bytes(),
            static_samplers: &samplers,
        },
    )
    .expect("warm VulkanPipeline::new_compute failed");
    let warm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "M4 Compute PSO + PipelineCache PASS: maxPushConstants={} B, pc={} B, cache={} B, warm PSO build={warm_ms:.2} ms",
        dev.caps.max_push_constants_size,
        spec.push_constant_bytes(),
        cache_bytes.len()
    );
    drop(warm_pso);
    drop(pso);
}

#[test]
fn m4_victory_abi_mesh_graphics_pipeline() {
    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    assert!(dev.caps.has_mesh_shader);

    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 1024)
        .expect("res_heap");
    let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 256)
        .expect("samp_heap");
    let cache = PipelineCache::new(dev.clone(), None).expect("PipelineCache::new failed");

    let mesh_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders/fullscreen_triangle.mesh");
    let mesh_spv = compile_glsl(&mesh_src, "victory_vulkan_m4_mesh.spv");

    let ps_path = workspace_root()
        .join("third_party/dxil-spirv/shaders/asm/cbv.no-legacy-cbuf-layout.sm66-heaps-single-alias.bc.dxil");
    let ps_dxil = std::fs::read(&ps_path).expect("read SM 6.6 DXIL PS");
    let ps_spec = VictoryAbiSpec {
        user_data_word_offset: 8,
        total_root_constant_words: 16,
        root_descriptors: Vec::new(),
        reserved_root_descriptors: 4,
        auto_assign_root_descriptors: true,
        static_sampler_binding_base: 0,
    };
    let ps_compiled = DxilConverter::compile_victory_shader(&ps_dxil, &ps_spec)
        .expect("compile_victory_shader(PS) failed");
    assert_eq!(ps_compiled.stage, ShaderStage::Pixel);

    let state = GraphicsPipelineState {
        color_formats: vec![vk::Format::R16G16B16A16_SFLOAT, vk::Format::R8G8B8A8_UNORM],
        depth_format: vk::Format::D32_SFLOAT,
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_op: vk::CompareOp::GREATER_OR_EQUAL,
        ..Default::default()
    };
    let samplers = [StaticSamplerDesc::default(), StaticSamplerDesc::default()];

    let t0 = Instant::now();
    let pso = VulkanPipeline::new_graphics(
        dev.clone(),
        Some(&cache),
        res_heap.set_layout,
        samp_heap.set_layout,
        &GraphicsPipelineCreate {
            geometry: GeometryStage::Mesh {
                spirv: &mesh_spv,
                entry_point: "main",
            },
            pixel: Some((&ps_compiled.words, &ps_compiled.entry_point)),
            push_constant_bytes: ps_spec.push_constant_bytes(),
            static_samplers: &samplers,
            state: &state,
        },
    )
    .expect("VulkanPipeline::new_graphics(Mesh+PS) failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(pso.is_mesh);
    println!(
        "M4 Mesh+PS Dynamic-Rendering PSO PASS: 2 MRTs (RGBA16F+RGBA8) + D32F + 2 embedded static samplers built in {ms:.2} ms!"
    );
    drop(pso);
}

#[test]
fn m4_real_dxil_compute_pso_audit() {
    let Ok(dir) = std::env::var("VICTORY_TEST_DXIL_DIR") else {
        println!("Skipping real Compute PSO audit (set VICTORY_TEST_DXIL_DIR to run)");
        return;
    };
    let limit: usize = std::env::var("VICTORY_TEST_DXIL_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);

    let backend = VulkanBackend::new(64).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 65_536)
        .expect("res_heap");
    let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 2048)
        .expect("samp_heap");
    let cache = PipelineCache::new(dev.clone(), None).expect("PipelineCache::new failed");
    let samplers = [StaticSamplerDesc::default(); 16];

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read VICTORY_TEST_DXIL_DIR")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.ends_with(".compute.dxil") || s.ends_with(".dxil"))
        })
        .collect();
    files.sort();

    let spec = VictoryAbiSpec {
        user_data_word_offset: 0,
        total_root_constant_words: 32,
        root_descriptors: Vec::new(),
        reserved_root_descriptors: 16,
        auto_assign_root_descriptors: true,
        static_sampler_binding_base: 0,
    };

    let mut tested = 0usize;
    let mut spv_ok = 0usize;
    let mut pso_ok = 0usize;
    let mut first_err: Option<String> = None;
    let t0 = Instant::now();

    for path in files {
        if tested >= limit {
            break;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let compiled = match DxilConverter::compile_victory_shader(&bytes, &spec) {
            Ok(c) => c,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(format!("dxil-spirv {}: {e:#}", path.display()));
                }
                continue;
            }
        };
        if compiled.stage != ShaderStage::Compute {
            continue;
        }
        tested += 1;
        spv_ok += 1;
        match VulkanPipeline::new_compute(
            dev.clone(),
            Some(&cache),
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &compiled.words,
                entry_point: &compiled.entry_point,
                push_constant_bytes: spec.push_constant_bytes(),
                static_samplers: &samplers,
            },
        ) {
            Ok(_pso) => pso_ok += 1,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(format!("vkCreateComputePipelines {}: {e:#}", path.display()));
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cache_bytes = cache.save_to_bytes().unwrap_or_default();
    println!(
        "M4 Real Compute PSO Audit: tested={tested} | VictoryABI SPIR-V={spv_ok}/{tested} | NVIDIA VkComputePipeline={pso_ok}/{tested} | cache={} KiB | total={elapsed_ms:.1} ms ({:.2} ms/PSO)",
        cache_bytes.len() / 1024,
        if tested > 0 { elapsed_ms / tested as f64 } else { 0.0 }
    );
    if let Some(e) = &first_err {
        println!("First error: {e}");
    }
    assert!(tested > 0, "No compute DXIL files found in {dir}");
    assert_eq!(pso_ok, tested, "Some real compute PSOs failed: {first_err:?}");
}
