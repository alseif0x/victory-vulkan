//! Milestone M14 hardware integration tests on native Linux Vulkan 1.3/1.4:
//! Verifies [`VulkanRtEngine`], `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`,
//! and `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` inside our `MUTABLE_EXT`
//! `VK_EXT_descriptor_buffer` heap end-to-end on real RTX hardware:
//! - Triangle BLAS build + `ALLOW_COMPACTION` + `query_compacted_size` + `COMPACT` & `CLONE`
//! - Procedural AABB BLAS build (for `VETO_BOX` procedural intersection)
//! - TLAS build with 64-byte `VkAccelerationStructureInstanceKHR` records
//! - Real `GL_EXT_ray_query` compute shader tracing rays through the bindless
//!   `DescriptorBufferHeap` (hit, miss, cull-mask / compacted-BLAS hit, AABB candidate).

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::{
    AS_STORAGE_ALIGN, AabbGeometryDesc, BlasBatchItem, BlasGeometryInput, CommandRing,
    ComputePipelineCreate, DecodeParams, DescriptorBufferHeap, LeavesParams, PipelineCache,
    RecordsParams, RtBuffer, RtCompactionQueryPool, RtScratchRing, SealParams, TextureDesc,
    TextureKind, TriangleGeometryDesc, VulkanBackend, VulkanPipeline, VulkanRtEngine,
    VulkanRtHelpers, VulkanTexture, default_compile_caps, pack_instance_desc, pack_seal_bottom,
    pack_seal_copy, pack_seal_row, rt_helpers, vk,
};

const RAY_QUERY_GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require

layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas[];

struct RayInput {
    vec4 origin_tmin;
    vec4 dir_tmax;
    uint cull_mask;
    uint tlas_slot;
    uint pad0;
    uint pad1;
};

struct RayResult {
    uint status;     // 0 = miss, 1 = triangle hit, 2 = aabb candidate
    uint custom_id;
    uint prim_id;
    uint pad0;
    float t_hit;
    float bary_u;
    float bary_v;
    float pad1;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RayInBuf {
    RayInput rays[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer RayOutBuf {
    RayResult results[];
};

layout(push_constant) uniform Push {
    RayInBuf in_buf;
    RayOutBuf out_buf;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    RayInput r = pc.in_buf.rays[idx];

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas[nonuniformEXT(r.tlas_slot)],
        gl_RayFlagsNoneEXT,
        r.cull_mask,
        r.origin_tmin.xyz,
        r.origin_tmin.w,
        r.dir_tmax.xyz,
        r.dir_tmax.w
    );

    uint status = 0u;
    uint custom_id = 0u;
    uint prim_id = 0u;
    float t_hit = -1.0;
    float bary_u = 0.0;
    float bary_v = 0.0;

    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionAABBEXT) {
            status = 2u;
            custom_id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            prim_id = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            t_hit = 0.0;
            rayQueryTerminateEXT(rq);
            break;
        }
    }

    if (status == 0u &&
        rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        status = 1u;
        custom_id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        prim_id = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        t_hit = rayQueryGetIntersectionTEXT(rq, true);
        vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        bary_u = b.x;
        bary_v = b.y;
    }

    pc.out_buf.results[idx] = RayResult(status, custom_id, prim_id, 0u, t_hit, bary_u, bary_v, 0.0);
}
"#;

const RAY_QUERY_PRIMITIVE_CULLING_GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_flags_primitive_culling : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require

layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas[];

struct RayInput {
    vec4 origin_tmin;
    vec4 dir_tmax;
    uint cull_mask;
    uint tlas_slot;
    uint ray_flags;
    uint pad1;
};

struct RayResult {
    uint status;     // 0 = miss, 1 = triangle hit, 2 = aabb candidate
    uint custom_id;
    uint prim_id;
    uint pad0;
    float t_hit;
    float bary_u;
    float bary_v;
    float pad1;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RayInBuf {
    RayInput rays[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer RayOutBuf {
    RayResult results[];
};

layout(push_constant) uniform Push {
    RayInBuf in_buf;
    RayOutBuf out_buf;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    RayInput r = pc.in_buf.rays[idx];

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas[nonuniformEXT(r.tlas_slot)],
        r.ray_flags,
        r.cull_mask,
        r.origin_tmin.xyz,
        r.origin_tmin.w,
        r.dir_tmax.xyz,
        r.dir_tmax.w
    );

    uint status = 0u;
    uint custom_id = 0u;
    uint prim_id = 0u;
    float t_hit = -1.0;
    float bary_u = 0.0;
    float bary_v = 0.0;

    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionAABBEXT) {
            status = 2u;
            custom_id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            prim_id = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            t_hit = 0.0;
            rayQueryTerminateEXT(rq);
            break;
        }
    }

    if (status == 0u &&
        rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        status = 1u;
        custom_id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        prim_id = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        t_hit = rayQueryGetIntersectionTEXT(rq, true);
        vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        bary_u = b.x;
        bary_v = b.y;
    }

    pc.out_buf.results[idx] = RayResult(status, custom_id, prim_id, 0u, t_hit, bary_u, bary_v, 0.0);
}
"#;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn compile_glsl_compute_spv(src: &str) -> Vec<u32> {
    let dir = std::env::temp_dir();
    let uniq = format!(
        "victory_m14_{}_{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let glsl_path = dir.join(format!("{uniq}.comp"));
    let spv_path = dir.join(format!("{uniq}.spv"));
    std::fs::write(&glsl_path, src).expect("write temp glsl");
    let out = Command::new("glslangValidator")
        .args([
            "-V",
            "--target-env",
            "vulkan1.3",
            "-o",
            spv_path.to_str().unwrap(),
            glsl_path.to_str().unwrap(),
        ])
        .output()
        .expect("glslangValidator must be installed");
    assert!(
        out.status.success(),
        "glslangValidator failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", spv_path.to_str().unwrap()])
        .output()
        .expect("spirv-val");
    assert!(
        val.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&val.stderr)
    );
    let bytes = std::fs::read(&spv_path).expect("read spv");
    let _ = std::fs::remove_file(&glsl_path);
    let _ = std::fs::remove_file(&spv_path);
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Ensures `OpCapability RayTraversalPrimitiveCullingKHR` (4478) is present in a
/// SPIR-V module (matching `dxil-spirv`'s unconditional emission for RayQuery shaders)
/// and re-validates the patched binary with `spirv-val --target-env vulkan1.3`.
fn inject_ray_traversal_primitive_culling_capability(spv: &[u32]) -> Vec<u32> {
    const OP_CAPABILITY: u32 = (2u32 << 16) | 17u32;
    const CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR: u32 = 4478u32;
    assert!(spv.len() >= 5 && spv[0] == 0x0723_0203, "invalid SPIR-V header");

    let mut has_cap = false;
    let mut i = 5usize;
    while i < spv.len() {
        let word_count = (spv[i] >> 16) as usize;
        let opcode = spv[i] & 0xFFFF;
        assert!(word_count > 0 && i + word_count <= spv.len());
        if opcode == 17 && word_count == 2 && spv[i + 1] == CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR {
            has_cap = true;
            break;
        }
        if opcode != 17 {
            break;
        }
        i += word_count;
    }

    let mut out = Vec::with_capacity(spv.len() + 2);
    if has_cap {
        out.extend_from_slice(spv);
    } else {
        out.extend_from_slice(&spv[..i]);
        out.push(OP_CAPABILITY);
        out.push(CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR);
        out.extend_from_slice(&spv[i..]);
    }

    // Validate the patched SPIR-V with spirv-val.
    let dir = std::env::temp_dir();
    let uniq = format!(
        "victory_m14_cull_{}_{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let spv_path = dir.join(format!("{uniq}.spv"));
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&spv_path, &bytes).expect("write patched spv");
    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", spv_path.to_str().unwrap()])
        .output()
        .expect("spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        val.status.success(),
        "spirv-val failed on RayTraversalPrimitiveCullingKHR module:\n{}",
        String::from_utf8_lossy(&val.stderr)
    );
    out
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RayInput {
    origin_tmin: [f32; 4],
    dir_tmax: [f32; 4],
    cull_mask: u32,
    tlas_slot: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RayResult {
    status: u32,
    custom_id: u32,
    prim_id: u32,
    pad0: u32,
    t_hit: f32,
    bary_u: f32,
    bary_v: f32,
    pad1: f32,
}

#[test]
fn m14_hardware_ray_query_blas_tlas_compact_and_aabb() {
    let backend = match VulkanBackend::new(64) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M14 RT test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    assert!(
        dev.caps.has_acceleration_structure,
        "GPU '{}' lacks VK_KHR_acceleration_structure",
        dev.caps.device_name
    );
    assert!(
        dev.caps.has_ray_query,
        "GPU '{}' lacks VK_KHR_ray_query",
        dev.caps.device_name
    );
    assert!(dev.caps.acceleration_structure_descriptor_size > 0);
    eprintln!(
        "M14 RT hardware: gpu='{}' as_desc_size={} scratch_align={}",
        dev.caps.device_name,
        dev.caps.acceleration_structure_descriptor_size,
        dev.caps.min_acceleration_structure_scratch_offset_alignment
    );

    let rt = VulkanRtEngine::new(dev.clone()).expect("VulkanRtEngine::new");
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");
    let mut scratch = RtScratchRing::new(dev.clone(), 4 << 20).expect("RtScratchRing");

    // 1. Triangle vertices at z = 0: (0,0,0), (4,0,0), (0,4,0)
    let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
    let indices: [u32; 3] = [0, 1, 2];
    let vbuf = RtBuffer::new_host_visible(
        dev.clone(),
        256,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("vbuf");
    let ibuf = RtBuffer::new_host_visible(
        dev.clone(),
        256,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("ibuf");
    vbuf.write_bytes(0, unsafe {
        std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts))
    })
    .unwrap();
    ibuf.write_bytes(0, unsafe {
        std::slice::from_raw_parts(
            indices.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&indices),
        )
    })
    .unwrap();

    // 2. Procedural AABB (`VETO_BOX`-style) at [-2,-2,-2]..[2,2,2]
    let aabb: [f32; 6] = [-2.0, -2.0, -2.0, 2.0, 2.0, 2.0];
    let aabb_buf = RtBuffer::new_host_visible(
        dev.clone(),
        256,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("aabb_buf");
    aabb_buf
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(aabb.as_ptr().cast::<u8>(), std::mem::size_of_val(&aabb))
        })
        .unwrap();

    let tri_geom = [TriangleGeometryDesc {
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_bda: vbuf.device_address,
        vertex_stride: 12,
        max_vertex: 2,
        index_type: vk::IndexType::UINT32,
        index_bda: ibuf.device_address,
        transform_bda: 0,
        primitive_count: 1,
        opaque: true,
        no_duplicate_any_hit: false,
    }];
    let aabb_geom = [AabbGeometryDesc {
        aabb_bda: aabb_buf.device_address,
        stride: 24,
        primitive_count: 1,
        opaque: false,
        no_duplicate_any_hit: false,
    }];

    let blas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    let tri_sizes = rt
        .query_blas_triangle_sizes(&tri_geom, blas_flags)
        .expect("tri sizes");
    let aabb_sizes = rt
        .query_blas_aabb_sizes(&aabb_geom, vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .expect("aabb sizes");

    let blas_tri = rt
        .create_blas(tri_sizes.acceleration_structure_size)
        .expect("create blas_tri");
    let blas_aabb = rt
        .create_blas(aabb_sizes.acceleration_structure_size)
        .expect("create blas_aabb");

    {
        scratch.reset();
        let s0 = scratch.alloc(tri_sizes.build_scratch_size).expect("scratch0");
        let s1 = scratch.alloc(aabb_sizes.build_scratch_size).expect("scratch1");
        let mut rec = ring.begin().expect("begin");
        rt.cmd_build_blas_triangles(&mut rec, &blas_tri, None, &tri_geom, s0, blas_flags);
        rt.cmd_build_blas_aabbs(
            &mut rec,
            &blas_aabb,
            &aabb_geom,
            s1,
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        );
        VulkanRtEngine::cmd_barrier_build_to_build(&mut rec);
        rec.submit_and_wait().expect("build BLASes");
    }

    // 3. Test query_compacted_size + COMPACT + CLONE!
    let compacted_bytes = rt
        .query_compacted_size(&mut ring, &blas_tri)
        .expect("query_compacted_size");
    assert!(
        compacted_bytes > 0 && compacted_bytes <= blas_tri.size,
        "unexpected compacted size {compacted_bytes} vs {}",
        blas_tri.size
    );
    let blas_compact = rt.create_blas(compacted_bytes).expect("create blas_compact");
    let blas_clone = rt.create_blas(compacted_bytes).expect("create blas_clone");
    {
        let mut rec = ring.begin().expect("begin copy");
        rt.cmd_copy(
            &mut rec,
            &blas_tri,
            &blas_compact,
            vk::CopyAccelerationStructureModeKHR::COMPACT,
        );
        VulkanRtEngine::cmd_barrier_build_to_build(&mut rec);
        rt.cmd_copy(
            &mut rec,
            &blas_compact,
            &blas_clone,
            vk::CopyAccelerationStructureModeKHR::CLONE,
        );
        VulkanRtEngine::cmd_barrier_build_to_build(&mut rec);
        rec.submit_and_wait().expect("compact+clone");
    }

    // 4. Build TLAS with 3 instances:
    //  - Inst 0: blas_tri at z = 0, custom_id = 0x42, mask = 0x01
    //  - Inst 1: blas_clone (compacted+cloned!) translated to z = -3, custom_id = 0x77, mask = 0x02
    //  - Inst 2: blas_aabb at origin, custom_id = 0x99, mask = 0x04
    let instances = [
        pack_instance_desc(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            0x42,
            0x01,
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
            blas_tri.device_address,
        ),
        pack_instance_desc(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -3.0]],
            0x77,
            0x02,
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
            blas_clone.device_address,
        ),
        pack_instance_desc(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            0x99,
            0x04,
            0,
            vk::GeometryInstanceFlagsKHR::empty(),
            blas_aabb.device_address,
        ),
    ];
    let inst_buf = RtBuffer::new_host_visible(
        dev.clone(),
        512,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("inst_buf");
    inst_buf
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&instances),
            )
        })
        .unwrap();

    let tlas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    let tlas_sizes = rt
        .query_tlas_sizes(instances.len() as u32, tlas_flags)
        .expect("tlas sizes");
    let tlas = rt
        .create_tlas(tlas_sizes.acceleration_structure_size)
        .expect("create tlas");
    {
        scratch.reset();
        let s_tlas = scratch.alloc(tlas_sizes.build_scratch_size).expect("scratch tlas");
        let mut rec = ring.begin().expect("begin tlas");
        rt.cmd_build_tlas(
            &mut rec,
            &tlas,
            None,
            inst_buf.device_address,
            instances.len() as u32,
            s_tlas,
            tlas_flags,
        );
        VulkanRtEngine::cmd_barrier_build_to_trace(&mut rec);
        rec.submit_and_wait().expect("build TLAS");
    }

    // 5. Write TLAS directly into MUTABLE_EXT DescriptorBufferHeap at slot 7!
    let tlas_slot = 7u32;
    backend
        .resource_heap
        .write_acceleration_structure(tlas_slot, tlas.device_address)
        .expect("write_acceleration_structure");
    let samp_heap =
        DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 16).expect("samp_heap");

    // 6. Compile & run real GL_EXT_ray_query compute pipeline through bindless Set 0!
    let spv = compile_glsl_compute_spv(RAY_QUERY_GLSL);
    let pso = VulkanPipeline::new_compute(
        dev.clone(),
        None,
        backend.resource_heap.set_layout,
        samp_heap.set_layout,
        &ComputePipelineCreate {
            spirv: &spv,
            entry_point: "main",
            push_constant_bytes: 16,
            static_samplers: &[],
        },
    )
    .expect("new_compute(ray_query)");

    let ray_in = RtBuffer::new_host_visible(dev.clone(), 512, vk::BufferUsageFlags::STORAGE_BUFFER)
        .expect("ray_in");
    let ray_out =
        RtBuffer::new_host_visible(dev.clone(), 512, vk::BufferUsageFlags::STORAGE_BUFFER)
            .expect("ray_out");

    let rays = [
        // Ray 0: (1, 1, 5) -> -Z hits Inst 0 at z=0 (t=5.0, bary=(0.25, 0.25))
        RayInput {
            origin_tmin: [1.0, 1.0, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0x01,
            tlas_slot,
            pad0: 0,
            pad1: 0,
        },
        // Ray 1: (10, 10, 5) -> -Z misses everything
        RayInput {
            origin_tmin: [10.0, 10.0, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0x01,
            tlas_slot,
            pad0: 0,
            pad1: 0,
        },
        // Ray 2: (1, 1, 5) -> -Z with mask 0x02 skips Inst 0 and hits compacted+cloned Inst 1 at z=-3 (t=8.0)
        RayInput {
            origin_tmin: [1.0, 1.0, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0x02,
            tlas_slot,
            pad0: 0,
            pad1: 0,
        },
        // Ray 3: (0, 0, 5) -> -Z with mask 0x04 hits procedural AABB Inst 2 (custom_id = 0x99)
        RayInput {
            origin_tmin: [0.0, 0.0, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0x04,
            tlas_slot,
            pad0: 0,
            pad1: 0,
        },
    ];
    ray_in
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(rays.as_ptr().cast::<u8>(), std::mem::size_of_val(&rays))
        })
        .unwrap();

    let mut pc = [0u8; 16];
    pc[0..8].copy_from_slice(&ray_in.device_address.to_le_bytes());
    pc[8..16].copy_from_slice(&ray_out.device_address.to_le_bytes());

    {
        let mut rec = ring.begin().expect("begin trace");
        rec.bind_descriptor_heaps(
            vk::PipelineBindPoint::COMPUTE,
            pso.layout,
            &backend.resource_heap,
            &samp_heap,
        )
        .expect("bind_descriptor_heaps");
        rec.bind_compute_pipeline(&pso);
        rec.push_constants(pso.layout, vk::ShaderStageFlags::ALL, 0, &pc);
        rec.dispatch(1, 1, 1);
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        rec.submit_and_wait().expect("submit ray query");
    }

    let results = unsafe { std::slice::from_raw_parts(ray_out.mapped.cast::<RayResult>(), 4) };
    eprintln!("M14 RayQuery results: {results:#?}");

    // Ray 0: hit Inst 0
    assert_eq!(results[0].status, 1, "Ray 0 must hit triangle");
    assert_eq!(results[0].custom_id, 0x42);
    assert_eq!(results[0].prim_id, 0);
    assert!((results[0].t_hit - 5.0).abs() < 1e-3, "t={}", results[0].t_hit);
    assert!((results[0].bary_u - 0.25).abs() < 1e-3);
    assert!((results[0].bary_v - 0.25).abs() < 1e-3);

    // Ray 1: miss
    assert_eq!(results[1].status, 0, "Ray 1 must miss");

    // Ray 2: hit compacted + cloned Inst 1
    assert_eq!(results[2].status, 1, "Ray 2 must hit compacted+cloned BLAS");
    assert_eq!(results[2].custom_id, 0x77);
    assert!((results[2].t_hit - 8.0).abs() < 1e-3, "t={}", results[2].t_hit);

    // Ray 3: hit procedural AABB Inst 2
    assert_eq!(results[3].status, 2, "Ray 3 must hit procedural AABB");
    assert_eq!(results[3].custom_id, 0x99);
}

#[test]
fn m14_pooled_as_async_compaction_and_primitive_culling() {
    let backend = match VulkanBackend::new(64) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M14 pooled/culling RT test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    assert!(
        dev.caps.has_acceleration_structure,
        "GPU '{}' lacks VK_KHR_acceleration_structure",
        dev.caps.device_name
    );
    assert!(
        dev.caps.has_ray_query,
        "GPU '{}' lacks VK_KHR_ray_query",
        dev.caps.device_name
    );
    assert!(
        dev.caps.has_ray_traversal_primitive_culling,
        "GPU '{}' lacks VK_KHR_ray_tracing_pipeline::rayTraversalPrimitiveCulling",
        dev.caps.device_name
    );

    let rt = VulkanRtEngine::new(dev.clone()).expect("VulkanRtEngine::new");
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");
    let mut scratch = RtScratchRing::new(dev.clone(), 4 << 20).expect("RtScratchRing");

    // 1. Place triangle vertices, indices, and procedural AABB inside a zero-copy
    //    HostMemoryPool imported region (verifying ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR).
    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let host_len = align.max(65536).next_multiple_of(align);
    let mut host_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let rc = unsafe { libc::posix_memalign(&mut host_ptr, align, host_len) };
    assert_eq!(rc, 0, "posix_memalign failed");
    assert!(!host_ptr.is_null());

    // RAII guard so host memory is freed only AFTER the Vulkan HostImportRegion is dropped.
    struct HostBufGuard(*mut std::ffi::c_void);
    impl Drop for HostBufGuard {
        fn drop(&mut self) {
            unsafe { libc::free(self.0) };
        }
    }
    let _host_guard = HostBufGuard(host_ptr);

    let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
    let indices: [u32; 3] = [0, 1, 2];
    let aabb: [f32; 6] = [-2.0, -2.0, -2.0, 2.0, 2.0, 2.0];
    let v_off = 0usize;
    let i_off = 256usize;
    let a_off = 512usize;
    unsafe {
        std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, host_len);
        std::ptr::copy_nonoverlapping(
            verts.as_ptr().cast::<u8>(),
            host_ptr.cast::<u8>().add(v_off),
            std::mem::size_of_val(&verts),
        );
        std::ptr::copy_nonoverlapping(
            indices.as_ptr().cast::<u8>(),
            host_ptr.cast::<u8>().add(i_off),
            std::mem::size_of_val(&indices),
        );
        std::ptr::copy_nonoverlapping(
            aabb.as_ptr().cast::<u8>(),
            host_ptr.cast::<u8>().add(a_off),
            std::mem::size_of_val(&aabb),
        );
    }

    let host_region = unsafe {
        backend
            .host_memory
            .import_host_range(host_ptr, host_len)
            .expect("import_host_range with AS build input usage")
    };

    let tri_geom = [TriangleGeometryDesc {
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_bda: host_region.device_address + v_off as u64,
        vertex_stride: 12,
        max_vertex: 2,
        index_type: vk::IndexType::UINT32,
        index_bda: host_region.device_address + i_off as u64,
        transform_bda: 0,
        primitive_count: 1,
        opaque: true,
        no_duplicate_any_hit: true,
    }];
    let aabb_geom = [AabbGeometryDesc {
        aabb_bda: host_region.device_address + a_off as u64,
        stride: 24,
        primitive_count: 1,
        opaque: false,
        no_duplicate_any_hit: true,
    }];

    let blas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    let tri_sizes = rt
        .query_blas_triangle_sizes(&tri_geom, blas_flags)
        .expect("tri sizes");
    let aabb_sizes = rt
        .query_blas_aabb_sizes(&aabb_geom, blas_flags)
        .expect("aabb sizes");

    // 2. Allocate ONE shared 4 MiB AS pool buffer and sub-allocate uncompacted BLASes inside it.
    let as_pool = RtBuffer::new_as_pool(dev.clone(), 4 << 20).expect("RtBuffer::new_as_pool");
    let mut pool_cursor = 0u64;
    let mut suballoc = |bytes: u64| -> (u64, u64) {
        let aligned_size = bytes.max(AS_STORAGE_ALIGN).next_multiple_of(AS_STORAGE_ALIGN);
        let offset = pool_cursor.next_multiple_of(AS_STORAGE_ALIGN);
        assert!(offset + aligned_size <= as_pool.size, "AS pool exhausted");
        pool_cursor = offset + aligned_size;
        (offset, aligned_size)
    };

    let (tri_raw_off, tri_raw_sz) = suballoc(tri_sizes.acceleration_structure_size);
    let (aabb_raw_off, aabb_raw_sz) = suballoc(aabb_sizes.acceleration_structure_size);
    let blas_tri_raw = rt
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            as_pool.buffer,
            tri_raw_off,
            tri_raw_sz,
        )
        .expect("create pooled blas_tri_raw");
    let blas_aabb_raw = rt
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            as_pool.buffer,
            aabb_raw_off,
            aabb_raw_sz,
        )
        .expect("create pooled blas_aabb_raw");

    // 3. Build both pooled BLASes and record async batched compacted-size queries in RtCompactionQueryPool.
    let compaction_queries =
        RtCompactionQueryPool::new(dev.clone(), 512).expect("RtCompactionQueryPool::new");
    let build_seq = {
        scratch.reset();
        let s0 = scratch.alloc(tri_sizes.build_scratch_size).expect("scratch0");
        let s1 = scratch.alloc(aabb_sizes.build_scratch_size).expect("scratch1");
        let mut rec = ring.begin().expect("begin pooled build");
        compaction_queries.cmd_reset_range(&rec, 0, 2);
        VulkanRtEngine::cmd_barrier_compute_to_as_build(&mut rec);
        rt.cmd_build_blas_triangles_handle(
            &mut rec,
            blas_tri_raw.handle,
            None,
            &tri_geom,
            s0,
            blas_flags,
        );
        rt.cmd_build_blas_aabbs_handle(
            &mut rec,
            blas_aabb_raw.handle,
            &aabb_geom,
            s1,
            blas_flags,
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);
        compaction_queries.cmd_write_compacted_size(&rec, blas_tri_raw.handle, 0);
        compaction_queries.cmd_write_compacted_size(&rec, blas_aabb_raw.handle, 1);
        rec.submit().expect("async submit BLAS build + compaction queries")
    };

    // Wait on timeline semaphore, then read compacted sizes non-blockingly!
    ring.wait(build_seq).expect("wait build_seq");
    assert!(ring.completed_value().expect("completed_value") >= build_seq);
    let compacted_sizes = compaction_queries
        .read_compacted_sizes(0, 2)
        .expect("read_compacted_sizes");
    assert_eq!(compacted_sizes.len(), 2);
    assert!(
        compacted_sizes[0] > 0 && compacted_sizes[0] <= blas_tri_raw.size,
        "unexpected compacted tri size {} vs {}",
        compacted_sizes[0],
        blas_tri_raw.size
    );
    assert!(
        compacted_sizes[1] > 0 && compacted_sizes[1] <= blas_aabb_raw.size,
        "unexpected compacted aabb size {} vs {}",
        compacted_sizes[1],
        blas_aabb_raw.size
    );
    eprintln!(
        "M14 pooled async compaction: tri {} -> {} B, aabb {} -> {} B",
        blas_tri_raw.size, compacted_sizes[0], blas_aabb_raw.size, compacted_sizes[1]
    );

    // 4. Compact into SECOND pooled offsets inside the SAME `as_pool` buffer, then build a pooled TLAS.
    let (tri_cmp_off, tri_cmp_sz) = suballoc(compacted_sizes[0]);
    let (aabb_cmp_off, aabb_cmp_sz) = suballoc(compacted_sizes[1]);
    let blas_tri_compact = rt
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            as_pool.buffer,
            tri_cmp_off,
            tri_cmp_sz,
        )
        .expect("create pooled blas_tri_compact");
    let blas_aabb_compact = rt
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            as_pool.buffer,
            aabb_cmp_off,
            aabb_cmp_sz,
        )
        .expect("create pooled blas_aabb_compact");

    let instances = [
        pack_instance_desc(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            0x11,
            0xFF,
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
            blas_tri_compact.device_address,
        ),
        pack_instance_desc(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            0x22,
            0xFF,
            0,
            vk::GeometryInstanceFlagsKHR::empty(),
            blas_aabb_compact.device_address,
        ),
    ];
    let inst_buf = RtBuffer::new_host_visible(
        dev.clone(),
        512,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("inst_buf");
    inst_buf
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&instances),
            )
        })
        .unwrap();

    let tlas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    let tlas_sizes = rt
        .query_tlas_sizes(instances.len() as u32, tlas_flags)
        .expect("tlas sizes");
    let (tlas_off, tlas_sz) = suballoc(tlas_sizes.acceleration_structure_size);
    let tlas_pooled = rt
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            as_pool.buffer,
            tlas_off,
            tlas_sz,
        )
        .expect("create pooled tlas");

    {
        scratch.reset();
        let s_tlas = scratch.alloc(tlas_sizes.build_scratch_size).expect("scratch tlas");
        let mut rec = ring.begin().expect("begin compact + tlas");
        rt.cmd_copy_handle(
            &mut rec,
            blas_tri_raw.handle,
            blas_tri_compact.handle,
            vk::CopyAccelerationStructureModeKHR::COMPACT,
        );
        rt.cmd_copy_handle(
            &mut rec,
            blas_aabb_raw.handle,
            blas_aabb_compact.handle,
            vk::CopyAccelerationStructureModeKHR::COMPACT,
        );
        VulkanRtEngine::cmd_barrier_build_to_build(&mut rec);
        rt.cmd_build_tlas_handle(
            &mut rec,
            tlas_pooled.handle,
            None,
            inst_buf.device_address,
            instances.len() as u32,
            s_tlas,
            tlas_flags,
        );
        VulkanRtEngine::cmd_barrier_build_to_trace(&mut rec);
        rec.submit_and_wait().expect("compact + pooled TLAS build");
    }

    // Dropping raw uncompacted pooled handles destroys ONLY those VkAccelerationStructureKHR handles;
    // the shared `as_pool` buffer and compacted BLASes / pooled TLAS remain valid!
    drop(blas_tri_raw);
    drop(blas_aabb_raw);

    // 5. Compile a RayQuery shader explicitly declaring `OpCapability RayTraversalPrimitiveCullingKHR`
    //    (matching `dxil-spirv`'s unconditional emission) and verify primitive culling flags work on GPU!
    let base_spv = compile_glsl_compute_spv(RAY_QUERY_PRIMITIVE_CULLING_GLSL);
    let spv = inject_ray_traversal_primitive_culling_capability(&base_spv);
    let tlas_slot = 9u32;
    backend
        .resource_heap
        .write_acceleration_structure(tlas_slot, tlas_pooled.device_address)
        .expect("write pooled TLAS descriptor");
    let samp_heap =
        DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 16).expect("samp_heap");
    let pso = VulkanPipeline::new_compute(
        dev.clone(),
        None,
        backend.resource_heap.set_layout,
        samp_heap.set_layout,
        &ComputePipelineCreate {
            spirv: &spv,
            entry_point: "main",
            push_constant_bytes: 16,
            static_samplers: &[],
        },
    )
    .expect("new_compute with OpCapability RayTraversalPrimitiveCullingKHR");

    const RAY_FLAG_SKIP_TRIANGLES: u32 = 0x100;
    const RAY_FLAG_SKIP_AABB: u32 = 0x200;

    let ray_in = RtBuffer::new_host_visible(dev.clone(), 512, vk::BufferUsageFlags::STORAGE_BUFFER)
        .expect("ray_in");
    let ray_out =
        RtBuffer::new_host_visible(dev.clone(), 512, vk::BufferUsageFlags::STORAGE_BUFFER)
            .expect("ray_out");

    // All rays cast from (0.5, 0.5, 5) along -Z where BOTH the triangle (z=0) and AABB ([-2..2]^3) overlap.
    let rays = [
        // Ray 0: SkipAABB -> must hit compacted pooled triangle (0x11) at t = 5.0
        RayInput {
            origin_tmin: [0.5, 0.5, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0xFF,
            tlas_slot,
            pad0: RAY_FLAG_SKIP_AABB,
            pad1: 0,
        },
        // Ray 1: SkipTriangles -> must hit compacted pooled AABB candidate (0x22)
        RayInput {
            origin_tmin: [0.5, 0.5, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0xFF,
            tlas_slot,
            pad0: RAY_FLAG_SKIP_TRIANGLES,
            pad1: 0,
        },
        // Ray 2: SkipTriangles | SkipAABB -> must miss both primitives (status = 0)
        RayInput {
            origin_tmin: [0.5, 0.5, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0xFF,
            tlas_slot,
            pad0: RAY_FLAG_SKIP_TRIANGLES | RAY_FLAG_SKIP_AABB,
            pad1: 0,
        },
        // Ray 3: SkipAABB off-axis miss
        RayInput {
            origin_tmin: [10.0, 10.0, 5.0, 0.001],
            dir_tmax: [0.0, 0.0, -1.0, 100.0],
            cull_mask: 0xFF,
            tlas_slot,
            pad0: RAY_FLAG_SKIP_AABB,
            pad1: 0,
        },
    ];
    ray_in
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(rays.as_ptr().cast::<u8>(), std::mem::size_of_val(&rays))
        })
        .unwrap();

    let mut pc = [0u8; 16];
    pc[0..8].copy_from_slice(&ray_in.device_address.to_le_bytes());
    pc[8..16].copy_from_slice(&ray_out.device_address.to_le_bytes());

    {
        let mut rec = ring.begin().expect("begin culling trace");
        rec.bind_descriptor_heaps(
            vk::PipelineBindPoint::COMPUTE,
            pso.layout,
            &backend.resource_heap,
            &samp_heap,
        )
        .expect("bind_descriptor_heaps");
        rec.bind_compute_pipeline(&pso);
        rec.push_constants(pso.layout, vk::ShaderStageFlags::ALL, 0, &pc);
        rec.dispatch(1, 1, 1);
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        rec.submit_and_wait().expect("submit culling ray query");
    }

    let results = unsafe { std::slice::from_raw_parts(ray_out.mapped.cast::<RayResult>(), 4) };
    eprintln!("M14 pooled/culling RayQuery results: {results:#?}");

    assert_eq!(results[0].status, 1, "Ray 0 (SkipAABB) must hit triangle");
    assert_eq!(results[0].custom_id, 0x11);
    assert!((results[0].t_hit - 5.0).abs() < 1e-3, "t={}", results[0].t_hit);

    assert_eq!(
        results[1].status, 2,
        "Ray 1 (SkipTriangles) must hit procedural AABB"
    );
    assert_eq!(results[1].custom_id, 0x22);

    assert_eq!(
        results[2].status, 0,
        "Ray 2 (SkipTriangles|SkipAABB) must miss all primitives"
    );
    assert_eq!(results[3].status, 0, "Ray 3 off-axis must miss");

    // Cleanly detach imported host region before `_host_guard` frees host_ptr.
    let _ = backend.host_memory.forget(host_ptr as usize);
    drop(host_region);
}

#[test]
fn m14_rt_helpers_decode_records_leaves_and_seal() {
    let backend = match VulkanBackend::new(64) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M14 RT helpers test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let cache = PipelineCache::new(dev.clone(), None).expect("PipelineCache::new");
    let helpers =
        VulkanRtHelpers::with_cache(dev.clone(), Some(&cache)).expect("VulkanRtHelpers::with_cache");
    // Also verify default constructor without cache creates all pipelines cleanly.
    let _helpers_nocache = VulkanRtHelpers::new(dev.clone()).expect("VulkanRtHelpers::new");
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");

    let host_buf = |size: u64| {
        RtBuffer::new_host_visible(
            dev.clone(),
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )
        .expect("RtBuffer::new_host_visible")
    };
    let write_u32s = |buf: &RtBuffer, byte_off: usize, words: &[u32]| {
        let bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        buf.write_bytes(byte_off, bytes).unwrap();
    };
    let read_u32s = |buf: &RtBuffer, byte_off: usize, count: usize| -> Vec<u32> {
        unsafe {
            std::slice::from_raw_parts(buf.mapped.add(byte_off).cast::<u32>(), count).to_vec()
        }
    };

    // =========================================================================
    // 1. rt_decode: cluster stream (bit-16 base, flip, BAD_STREAM, BAD_INDEX),
    //    plain 16-bit (at 2-byte-aligned src=2) & 32-bit indices, and quantized
    //    positions (all axis orders + exact NoContraction non-fused rounding).
    // =========================================================================
    {
        // Build cluster stream at title byte 0:
        //   2 groups: group 0 base=0, group 1 base=0x1_0005 (bit 16 in dword 0 bit 14)
        //   5 triangles, entries = 0x1_0005 + 10
        let base1 = 0x1_0005u32;
        let num_entries = base1 + 10;
        let mut entries = vec![0u16; num_entries as usize];
        entries[0] = 10;
        entries[1] = 20;
        entries[2] = 30;
        entries[5] = 999; // >= vertex_count(500) -> BAD_INDEX
        entries[(base1 + 1) as usize] = 60;
        entries[(base1 + 2) as usize] = 50;
        entries[(base1 + 4) as usize] = 40;

        let tris: [(u32, [u32; 3]); 5] = [
            (0, [0, 1, 2]),   // valid -> [10, 20, 30] (flipped: [30, 20, 10])
            (1, [4, 2, 1]),   // valid group 1 -> [40, 50, 60] (flipped: [60, 50, 40])
            (2, [0, 1, 2]),   // invalid group >= 2 -> BAD_STREAM
            (1, [0, 1, 10]),  // entry base1+10 >= num_entries -> BAD_STREAM
            (0, [0, 1, 5]),   // vertex 999 >= 500 -> BAD_INDEX
        ];

        let mut stream_bytes = Vec::new();
        let mut put_u32 = |w: u32| stream_bytes.extend_from_slice(&w.to_le_bytes());
        put_u32(0x8000_0002); // 2 groups, bit 31 set
        put_u32(tris.len() as u32);
        put_u32(num_entries);
        for base in [0u32, base1] {
            put_u32(0x00AB_0000 | (((base >> 16) & 1) << 14) | 0x0123);
            put_u32(0x0077_0000 | (base & 0xFFFF));
            put_u32(0x007F_F7FF);
            put_u32(0x0000_0802);
        }
        for &(g, [a, b, c]) in &tris {
            put_u32((g << 21) | (c << 14) | (b << 7) | a);
        }
        for &e in &entries {
            stream_bytes.extend_from_slice(&e.to_le_bytes());
        }
        while !stream_bytes.len().is_multiple_of(4) {
            stream_bytes.push(0);
        }

        let plain16_off = stream_bytes.len() + 2; // intentionally 2-byte aligned (mod 4 == 2)!
        let plain32_off = (plain16_off + 16).next_multiple_of(4);
        let quant_base_off = (plain32_off + 32).next_multiple_of(4);
        let title_size = (quant_base_off + 4 * 64 + 256) as u64;

        let title_buf = host_buf(title_size);
        let jobs_buf = host_buf(4096);
        let decoded_buf = host_buf(4096);
        let verdicts_buf = host_buf(256);
        unsafe {
            std::ptr::write_bytes(title_buf.mapped, 0, title_size as usize);
            std::ptr::write_bytes(decoded_buf.mapped, 0xEE, 4096);
            std::ptr::write_bytes(verdicts_buf.mapped, 0, 256);
        }

        title_buf.write_bytes(0, &stream_bytes).unwrap();
        // Plain 16-bit indices at plain16_off (2 tris = 6 u16s)
        let p16: [u16; 6] = [3, 7, 11, 4, 20, 1]; // 20 >= vertex_count(20) -> BAD_INDEX
        let p16_bytes: Vec<u8> = p16.iter().flat_map(|v| v.to_le_bytes()).collect();
        title_buf.write_bytes(plain16_off, &p16_bytes).unwrap();
        // Plain 32-bit indices at plain32_off (1 tri)
        write_u32s(&title_buf, plain32_off, &[100, 200, 300]);

        // 4 quantized headers + 1 vertex each (stride 8):
        // orders 0, 1, 2 with d0=0x1234_5678, d1=0x0102_ABCD; plus order 2 non-fused rounding check.
        let write_quant = |slot: usize, base: [f32; 3], order: u32, scale: [f32; 3], d0: u32, d1: u32| {
            let off = quant_base_off + slot * 64;
            let words = [
                base[0].to_bits(),
                base[1].to_bits(),
                base[2].to_bits(),
                order,
                scale[0].to_bits(),
                scale[1].to_bits(),
                scale[2].to_bits(),
                0,
                d0,
                d1,
            ];
            write_u32s(&title_buf, off, &words);
        };
        let q_base = [10.0f32, -20.0, 0.5];
        let q_scale = [0.25f32, 1.0 / 1024.0, 3.0];
        let (q_d0, q_d1) = (0x1234_5678u32, 0x0102_ABCDu32);
        write_quant(0, q_base, 0, q_scale, q_d0, q_d1);
        write_quant(1, q_base, 1, q_scale, q_d0, q_d1);
        write_quant(2, q_base, 2, q_scale, q_d0, q_d1);
        // Exact non-fused rounding case from rt_decode.rs:1597-1603:
        let odd_base = [-(0x10_0001 as f32), 0.0, 0.0];
        let odd_scale = [1.0 + f32::EPSILON, 1.0, 1.0];
        write_quant(3, odd_base, 2, odd_scale, 0x10_0001 << 8, 0);

        let items: [[u32; rt_helpers::DECODE_ITEM_WORDS]; 8] = [
            // 0: clusters unflipped -> dst 0, cell 0
            [
                rt_helpers::DECODE_MODE_CLUSTERS,
                0,
                0,
                0,
                0,
                5,
                500,
                2,
                num_entries,
                5,
                0,
                0,
            ],
            // 1: clusters flipped -> dst 64, cell 1
            [
                rt_helpers::DECODE_MODE_CLUSTERS | (1 << 8),
                0,
                64,
                1,
                0,
                5,
                500,
                2,
                num_entries,
                5,
                0,
                0,
            ],
            // 2: plain 16-bit at 2-byte aligned offset -> dst 128, cell 2
            [
                rt_helpers::DECODE_MODE_PLAIN | (2 << 16),
                plain16_off as u32,
                128,
                2,
                0,
                2,
                20,
                0,
                0,
                0,
                0,
                0,
            ],
            // 3: plain 32-bit -> dst 160, cell 3
            [
                rt_helpers::DECODE_MODE_PLAIN | (4 << 16),
                plain32_off as u32,
                160,
                3,
                0,
                1,
                400,
                0,
                0,
                0,
                0,
                0,
            ],
            // 4..7: quantized positions -> dst 192, 204, 216, 228
            [rt_helpers::DECODE_MODE_POSITIONS, quant_base_off as u32, 192, 0, 0, 1, 1, 8, 0, 0, 0, 0],
            [rt_helpers::DECODE_MODE_POSITIONS, (quant_base_off + 64) as u32, 204, 0, 0, 1, 1, 8, 0, 0, 0, 0],
            [rt_helpers::DECODE_MODE_POSITIONS, (quant_base_off + 128) as u32, 216, 0, 0, 1, 1, 8, 0, 0, 0, 0],
            [rt_helpers::DECODE_MODE_POSITIONS, (quant_base_off + 192) as u32, 228, 0, 0, 1, 1, 8, 0, 0, 0, 0],
        ];
        for (i, item) in items.iter().enumerate() {
            write_u32s(&jobs_buf, i * rt_helpers::DECODE_ITEM_BYTES, item);
        }

        {
            let mut rec = ring.begin().expect("begin rt_decode");
            assert!(helpers.cmd_decode(
                &mut rec,
                &DecodeParams {
                    jobs_bda: jobs_buf.device_address,
                    decoded_bda: decoded_buf.device_address,
                    title_bda: title_buf.device_address,
                    verdicts_bda: verdicts_buf.device_address,
                    first: 0,
                    end: items.len() as u32,
                },
            ));
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            rec.submit_and_wait().expect("submit rt_decode");
        }

        assert_eq!(
            read_u32s(&decoded_buf, 0, 15),
            vec![10, 20, 30, 40, 50, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            read_u32s(&decoded_buf, 64, 15),
            vec![30, 20, 10, 60, 50, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(read_u32s(&decoded_buf, 128, 6), vec![3, 7, 11, 0, 0, 0]);
        assert_eq!(read_u32s(&decoded_buf, 160, 3), vec![100, 200, 300]);

        let expected_x = (0x12_3456 as f32 * 0.25) + 10.0;
        let expected_y = (0xAB_CD78 as f32 * (1.0 / 1024.0)) - 20.0;
        let expected_z = (0x0102 as f32 * 3.0) + 0.5;
        assert_eq!(
            read_u32s(&decoded_buf, 192, 3),
            vec![expected_z.to_bits(), expected_y.to_bits(), expected_x.to_bits()],
            "quantized order 0 (z, y, x)"
        );
        assert_eq!(
            read_u32s(&decoded_buf, 204, 3),
            vec![expected_y.to_bits(), expected_z.to_bits(), expected_x.to_bits()],
            "quantized order 1 (y, z, x)"
        );
        assert_eq!(
            read_u32s(&decoded_buf, 216, 3),
            vec![expected_x.to_bits(), expected_y.to_bits(), expected_z.to_bits()],
            "quantized order 2 (x, y, z)"
        );

        let expected_non_fused =
            ((0x10_0001 as f32) * (1.0 + f32::EPSILON)) + -(0x10_0001 as f32);
        let fused = (0x10_0001 as f32).mul_add(1.0 + f32::EPSILON, -(0x10_0001 as f32));
        assert_ne!(expected_non_fused.to_bits(), fused.to_bits());
        let got_odd = read_u32s(&decoded_buf, 228, 3);
        assert_eq!(
            got_odd[0],
            expected_non_fused.to_bits(),
            "rt_decode must preserve non-fused IEEE-754 rounding (NoContraction)"
        );

        let verdicts = read_u32s(&verdicts_buf, 0, 4);
        assert_eq!(
            verdicts,
            vec![
                rt_helpers::DECODE_BAD_INDEX | rt_helpers::DECODE_BAD_STREAM,
                rt_helpers::DECODE_BAD_INDEX | rt_helpers::DECODE_BAD_STREAM,
                rt_helpers::DECODE_BAD_INDEX,
                0,
            ]
        );
    }

    // =========================================================================
    // 2. rt_seal: BOTTOM (clean, flagged, NO_CELL + slot invalidation), COPY
    //    (matching & mismatched source gen), and ROW (valid + out-of-range slot).
    // =========================================================================
    {
        let seals_buf = host_buf(rt_helpers::SEAL_BYTES);
        let verdicts_buf = host_buf(256);
        let items_buf = host_buf(4096);
        unsafe {
            std::ptr::write_bytes(seals_buf.mapped, 0, rt_helpers::SEAL_BYTES as usize);
            std::ptr::write_bytes(verdicts_buf.mapped, 0, 256);
        }
        write_u32s(&verdicts_buf, 0, &[0, 7]); // byte 0 clean, byte 4 flagged

        // Pre-seed bottom 1 (gen=7), bottom 2 (gen=4, named_by=slots 0,5,7), bottom 3 (gen=4, named_by=slot 6)
        for s in [0u32, 5, 6, 7] {
            write_u32s(&seals_buf, (s * rt_helpers::SEAL_SLOT_BYTES) as usize, &[1]);
        }
        let b_at = |id: u32| (rt_helpers::SEAL_BOTTOMS_AT + id * rt_helpers::SEAL_BOTTOM_BYTES) as usize;
        write_u32s(&seals_buf, b_at(1), &[7, 0]);
        write_u32s(&seals_buf, b_at(2), &[4, 0b1010_0001]);
        write_u32s(&seals_buf, b_at(3), &[4, 0b0100_0000]);

        let batch1: [[u32; 4]; 6] = [
            pack_seal_bottom(2, 4, rt_helpers::SEAL_NO_CELL), // clears slots 0,5,7 & named_by
            pack_seal_bottom(3, 0, rt_helpers::SEAL_NO_CELL), // lets go -> gen=0, clears slot 6
            pack_seal_bottom(4, 5, 0),                        // clean cell -> gen=5
            pack_seal_bottom(5, 6, 4),                        // flagged cell -> gen=0
            pack_seal_copy(6, 13, 1, 7),                      // source matches -> gen=13
            pack_seal_copy(7, 14, 1, 8),                      // source mismatch -> gen=0
        ];
        let batch2: [[u32; 4]; 2] = [
            pack_seal_row(2, true, 0x1_2345_6780, 9),
            pack_seal_row(16, true, 0x9999, 10), // slot >= 16 ignored
        ];
        for (i, w) in batch1.iter().chain(batch2.iter()).enumerate() {
            write_u32s(&items_buf, i * 16, w);
        }

        {
            let mut rec = ring.begin().expect("begin rt_seal");
            assert!(helpers.cmd_seal(
                &mut rec,
                &SealParams::new(
                    seals_buf.device_address,
                    verdicts_buf.device_address,
                    items_buf.device_address,
                    batch1.len() as u32,
                ),
            ));
            VulkanRtHelpers::cmd_barrier_compute_to_compute(&mut rec);
            assert!(helpers.cmd_seal(
                &mut rec,
                &SealParams {
                    seals_bda: seals_buf.device_address,
                    verdicts_bda: 0,
                    items_bda: items_buf.device_address,
                    count: batch2.len() as u32,
                    first: batch1.len() as u32,
                },
            ));
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            rec.submit_and_wait().expect("submit rt_seal");
        }

        for s in [0u32, 5, 6, 7] {
            assert_eq!(
                read_u32s(&seals_buf, (s * rt_helpers::SEAL_SLOT_BYTES) as usize, 1)[0],
                0,
                "slot {s} whole must be cleared"
            );
        }
        assert_eq!(
            read_u32s(&seals_buf, (2 * rt_helpers::SEAL_SLOT_BYTES) as usize, 4),
            vec![1, 0x2345_6780, 1, 9]
        );
        assert_eq!(read_u32s(&seals_buf, b_at(2), 2), vec![4, 0]);
        assert_eq!(read_u32s(&seals_buf, b_at(3), 2), vec![0, 0]);
        assert_eq!(read_u32s(&seals_buf, b_at(4), 2), vec![5, 0]);
        assert_eq!(read_u32s(&seals_buf, b_at(5), 2), vec![0, 0]);
        assert_eq!(read_u32s(&seals_buf, b_at(6), 2), vec![13, 0]);
        assert_eq!(read_u32s(&seals_buf, b_at(7), 2), vec![0, 0]);
    }

    // =========================================================================
    // 3. rt_records: Veto mode (with cross-run straddling record!) + Native
    //    seal mode (valid sealed bottom sets named_by, stale bottom clears slot).
    // =========================================================================
    {
        let lookup_buf = host_buf(4096);
        let run_a_buf = host_buf(4096);
        let run_b_buf = host_buf(4096);
        let out_veto_buf = host_buf(4096);
        let out_native_buf = host_buf(4096);
        let verdict_veto_buf = host_buf(4096);
        let verdict_native_buf = host_buf(4096);
        let seals_buf = host_buf(rt_helpers::SEAL_BYTES);
        unsafe {
            std::ptr::write_bytes(verdict_veto_buf.mapped, 0, 4096);
            std::ptr::write_bytes(verdict_native_buf.mapped, 0, 4096);
            std::ptr::write_bytes(seals_buf.mapped, 0, rt_helpers::SEAL_BYTES as usize);
        }

        // Lookup table: 3 sorted rows (8 u32s each) + 1 refused entry (4 u32s).
        let row = |start: u64, len: u32, status: u32, va: u64, contrib: u32, tag: u32| -> [u32; 8] {
            [
                start as u32,
                (start >> 32) as u32,
                len,
                status,
                va as u32,
                (va >> 32) as u32,
                contrib,
                tag,
            ]
        };
        let rows: [[u32; 8]; 3] = [
            row(0x100, 0x80, rt_helpers::RECORDS_OURS, 0x7_0000_1000, 5, 5 | (11 << 16)),
            row(0x200, 0x40, rt_helpers::RECORDS_OURS, 0x7_0000_2000, 7, 6 | (2 << 16)),
            row(0x300, 0x40, rt_helpers::RECORDS_MISSING_NOT_YET, 0, 0, 0),
        ];
        let refused_cause = 10u32; // Missing::Refused(NoCopy)
        let refused: [[u32; 4]; 1] = [[0x150, 0, refused_cause, 0]];
        for (i, r) in rows.iter().enumerate() {
            write_u32s(&lookup_buf, i * 32, r);
        }
        write_u32s(&lookup_buf, rows.len() * 32, &refused[0]);

        let make_rec = |mask_id: u32, contrib_flags: u32, structure: u64| -> [u32; 16] {
            [
                2.0f32.to_bits(), 0, 0, 1.0f32.to_bits(),
                0, 2.0f32.to_bits(), 0, 2.0f32.to_bits(),
                0, 0, 2.0f32.to_bits(), 3.0f32.to_bits(),
                mask_id,
                contrib_flags,
                structure as u32,
                (structure >> 32) as u32,
            ]
        };

        // 6 records (384 bytes), split at byte 272 so record 4 (bytes 256..320) straddles run_a/run_b!
        let src_recs: [[u32; 16]; 6] = [
            make_rec(0x0800_0000, 0x0900_0003, 0),     // 0: structure 0 -> passthrough, inactive
            make_rec(0x0800_0000, 0x0900_0003, 0x100), // 1: ours + active -> patched
            make_rec(0x0000_0007, 0x0900_0003, 0x100), // 2: ours + mask 0 -> patched, inactive
            make_rec(0x1000_0000, 0x0000_0000, 0x150), // 3: refused + active -> veto
            make_rec(0x1000_0000, 0x0000_0000, 0x17F), // 4 (straddling!): inside 0x100..0x180 + active -> veto
            make_rec(0x0000_0001, 0x0800_0002, 0x9999), // 5: never + mask 0 -> structure 0, keep contrib, inactive
        ];
        let src_bytes: Vec<u8> = src_recs
            .iter()
            .flat_map(|r| r.iter().flat_map(|w| w.to_le_bytes()))
            .collect();
        run_a_buf.write_bytes(0, &src_bytes[..272]).unwrap();
        run_b_buf.write_bytes(0, &src_bytes[272..]).unwrap();

        let veto_bottom = 0x9_0000_BEEFu64;
        // Native test records: 4 records at run_a[512..]
        let native_slot = 3u32;
        write_u32s(&seals_buf, (native_slot * rt_helpers::SEAL_SLOT_BYTES) as usize, &[1]);
        let b_at = |id: u32| (rt_helpers::SEAL_BOTTOMS_AT + id * rt_helpers::SEAL_BOTTOM_BYTES) as usize;
        write_u32s(&seals_buf, b_at(5), &[11, 0]); // matches row 0 tag (5, 11)
        write_u32s(&seals_buf, b_at(6), &[1, 0]); // stale vs row 1 tag (6, 2)

        let native_recs: [[u32; 16]; 4] = [
            make_rec(0xFF00_0001, 0x0500_0099, 0x100), // 0: valid sealed -> patched, sets named_by bit 3
            make_rec(0xFF00_0002, 0x0500_0099, 0x200), // 1: stale gen + active -> struct 0, clears slot 3 whole!
            make_rec(0xFF00_0003, 0x0500_0099, 0),     // 2: null struct -> passthrough, inactive
            make_rec(0x0000_0004, 0x0500_0099, 0x200), // 3: stale gen + mask 0 -> struct 0, inactive
        ];
        for (i, r) in native_recs.iter().enumerate() {
            write_u32s(&run_a_buf, 512 + i * 64, r);
        }

        {
            let mut rec = ring.begin().expect("begin rt_records");
            // Veto run 0: records 0..5 (record 4 straddles run_a..run_b)
            assert!(helpers.cmd_records(
                &mut rec,
                &RecordsParams::veto(
                    lookup_buf.device_address,
                    out_veto_buf.device_address,
                    run_a_buf.device_address,
                    run_b_buf.device_address,
                    verdict_veto_buf.device_address,
                    veto_bottom,
                    0,
                    5,
                    0,
                    272,
                    rows.len() as u32,
                    refused.len() as u32,
                ),
            ));
            // Veto run 1: records 5..6 (run_b_bda = 0 tests auto-alias to run_a_bda)
            assert!(helpers.cmd_records(
                &mut rec,
                &RecordsParams::veto(
                    lookup_buf.device_address,
                    out_veto_buf.device_address,
                    run_b_buf.device_address,
                    0,
                    verdict_veto_buf.device_address,
                    veto_bottom,
                    5,
                    6,
                    272,
                    384,
                    rows.len() as u32,
                    refused.len() as u32,
                ),
            ));
            // Native mode rejects out-of-range slot >= 16
            assert!(!helpers.cmd_records(
                &mut rec,
                &RecordsParams::native(
                    lookup_buf.device_address,
                    out_native_buf.device_address,
                    run_a_buf.device_address + 512,
                    0,
                    verdict_native_buf.device_address,
                    seals_buf.device_address,
                    0,
                    4,
                    0,
                    256,
                    rows.len() as u32,
                    refused.len() as u32,
                    rt_helpers::SEAL_SLOTS,
                ),
            ));
            // Native mode valid dispatch
            assert!(helpers.cmd_records(
                &mut rec,
                &RecordsParams::native(
                    lookup_buf.device_address,
                    out_native_buf.device_address,
                    run_a_buf.device_address + 512,
                    0,
                    verdict_native_buf.device_address,
                    seals_buf.device_address,
                    0,
                    4,
                    0,
                    256,
                    rows.len() as u32,
                    refused.len() as u32,
                    native_slot,
                ),
            ));
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            rec.submit_and_wait().expect("submit rt_records");
        }

        // Verify veto records
        let vr0 = read_u32s(&out_veto_buf, 0, 16);
        assert_eq!(vr0.as_slice(), &src_recs[0]);
        let vr1 = read_u32s(&out_veto_buf, 64, 16);
        assert_eq!(vr1[13], 0x0900_0005); // flags kept, contrib replaced with 5
        assert_eq!(vr1[14], 0x0000_1000);
        assert_eq!(vr1[15], 0x0000_0007);
        let vr3 = read_u32s(&out_veto_buf, 3 * 64, 16);
        let vr4 = read_u32s(&out_veto_buf, 4 * 64, 16);
        let expected_veto = [
            0x3F80_0000, 0, 0, 0,
            0, 0x3F80_0000, 0, 0,
            0, 0, 0x3F80_0000, 0,
            0xFF00_0000, 0, veto_bottom as u32, (veto_bottom >> 32) as u32,
        ];
        assert_eq!(vr3.as_slice(), &expected_veto);
        assert_eq!(vr4.as_slice(), &expected_veto, "straddling record 4 must decode cleanly");
        let vr5 = read_u32s(&out_veto_buf, 5 * 64, 16);
        assert_eq!((vr5[13], vr5[14], vr5[15]), (0x0800_0002, 0, 0));

        let vv = read_u32s(&verdict_veto_buf, 0, rt_helpers::RECORDS_NAMED_AT + 1);
        assert_eq!(vv[rt_helpers::RECORDS_WRITTEN], 6);
        assert_eq!(vv[rt_helpers::RECORDS_INACTIVE], 3);
        assert_eq!(vv[rt_helpers::RECORDS_MISSING], 2);
        assert_eq!(vv[rt_helpers::RECORDS_BY + refused_cause as usize], 1);
        assert_eq!(
            vv[rt_helpers::RECORDS_BY + rt_helpers::RECORDS_MISSING_INSIDE as usize],
            1
        );
        assert_eq!(vv[rt_helpers::RECORDS_NAMED_AT], 1); // row 0 named

        // Verify native records & seal updates
        let nr0 = read_u32s(&out_native_buf, 0, 16);
        assert_eq!(nr0[13], 0x0500_0005);
        assert_eq!((nr0[14], nr0[15]), (0x0000_1000, 0x0000_0007));
        let nr1 = read_u32s(&out_native_buf, 64, 16);
        assert_eq!((nr1[12], nr1[13], nr1[14], nr1[15]), (0xFF00_0002, 0x0500_0099, 0, 0));
        assert_eq!(
            read_u32s(&seals_buf, (native_slot * rt_helpers::SEAL_SLOT_BYTES) as usize, 1)[0],
            0,
            "missing active native record must clear slot whole word"
        );
        assert_eq!(
            read_u32s(&seals_buf, b_at(5), 2),
            vec![11, 1 << native_slot],
            "sealed bottom must record slot bit in named_by"
        );
        let vn = read_u32s(&verdict_native_buf, 0, rt_helpers::RECORDS_NAMED_AT + 1);
        assert_eq!(vn[rt_helpers::RECORDS_WRITTEN], 4);
        assert_eq!(vn[rt_helpers::RECORDS_INACTIVE], 2);
        assert_eq!(vn[rt_helpers::RECORDS_MISSING], 1);
        assert_eq!(
            vn[rt_helpers::RECORDS_BY + rt_helpers::RECORDS_MISSING_NOT_YET as usize],
            1
        );
        assert_eq!(vn[rt_helpers::RECORDS_NAMED_AT], 0b11); // rows 0 and 1 named
    }

    // =========================================================================
    // 4. rt_leaves: Mode 0 fill (leaf table + places table) + Mode 1 scatter
    //    (AMD BLAS single/pair leaves + AMD TLAS instance places & conflict).
    // =========================================================================
    {
        let jobs_buf = host_buf(4096);
        let tables_buf = host_buf(4096);
        let blas_src_buf = host_buf(4096);
        let tlas_src_buf = host_buf(4096);
        unsafe {
            std::ptr::write_bytes(tables_buf.mapped, 0, 4096);
            std::ptr::write_bytes(blas_src_buf.mapped, 0, 4096);
            std::ptr::write_bytes(tlas_src_buf.mapped, 0, 4096);
        }

        // Fill items:
        //   0: BLAS table at dword 0, words=9 (g=2, prefix=[0, 2, 5], 5 entries), prefix at job dword 16
        //   1: Places table at dword 64, words=16, places=1
        // Prefix at job dword 16..19: [0, 2, 5]
        // Scatter items start at job byte 128 (aligned cleanly):
        //   0: BLAS scatter (table=0, words=9, head_byte=0, page_byte=0, rel=0, nodes=6, places=0)
        //   1: Places scatter (table=64, words=16, head_byte=0, page_byte=0, rel=0, nodes=10, places=1)
        let fill0 = [0u32, 9, 2, 16, 0, 0, 0, 0];
        let fill1 = [64u32, 16, 0, 0, 0, 1, 0, 0];
        write_u32s(&jobs_buf, 0, &fill0);
        write_u32s(&jobs_buf, 32, &fill1);
        write_u32s(&jobs_buf, 64, &[0, 2, 5]); // dword 16 = byte 64

        let scatter_off = 128usize;
        let scatter_blas = [0u32, 9, 0, 0, 0, 6, 0, 0];
        let scatter_places = [64u32, 16, 0, 0, 0, 10, 1, 0];
        write_u32s(&jobs_buf, scatter_off, &scatter_blas);
        write_u32s(&jobs_buf, scatter_off + 32, &scatter_places);

        // AMD BLAS header: dword 3 (byte 12) = count(3), dword 13 (byte 52) = elements(128)
        write_u32s(&blas_src_buf, 12, &[3]);
        write_u32s(&blas_src_buf, 52, &[128]);
        // Node j=0 at byte 128: dword 12 (byte 128+48) = geom 0, p0 = 1, p1 = 0
        write_u32s(&blas_src_buf, 128 + 48, &[0u32 << 8, 1, 0]);
        // Node j=1 at byte 192: dword 12 (byte 192+48) = geom 1 | PAIR, p0 = 0, p1 = 2
        write_u32s(
            &blas_src_buf,
            192 + 48,
            &[(1u32 << 8) | rt_helpers::LEAVES_PAIR, 0, 2],
        );
        // Node j=2 at byte 256: out-of-range geom 99 -> ignored
        write_u32s(&blas_src_buf, 256 + 48, &[99u32 << 8, 0, 0]);

        // AMD TLAS header: dword 3 (byte 12) = count(4), dword 13 (byte 52) = elements(64)
        write_u32s(&tlas_src_buf, 12, &[4]);
        write_u32s(&tlas_src_buf, 52, &[64]);
        // 4 x 128-byte instance nodes starting at byte 64; second half of node j is at 64 + j*128 + 64,
        // and dword 12 of second half (node dword 28) is at +48.
        let place_qs = [2u32, 5, 5, 9]; // j=1 and j=2 collide on q=5 -> PLACE_CONFLICT
        for (j, &q) in place_qs.iter().enumerate() {
            let second_half = 64 + j * 128 + 64;
            write_u32s(&tlas_src_buf, second_half + 48, &[0xABCD_0000 | q]);
        }

        {
            let mut rec = ring.begin().expect("begin rt_leaves");
            assert!(helpers.cmd_leaves(
                &mut rec,
                &LeavesParams::fill(jobs_buf.device_address, tables_buf.device_address, 0, 2),
            ));
            VulkanRtHelpers::cmd_barrier_compute_to_compute(&mut rec);
            assert!(helpers.cmd_leaves(
                &mut rec,
                &LeavesParams::scatter(
                    jobs_buf.device_address + scatter_off as u64,
                    tables_buf.device_address,
                    blas_src_buf.device_address,
                    blas_src_buf.device_address,
                    0,
                    1,
                ),
            ));
            assert!(helpers.cmd_leaves(
                &mut rec,
                &LeavesParams::scatter(
                    jobs_buf.device_address + scatter_off as u64,
                    tables_buf.device_address,
                    tlas_src_buf.device_address,
                    tlas_src_buf.device_address,
                    1,
                    2,
                ),
            ));
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            rec.submit_and_wait().expect("submit rt_leaves");
        }

        // entry(128, j) = ((128 + j*64) >> 6) << 3 -> j=0 => 16, j=1 => 24
        let leaf_table = read_u32s(&tables_buf, 0, 9);
        assert_eq!(
            leaf_table,
            vec![
                2,
                0,
                2,
                5,
                rt_helpers::LEAVES_NO_LEAF, // geom 0 prim 0
                16,                         // geom 0 prim 1 -> j=0
                24,                         // geom 1 prim 0 -> j=1 (pair)
                rt_helpers::LEAVES_NO_LEAF, // geom 1 prim 1
                24,                         // geom 1 prim 2 -> j=1 (pair)
            ]
        );

        let places = read_u32s(&tables_buf, 64 * 4, 16);
        for (q, &got) in places.iter().enumerate() {
            let expected = match q {
                2 => 0,
                5 => rt_helpers::LEAVES_PLACE_CONFLICT,
                9 => 3,
                _ => rt_helpers::LEAVES_NO_LEAF,
            };
            assert_eq!(got, expected, "places[{q}] mismatch");
        }
    }

    eprintln!(
        "M14 RT helpers (decode, records veto+native, leaves+places, seal) passed on '{}'",
        dev.caps.device_name
    );
}

#[test]
fn m14_device_features_sliced_3d_and_batched_blas_build() {
    let backend = match VulkanBackend::new(64) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M14 feature/batch test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();

    // 1. Verify device feature/subgroup queries + ShaderCompileCaps propagation.
    let (sg_min, sg_max) = dev.subgroup_size_bounds();
    assert!(sg_min > 0 && sg_max >= sg_min, "invalid subgroup bounds ({sg_min}, {sg_max})");
    let compile_caps = dev.shader_compile_caps();
    assert_eq!(compile_caps.subgroup_min_size, sg_min);
    assert_eq!(compile_caps.subgroup_max_size, sg_max);
    assert_eq!(compile_caps.supports_maximal_reconvergence, dev.supports_maximal_reconvergence());
    assert_eq!(compile_caps.supports_quad_control, dev.supports_quad_control());
    assert_eq!(compile_caps.supports_float_controls2, dev.supports_float_controls2());
    assert_eq!(default_compile_caps(), compile_caps);

    eprintln!(
        "M14 features on '{}': sg=({},{}) max_reconv={} quad_ctrl={} fc2={} sliced_3d={}",
        dev.caps.device_name,
        sg_min,
        sg_max,
        dev.supports_maximal_reconvergence(),
        dev.supports_quad_control(),
        dev.supports_float_controls2(),
        dev.supports_image_sliced_view_of_3d(),
    );

    // 2. Verify V4 sliced 3D image view creation (strict sub-slice, suffix, full, multi-mip).
    let tex3d = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: 16,
            height: 16,
            depth: 8,
            mip_levels: 2,
            array_layers: 1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("create 3D texture");
    let v_sub = tex3d
        .create_view_sliced_3d(vk::Format::R16G16B16A16_SFLOAT, 0, 1, 2, 3)
        .expect("sliced 3D sub-slice view");
    let v_suffix = tex3d
        .create_view_sliced_3d(vk::Format::R16G16B16A16_SFLOAT, 0, 1, 4, u32::MAX)
        .expect("sliced 3D suffix view");
    let v_full = tex3d
        .create_view_sliced_3d(vk::Format::R16G16B16A16_SFLOAT, 0, 1, 0, 8)
        .expect("full 3D view fallback");
    let v_mips = tex3d
        .create_view_sliced_3d(vk::Format::R16G16B16A16_SFLOAT, 0, 2, 0, 8)
        .expect("multi-mip 3D view fallback");
    unsafe {
        dev.device.destroy_image_view(v_sub, None);
        dev.device.destroy_image_view(v_suffix, None);
        dev.device.destroy_image_view(v_full, None);
        dev.device.destroy_image_view(v_mips, None);
    }

    // 3. Verify P6a/b cmd_build_blas_batch + cmd_write_compacted_sizes.
    if !dev.caps.has_acceleration_structure {
        return;
    }
    let rt = VulkanRtEngine::new(dev.clone()).expect("VulkanRtEngine::new");
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing");
    let mut scratch = RtScratchRing::new(dev.clone(), 4 << 20).expect("RtScratchRing");
    let comp_pool = RtCompactionQueryPool::new(dev.clone(), 16).expect("RtCompactionQueryPool");

    let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
    let aabb: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let vbuf = RtBuffer::new_host_visible(
        dev.clone(),
        256,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("vbuf");
    let aabb_buf = RtBuffer::new_host_visible(
        dev.clone(),
        256,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    )
    .expect("aabb_buf");
    vbuf.write_bytes(0, unsafe {
        std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts))
    })
    .unwrap();
    aabb_buf
        .write_bytes(0, unsafe {
            std::slice::from_raw_parts(aabb.as_ptr().cast::<u8>(), std::mem::size_of_val(&aabb))
        })
        .unwrap();

    let tri_desc = TriangleGeometryDesc {
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_bda: vbuf.device_address,
        vertex_stride: 12,
        max_vertex: 2,
        index_type: vk::IndexType::NONE_KHR,
        index_bda: 0,
        transform_bda: 0,
        primitive_count: 1,
        opaque: true,
        no_duplicate_any_hit: false,
    };
    let aabb_desc = AabbGeometryDesc {
        aabb_bda: aabb_buf.device_address,
        stride: 24,
        primitive_count: 1,
        opaque: false,
        no_duplicate_any_hit: false,
    };
    let flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;

    let tri_sizes = rt
        .query_blas_triangle_sizes(&[tri_desc], flags)
        .expect("query tri sizes");
    let aabb_sizes = rt
        .query_blas_aabb_sizes(&[aabb_desc], flags)
        .expect("query aabb sizes");

    let blas0 = rt.create_blas(tri_sizes.acceleration_structure_size).expect("blas0");
    let blas1 = rt.create_blas(tri_sizes.acceleration_structure_size).expect("blas1");
    let blas2 = rt.create_blas(aabb_sizes.acceleration_structure_size).expect("blas2");

    let s0 = scratch.alloc(tri_sizes.build_scratch_size).expect("s0");
    let s1 = scratch.alloc(tri_sizes.build_scratch_size).expect("s1");
    let s2 = scratch.alloc(aabb_sizes.build_scratch_size).expect("s2");

    let g0 = [BlasGeometryInput::Triangles(tri_desc)];
    let g1 = [BlasGeometryInput::from(tri_desc)];
    let g2 = [BlasGeometryInput::Aabbs(aabb_desc)];
    let items = [
        BlasBatchItem {
            geometries: &g0,
            flags,
            dst: blas0.handle,
            src: None,
            scratch_bda: s0,
        },
        BlasBatchItem {
            geometries: &g1,
            flags,
            dst: blas1.handle,
            src: None,
            scratch_bda: s1,
        },
        BlasBatchItem {
            geometries: &g2,
            flags,
            dst: blas2.handle,
            src: None,
            scratch_bda: s2,
        },
    ];
    let handles = [blas0.handle, blas1.handle, blas2.handle];

    {
        let mut rec = ring.begin().expect("begin");
        rt.cmd_build_blas_batch(&mut rec, &items);
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);
        comp_pool.cmd_reset_range(&rec, 2, 3);
        comp_pool.cmd_write_compacted_sizes(&rec, &handles, 2);
        rec.submit_and_wait().expect("submit batched BLAS build + compaction query");
    }

    let compacted = comp_pool
        .read_compacted_sizes(2, 3)
        .expect("read_compacted_sizes");
    assert_eq!(compacted.len(), 3);
    assert!(compacted[0] > 0 && compacted[0] <= blas0.size, "blas0 compacted={}", compacted[0]);
    assert!(compacted[1] > 0 && compacted[1] <= blas1.size, "blas1 compacted={}", compacted[1]);
    assert!(compacted[2] > 0 && compacted[2] <= blas2.size, "blas2 compacted={}", compacted[2]);
    eprintln!(
        "M14 batched BLAS build + compaction query PASS: compacted={compacted:?}"
    );
}

#[test]
fn m14_sparse_vram_buffer_bda_mixed_vram_host_and_texel_descriptor() {
    use victory_vulkan::{
        CommandRing, DescriptorBufferHeap, SparseMemoryPool, SparseVramBuffer, TILE_HOST,
        TILE_UNBOUND, TILE_VRAM, VulkanDevice, vk,
    };

    let dev = VulkanDevice::new().expect("VulkanDevice::new");
    assert!(
        dev.caps.has_sparse_buffer,
        "RTX 3070 Ti must expose sparseBinding + sparseResidencyBuffer"
    );

    // Budget: 32 MiB VRAM total, 16 MiB reserved for prefer_vram=true -> non-UAV allocates
    // up to 16 MiB in VRAM then spills cleanly to HOST_VISIBLE on the EXACT SAME contiguous BDA!
    let pool = SparseMemoryPool::new(dev.clone(), 32 << 20, 16 << 20).expect("SparseMemoryPool");
    let sparse = SparseVramBuffer::new(dev.clone(), 512 << 20).expect("SparseVramBuffer(512 MiB)");
    assert_ne!(sparse.bda, 0);
    assert_eq!(sparse.tile_state_at(64 << 20), TILE_UNBOUND);

    // 1. Bind a 2 MiB UAV tile at 64 MiB -> MUST go to DEVICE_LOCAL VRAM.
    let b1 = sparse.ensure_range(&pool, 64 << 20, 4096, true);
    assert_eq!(b1.len(), 1);
    assert_eq!(sparse.tile_state_at(64 << 20), TILE_VRAM);

    // 2. Bind 20 MiB of non-UAV tiles starting at 128 MiB -> first 16 MiB in VRAM, rest spills
    //    seamlessly to HOST_VISIBLE on the same contiguous VkBuffer/BDA!
    let b2 = sparse.ensure_range(&pool, 128 << 20, 20 << 20, false);
    assert_eq!(b2.len(), 10);
    assert_eq!(sparse.tile_state_at(128 << 20), TILE_VRAM);
    assert_eq!(sparse.tile_state_at(146 << 20), TILE_HOST);

    // 3. Flush sparse binds via vkQueueBindSparse and verify GPU timeline wait + fill + copy!
    let (sem, val) = pool
        .flush_pending_binds()
        .expect("flush_pending_binds")
        .expect("expected pending binds");

    // Also verify VK_EXT_descriptor_buffer STORAGE_TEXEL_BUFFER descriptor write on sparse BDA.
    let heap = DescriptorBufferHeap::new(
        dev.clone(),
        vk::DescriptorType::MUTABLE_EXT,
        64,
    )
    .expect("desc heap");
    heap.write_storage_texel_buffer(
        0,
        sparse.bda + (64 << 20) as u64,
        4096,
        vk::Format::R32G32B32A32_SFLOAT,
    )
    .expect("write_storage_texel_buffer on sparse BDA");

    // Allocate a small host-visible readback buffer to verify GPU fill+copy on both VRAM & HOST tiles.
    let rb_info = vk::BufferCreateInfo::default()
        .size(8192)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let rb_buf = unsafe { dev.device.create_buffer(&rb_info, None) }.expect("rb buf");
    let rb_req = unsafe { dev.device.get_buffer_memory_requirements(rb_buf) };
    let rb_mt = dev
        .find_host_visible_coherent_memory_type(rb_req.memory_type_bits)
        .expect("host mem type");
    let rb_mem = unsafe {
        dev.device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(rb_req.size)
                .memory_type_index(rb_mt),
            None,
        )
    }
    .expect("rb mem");
    unsafe {
        dev.device.bind_buffer_memory(rb_buf, rb_mem, 0).expect("bind rb");
    }

    let mut ring = CommandRing::new(dev.clone()).expect("ring");
    {
        let mut rec = ring.begin().expect("begin");
        unsafe {
            dev.device
                .cmd_fill_buffer(rec.raw(), sparse.buffer, (64 << 20) as u64, 4096, 0xCAFE_BABE);
            dev.device
                .cmd_fill_buffer(rec.raw(), sparse.buffer, (146 << 20) as u64, 4096, 0xDEAD_BEEF);
        }
        rec.memory_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        rec.copy_buffer(sparse.buffer, (64 << 20) as u64, rb_buf, 0, 4096);
        rec.copy_buffer(sparse.buffer, (146 << 20) as u64, rb_buf, 4096, 4096);
        rec.submit_and_wait_timeout_waiting_timeline(10_000_000_000, sem, val)
            .expect("submit waiting on sparse timeline");
    }

    let ptr = unsafe {
        dev.device
            .map_memory(rb_mem, 0, 8192, vk::MemoryMapFlags::empty())
    }
    .expect("map rb")
    .cast::<u32>();
    let vram_word = unsafe { *ptr };
    let host_word = unsafe { *ptr.add(1024) };
    unsafe {
        dev.device.unmap_memory(rb_mem);
        dev.device.destroy_buffer(rb_buf, None);
        dev.device.free_memory(rb_mem, None);
    }

    assert_eq!(vram_word, 0xCAFE_BABE, "VRAM sparse tile readback mismatch");
    assert_eq!(host_word, 0xDEAD_BEEF, "HOST overflow sparse tile readback mismatch");
    let stats = pool.stats();
    eprintln!(
        "M14 sparse BDA buffer PASS: bda={:#x} vram={}MiB host={}MiB tiles=({},{})",
        sparse.bda,
        stats.vram_bound_bytes >> 20,
        stats.host_bound_bytes >> 20,
        stats.vram_tiles,
        stats.host_tiles
    );
}
