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
    AS_STORAGE_ALIGN, AabbGeometryDesc, CommandRing, ComputePipelineCreate, DescriptorBufferHeap,
    RtBuffer, RtCompactionQueryPool, RtScratchRing, TriangleGeometryDesc, VulkanBackend,
    VulkanPipeline, VulkanRtEngine, pack_instance_desc, vk,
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
