//! Pure-Rust Vulkan 1.3 GPU-side indirect command argument clamper.
//!
//! Title-driven compute passes populate indirect argument buffers for draw,
//! indexed draw, compute dispatch, and mesh-shader draw calls. Unfilled slots
//! (`0xFFFFFFFF`), uninitialized memory, or oversized counts can cause GPU
//! hangs/TDRs if submitted directly.
//!
//! [`IndirectClamper`] runs a lightweight descriptor-free compute pass using
//! `GL_EXT_buffer_reference` (64-bit `VkDeviceAddress` pointers passed via
//! 40-byte push constants) to copy and bound indirect records from a source
//! BDA into a scratch destination BDA, leaving the title's buffers untouched.
//!
//! # Embedded GLSL 460 Compute Shader Source
//!
//! Compiled with `glslangValidator -V --target-env vulkan1.3`, optimized with
//! `spirv-opt -O`, and validated with `spirv-val --target-env vulkan1.3` into
//! [`crate::indirect_clamp_spv::INDIRECT_CLAMP_SPV`]:
//!
//! ```glsl
//! #version 460
//! #extension GL_EXT_buffer_reference : require
//! #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
//!
//! layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
//!
//! layout(constant_id = 0) const uint WIDEST_DISPATCH_X = 1048576u;
//!
//! const uint KIND_DRAW           = 0u;
//! const uint KIND_INDEXED        = 1u;
//! const uint KIND_DISPATCH       = 2u;
//! const uint KIND_MESH           = 10u;
//!
//! const uint MOST_DRAW_VERTS     = 1u << 23;
//! const uint MAX_DRAW_BUDGET     = 1u << 26;
//! const uint MAX_DISPATCH_GROUPS = 1u << 20;
//! const uint MAX_DIM_GROUPS      = 65535u;
//!
//! layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32Src {
//!     uint words[];
//! };
//!
//! layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer U32Dst {
//!     uint words[];
//! };
//!
//! layout(push_constant, std430) uniform ClampParams {
//!     uint64_t src_bda;
//!     uint64_t dst_bda;
//!     uint64_t count_bda;
//!     uint kind;
//!     uint src_stride;
//!     uint dst_stride;
//!     uint max_count;
//! } pc;
//!
//! void main() {
//!     uint idx = gl_GlobalInvocationID.x;
//!     if (idx >= pc.max_count) {
//!         return;
//!     }
//!     if (pc.src_bda == 0ul || pc.dst_bda == 0ul) {
//!         return;
//!     }
//!     if ((pc.src_bda & 3ul) != 0ul || (pc.dst_bda & 3ul) != 0ul) {
//!         return;
//!     }
//!     if ((pc.src_stride & 3u) != 0u || (pc.dst_stride & 3u) != 0u) {
//!         return;
//!     }
//!
//!     uint active_count = pc.max_count;
//!     if (pc.count_bda != 0ul) {
//!         if ((pc.count_bda & 3ul) != 0ul) {
//!             return;
//!         }
//!         active_count = min(pc.max_count, U32Src(pc.count_bda).words[0]);
//!     }
//!
//!     uint64_t dst_addr = pc.dst_bda + uint64_t(idx) * uint64_t(pc.dst_stride);
//!     U32Dst dst = U32Dst(dst_addr);
//!
//!     if (idx >= active_count) {
//!         if (pc.kind == KIND_DRAW) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = 0u;
//!             dst.words[3] = 0u;
//!         } else if (pc.kind == KIND_INDEXED) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = 0u;
//!             dst.words[3] = 0u;
//!             dst.words[4] = 0u;
//!         } else if (pc.kind == KIND_DISPATCH || pc.kind == KIND_MESH) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = 0u;
//!         }
//!         return;
//!     }
//!
//!     uint64_t src_addr = pc.src_bda + uint64_t(idx) * uint64_t(pc.src_stride);
//!     U32Src src = U32Src(src_addr);
//!
//!     if (pc.kind == KIND_DRAW) {
//!         uint vtx  = src.words[0];
//!         uint inst = src.words[1];
//!         uint v0   = src.words[2];
//!         uint i0   = src.words[3];
//!         if (vtx == 0u || inst == 0u || vtx >= MOST_DRAW_VERTS) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = v0;
//!             dst.words[3] = i0;
//!         } else {
//!             uint max_inst = max(1u, MAX_DRAW_BUDGET / vtx);
//!             dst.words[0] = vtx;
//!             dst.words[1] = min(inst, max_inst);
//!             dst.words[2] = v0;
//!             dst.words[3] = i0;
//!         }
//!     } else if (pc.kind == KIND_INDEXED) {
//!         uint idx_cnt = src.words[0];
//!         uint inst    = src.words[1];
//!         uint i0      = src.words[2];
//!         uint v0      = src.words[3];
//!         uint b0      = src.words[4];
//!         if (idx_cnt == 0u || inst == 0u || idx_cnt >= MOST_DRAW_VERTS) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = i0;
//!             dst.words[3] = v0;
//!             dst.words[4] = b0;
//!         } else {
//!             uint max_inst = max(1u, MAX_DRAW_BUDGET / idx_cnt);
//!             dst.words[0] = idx_cnt;
//!             dst.words[1] = min(inst, max_inst);
//!             dst.words[2] = i0;
//!             dst.words[3] = v0;
//!             dst.words[4] = b0;
//!         }
//!     } else if (pc.kind == KIND_DISPATCH) {
//!         uint gx = src.words[0];
//!         uint gy = src.words[1];
//!         uint gz = src.words[2];
//!         if (gx == 0u || gy == 0u || gz == 0u ||
//!             gx == 0xFFFFFFFFu || gy == 0xFFFFFFFFu || gz == 0xFFFFFFFFu) {
//!             gx = 0u;
//!             gy = 0u;
//!             gz = 0u;
//!         } else {
//!             uint max_x = (gx <= WIDEST_DISPATCH_X) ? WIDEST_DISPATCH_X : MAX_DIM_GROUPS;
//!             gx = min(gx, max_x);
//!             gy = min(gy, MAX_DIM_GROUPS);
//!             gz = min(gz, MAX_DIM_GROUPS);
//!             if (uint64_t(gx) * uint64_t(gy) * uint64_t(gz) > uint64_t(MAX_DISPATCH_GROUPS)) {
//!                 gx = 0u;
//!                 gy = 0u;
//!                 gz = 0u;
//!             }
//!         }
//!         dst.words[0] = gx;
//!         dst.words[1] = gy;
//!         dst.words[2] = gz;
//!     } else if (pc.kind == KIND_MESH) {
//!         uint gx = src.words[0];
//!         if (gx == 0u || gx > MAX_DIM_GROUPS) {
//!             dst.words[0] = 0u;
//!             dst.words[1] = 0u;
//!             dst.words[2] = 0u;
//!         } else {
//!             dst.words[0] = gx;
//!             dst.words[1] = 1u;
//!             dst.words[2] = 1u;
//!         }
//!     }
//! }
//! ```

use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;

use crate::cmd::CommandRecorder;
use crate::device::VulkanDevice;
use crate::indirect_clamp_spv::INDIRECT_CLAMP_SPV;

const MAX_DISPATCH_GROUPS: u32 = 1 << 20;
const MAX_DIM_GROUPS: u32 = 65_535;
const WORKGROUP_SIZE_X: u32 = 64;

/// Indirect command argument record layout supported by [`IndirectClamper`].
///
/// Numeric discriminants match the PC indirect argument numbering used by the
/// D3D12 indirect clamper (`0 = Draw`, `1 = Indexed`, `2 = Dispatch`, `10 = Mesh`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndirectKind {
    /// Non-indexed draw (`VkDrawIndirectCommand`: 4 `u32`s = 16 bytes).
    Draw = 0,
    /// Indexed draw (`VkDrawIndexedIndirectCommand`: 5 `u32`s = 20 bytes).
    Indexed = 1,
    /// Compute dispatch (`VkDispatchIndirectCommand`: 3 `u32`s = 12 bytes).
    Dispatch = 2,
    /// Mesh-shader draw (`VkDrawMeshTasksIndirectCommandEXT`: 3 `u32`s = 12 bytes;
    /// source supplies only `groupCountX`, output expands valid counts to `[gx, 1, 1]`).
    Mesh = 10,
}

impl IndirectKind {
    /// Converts a raw PC indirect kind discriminant to [`IndirectKind`].
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Draw),
            1 => Some(Self::Indexed),
            2 => Some(Self::Dispatch),
            10 => Some(Self::Mesh),
            _ => None,
        }
    }

    /// Minimum destination command byte size for this indirect kind.
    pub const fn min_stride(self) -> u32 {
        match self {
            Self::Draw => 16,
            Self::Indexed => 20,
            Self::Dispatch | Self::Mesh => 12,
        }
    }

    /// Minimum source command byte stride read by the clamp shader.
    ///
    /// Mesh indirect records read only word 0 (`groupCountX`), so compact
    /// 4-byte source arrays as well as standard >= 12-byte structs are accepted.
    const fn min_src_stride(self) -> u32 {
        match self {
            Self::Draw => 16,
            Self::Indexed => 20,
            Self::Dispatch => 12,
            Self::Mesh => 4,
        }
    }
}

/// 40-byte, 8-byte-aligned push constant payload for [`INDIRECT_CLAMP_SPV`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ClampPushConstants {
    src_bda: u64,
    dst_bda: u64,
    count_bda: u64,
    kind: u32,
    src_stride: u32,
    dst_stride: u32,
    max_count: u32,
}

const _: () = assert!(std::mem::size_of::<ClampPushConstants>() == 40);
const _: () = assert!(std::mem::align_of::<ClampPushConstants>() == 8);

impl ClampPushConstants {
    const SIZE: usize = std::mem::size_of::<Self>();

    fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..8].copy_from_slice(&self.src_bda.to_le_bytes());
        buf[8..16].copy_from_slice(&self.dst_bda.to_le_bytes());
        buf[16..24].copy_from_slice(&self.count_bda.to_le_bytes());
        buf[24..28].copy_from_slice(&self.kind.to_le_bytes());
        buf[28..32].copy_from_slice(&self.src_stride.to_le_bytes());
        buf[32..36].copy_from_slice(&self.dst_stride.to_le_bytes());
        buf[36..40].copy_from_slice(&self.max_count.to_le_bytes());
        buf
    }
}

/// Reusable descriptor-free Vulkan 1.3 compute clamper for indirect draw,
/// indexed draw, compute dispatch, and mesh-shader argument buffers.
pub struct IndirectClamper {
    device: Arc<VulkanDevice>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    widest_dispatch_x: u32,
    has_compatible_layouts: bool,
    pc_stages: vk::ShaderStageFlags,
}

impl IndirectClamper {
    /// Creates the GPU indirect-argument clamp pipeline on `device`.
    ///
    /// Automatically selects wide X-dimension indirect compute dispatch
    /// passthrough (`1 << 20`) when the GPU reports
    /// `maxComputeWorkGroupCount[0] >= (1 << 20)` (unless `VICTORY_INDIRECT_WIDE=0`),
    /// otherwise capping X at `65_535`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self> {
        let props = unsafe {
            device
                .instance
                .get_physical_device_properties(device.physical_device)
        };
        let widest = resolve_widest_dispatch_x(props.limits.max_compute_work_group_count[0]);
        Self::with_widest_dispatch_x(device, widest)
    }

    /// Creates the GPU indirect-argument clamp pipeline with a private
    /// `VkPipelineLayout` whose descriptor set layouts `[0..N]` and push-constant
    /// range match the caller's canonical game shader pipeline layout (Vulkan §14.2.2),
    /// preserving bound compute descriptor buffer offsets across [`Self::record_clamp`].
    ///
    /// Still compiles with `vk::PipelineCache::null()`, completely separate from game PSOs.
    pub fn new_with_descriptor_layouts(
        device: Arc<VulkanDevice>,
        set_layouts: &[vk::DescriptorSetLayout],
        push_constant_size: u32,
        push_constant_stages: vk::ShaderStageFlags,
    ) -> Result<Self> {
        let props = unsafe {
            device
                .instance
                .get_physical_device_properties(device.physical_device)
        };
        anyhow::ensure!(
            push_constant_size >= 64,
            "IndirectClamper push_constant_size ({push_constant_size}) must be >= 64"
        );
        anyhow::ensure!(
            push_constant_size.is_multiple_of(4),
            "IndirectClamper push_constant_size ({push_constant_size}) must be a multiple of 4"
        );
        anyhow::ensure!(
            push_constant_size <= props.limits.max_push_constants_size,
            "IndirectClamper push_constant_size ({push_constant_size}) exceeds device max_push_constants_size ({})",
            props.limits.max_push_constants_size
        );
        anyhow::ensure!(
            push_constant_stages.contains(vk::ShaderStageFlags::COMPUTE),
            "IndirectClamper push_constant_stages ({push_constant_stages:?}) must contain COMPUTE"
        );
        let widest = resolve_widest_dispatch_x(props.limits.max_compute_work_group_count[0]);
        Self::build(
            device,
            widest,
            set_layouts,
            push_constant_size,
            push_constant_stages,
        )
    }

    /// Creates the GPU indirect-argument clamp pipeline with an explicit
    /// `WIDEST_DISPATCH_X` specialization constant (clamped to `[65_535, 1 << 20]`).
    pub fn with_widest_dispatch_x(device: Arc<VulkanDevice>, widest_dispatch_x: u32) -> Result<Self> {
        Self::build(
            device,
            widest_dispatch_x,
            &[],
            ClampPushConstants::SIZE as u32,
            vk::ShaderStageFlags::COMPUTE,
        )
    }

    fn build(
        device: Arc<VulkanDevice>,
        widest_dispatch_x: u32,
        set_layouts: &[vk::DescriptorSetLayout],
        push_constant_size: u32,
        push_constant_stages: vk::ShaderStageFlags,
    ) -> Result<Self> {
        let raw = &device.device;
        let widest_dispatch_x = widest_dispatch_x.clamp(MAX_DIM_GROUPS, MAX_DISPATCH_GROUPS);

        let pc_ranges = [vk::PushConstantRange {
            stage_flags: push_constant_stages,
            offset: 0,
            size: push_constant_size,
        }];
        let mut pl_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_ranges);
        if !set_layouts.is_empty() {
            pl_info = pl_info.set_layouts(set_layouts);
        }
        let layout = unsafe { raw.create_pipeline_layout(&pl_info, None) }
            .context("vkCreatePipelineLayout for IndirectClamper")?;

        let module = match unsafe {
            raw.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(INDIRECT_CLAMP_SPV),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { raw.destroy_pipeline_layout(layout, None) };
                return Err(e).context("vkCreateShaderModule for IndirectClamper");
            }
        };

        let spec_data = widest_dispatch_x.to_ne_bytes();
        let spec_entries = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: std::mem::size_of::<u32>(),
        }];
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(&spec_data);

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec_info);
        let flags = if !set_layouts.is_empty() && device.caps.has_descriptor_buffer {
            vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(layout);

        let res =
            unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) };
        unsafe {
            raw.destroy_shader_module(module, None);
        }
        let pipeline = match res {
            Ok(pipelines) => pipelines[0],
            Err((_, e)) => {
                unsafe { raw.destroy_pipeline_layout(layout, None) };
                return Err(anyhow::anyhow!(
                    "vkCreateComputePipelines for IndirectClamper: {e}"
                ));
            }
        };

        Ok(Self {
            device,
            layout,
            pipeline,
            widest_dispatch_x,
            has_compatible_layouts: !set_layouts.is_empty(),
            pc_stages: push_constant_stages,
        })
    }

    /// Returns the active X-dimension passthrough cap (`65_535` or `1 << 20`)
    /// compiled into this clamper's compute pipeline.
    pub fn widest_dispatch_x(&self) -> u32 {
        self.widest_dispatch_x
    }

    /// Records a descriptor-free compute dispatch clamping up to `max_count`
    /// indirect argument records from `src_bda` into `dst_bda`.
    ///
    /// When `count_bda != 0`, the shader reads the active `u32` count at
    /// `count_bda` and zeroes all destination records with index
    /// `>= min(max_count, count)`.
    ///
    /// Callers may batch multiple `record_clamp` calls before emitting a single
    /// [`IndirectClamper::barrier_after_clamp`].
    #[allow(clippy::too_many_arguments)]
    pub fn record_clamp(
        &self,
        rec: &mut CommandRecorder<'_>,
        src_bda: u64,
        dst_bda: u64,
        count_bda: u64,
        kind: IndirectKind,
        src_stride: u32,
        dst_stride: u32,
        max_count: u32,
    ) {
        if max_count == 0 || src_bda == 0 || dst_bda == 0 {
            return;
        }
        if !src_bda.is_multiple_of(4)
            || !dst_bda.is_multiple_of(4)
            || (count_bda != 0 && !count_bda.is_multiple_of(4))
            || !src_stride.is_multiple_of(4)
            || !dst_stride.is_multiple_of(4)
        {
            return;
        }
        if max_count > 1
            && (src_stride < kind.min_src_stride() || dst_stride < kind.min_stride())
        {
            return;
        }

        let pc = ClampPushConstants {
            src_bda,
            dst_bda,
            count_bda,
            kind: kind as u32,
            src_stride,
            dst_stride,
            max_count,
        };
        let bytes = pc.to_bytes();

        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, self.pipeline);
        rec.push_constants(self.layout, self.pc_stages, 0, &bytes);
        if !self.has_compatible_layouts {
            rec.invalidate_compute_descriptor_layout();
        }
        rec.dispatch(max_count.div_ceil(WORKGROUP_SIZE_X), 1, 1);
    }

    /// Returns the synchronization2 memory barrier making clamped indirect commands
    /// written by [`Self::record_clamp`] visible to subsequent indirect draws and
    /// dispatches (`COMPUTE_SHADER(SHADER_WRITE) -> DRAW_INDIRECT(INDIRECT_COMMAND_READ)`).
    ///
    /// Callers batching barriers into a shared `vk::MemoryBarrier2` list can fold this
    /// directly into `CommandRecorder::pipeline_barriers` instead of issuing a standalone
    /// [`Self::barrier_after_clamp`].
    #[inline]
    pub fn barrier_after_clamp_memory_barrier() -> vk::MemoryBarrier2<'static> {
        vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
    }

    /// Emits a synchronization2 memory barrier making clamped indirect commands
    /// written by [`Self::record_clamp`] visible to subsequent indirect draws
    /// and dispatches (`COMPUTE_SHADER(SHADER_WRITE) -> DRAW_INDIRECT(INDIRECT_COMMAND_READ)`).
    pub fn barrier_after_clamp(rec: &mut CommandRecorder<'_>) {
        let barrier = Self::barrier_after_clamp_memory_barrier();
        rec.pipeline_barriers(std::slice::from_ref(&barrier), &[]);
    }
}

impl Drop for IndirectClamper {
    fn drop(&mut self) {
        let raw = &self.device.device;
        unsafe {
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn resolve_widest_dispatch_x(max_dispatch_x: u32) -> u32 {
    let asked = std::env::var("VICTORY_INDIRECT_WIDE").ok();
    let forced = asked.as_deref() == Some("force");
    let enabled = asked.as_deref() != Some("0");
    if forced || (enabled && max_dispatch_x >= MAX_DISPATCH_GROUPS) {
        MAX_DISPATCH_GROUPS
    } else {
        MAX_DIM_GROUPS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_kind_discriminants_and_strides() {
        assert_eq!(IndirectKind::Draw as u32, 0);
        assert_eq!(IndirectKind::Indexed as u32, 1);
        assert_eq!(IndirectKind::Dispatch as u32, 2);
        assert_eq!(IndirectKind::Mesh as u32, 10);

        assert_eq!(IndirectKind::from_u32(0), Some(IndirectKind::Draw));
        assert_eq!(IndirectKind::from_u32(1), Some(IndirectKind::Indexed));
        assert_eq!(IndirectKind::from_u32(2), Some(IndirectKind::Dispatch));
        assert_eq!(IndirectKind::from_u32(10), Some(IndirectKind::Mesh));
        assert_eq!(IndirectKind::from_u32(3), None);

        assert_eq!(IndirectKind::Draw.min_stride(), 16);
        assert_eq!(IndirectKind::Indexed.min_stride(), 20);
        assert_eq!(IndirectKind::Dispatch.min_stride(), 12);
        assert_eq!(IndirectKind::Mesh.min_stride(), 12);
    }

    #[test]
    fn push_constants_layout_matches_std430() {
        assert_eq!(std::mem::size_of::<ClampPushConstants>(), 40);
        assert_eq!(std::mem::align_of::<ClampPushConstants>(), 8);

        let pc = ClampPushConstants {
            src_bda: 0x0102_0304_0506_0708,
            dst_bda: 0x1112_1314_1516_1718,
            count_bda: 0x2122_2324_2526_2728,
            kind: IndirectKind::Mesh as u32,
            src_stride: 32,
            dst_stride: 12,
            max_count: 128,
        };
        let b = pc.to_bytes();
        assert_eq!(u64::from_le_bytes(b[0..8].try_into().unwrap()), pc.src_bda);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), pc.dst_bda);
        assert_eq!(
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            pc.count_bda
        );
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 10);
        assert_eq!(u32::from_le_bytes(b[28..32].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(b[32..36].try_into().unwrap()), 12);
        assert_eq!(u32::from_le_bytes(b[36..40].try_into().unwrap()), 128);
    }

    #[test]
    fn clamper_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IndirectClamper>();
    }

    #[test]
    fn barrier_after_clamp_memory_barrier_matches_spec() {
        let b = IndirectClamper::barrier_after_clamp_memory_barrier();
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.src_access_mask, vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(b.dst_stage_mask, vk::PipelineStageFlags2::DRAW_INDIRECT);
        assert_eq!(b.dst_access_mask, vk::AccessFlags2::INDIRECT_COMMAND_READ);
    }

    #[test]
    fn compatible_layouts_validates_push_constant_contract_and_preserves_state() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        assert!(
            IndirectClamper::new_with_descriptor_layouts(
                dev.clone(),
                &[],
                40,
                vk::ShaderStageFlags::COMPUTE,
            )
            .is_err(),
            "push_constant_size < 64 must fail validation"
        );
        assert!(
            IndirectClamper::new_with_descriptor_layouts(
                dev.clone(),
                &[],
                64,
                vk::ShaderStageFlags::ALL_GRAPHICS,
            )
            .is_err(),
            "push_constant_stages missing COMPUTE must fail validation"
        );
        assert!(
            IndirectClamper::new_with_descriptor_layouts(
                dev.clone(),
                &[],
                u32::MAX - 3,
                vk::ShaderStageFlags::COMPUTE,
            )
            .is_err(),
            "push_constant_size > max_push_constants_size must fail validation"
        );

        let mut dsl_info = vk::DescriptorSetLayoutCreateInfo::default();
        if dev.caps.has_descriptor_buffer {
            dsl_info = dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT);
        }
        let dsl = unsafe { dev.device.create_descriptor_set_layout(&dsl_info, None) }
            .expect("create descriptor set layout");
        let stages = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
        let clamper = IndirectClamper::new_with_descriptor_layouts(
            dev.clone(),
            &[dsl],
            256,
            stages,
        )
        .expect("new_with_descriptor_layouts");
        assert!(clamper.has_compatible_layouts);
        assert_eq!(clamper.pc_stages, stages);

        let default_clamper = IndirectClamper::new(dev.clone()).expect("IndirectClamper::new");
        assert!(!default_clamper.has_compatible_layouts);
        assert_eq!(default_clamper.pc_stages, vk::ShaderStageFlags::COMPUTE);

        drop(clamper);
        drop(default_clamper);
        unsafe { dev.device.destroy_descriptor_set_layout(dsl, None) };
    }
}
