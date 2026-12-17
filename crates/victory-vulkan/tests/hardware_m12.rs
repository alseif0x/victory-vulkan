//! Milestone M12 hardware integration test on native Linux Vulkan 1.3/1.4:
//! Verifies the 64x36 spatial cell + 160x90 directional SH `IndirectLightFilter`
//! end-to-end on real GPU hardware:
//!   1. Black fade-in frames do not initialize or poison the EMA.
//!   2. Split bright-left / dark-right radiance produces spatial isolation
//!      (bright side stays significantly brighter than dark indoor side; no global whiteout).
//!   3. Stale magenta probe spikes in `R32_UINT` RGB9E5 diffuse light are scrubbed.
//!   4. 3D volumetric air inscattering and 2D missed-ray specular sky spikes are clamped.
//!   5. Repeated frames with `once = true` converge cleanly without runaway amplification.

use std::ffi::c_void;

use victory_vulkan::{
    CommandRing, GpuBackend, IndirectLightFilter, TextureDesc, TextureKind, VulkanBackend,
    VulkanTexture, vk,
};

fn pack_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    let r = r.clamp(0.0, 65408.0);
    let g = g.clamp(0.0, 65408.0);
    let b = b.clamp(0.0, 65408.0);
    let top = r.max(g).max(b);
    let mut e = ((top.max(1e-9).log2().floor() as i32) + 16).clamp(0, 31);
    let mut scale = 2.0f32.powi(24 - e);
    if top * scale >= 511.5 {
        e = (e + 1).min(31);
        scale = 2.0f32.powi(24 - e);
    }
    let mr = ((r * scale + 0.5) as u32).min(511);
    let mg = ((g * scale + 0.5) as u32).min(511);
    let mb = ((b * scale + 0.5) as u32).min(511);
    mr | (mg << 9) | (mb << 18) | ((e as u32) << 27)
}

fn unpack_rgb9e5(v: u32) -> [f32; 3] {
    let scale = 2.0f32.powi(((v >> 27) as i32) - 24);
    [
        ((v & 511) as f32) * scale,
        (((v >> 9) & 511) as f32) * scale,
        (((v >> 18) & 511) as f32) * scale,
    ]
}

fn pack_b10g11r11(r: f32, g: f32, b: f32) -> u32 {
    fn f32_to_uf(v: f32, mant_bits: u32) -> u32 {
        let v = v.clamp(0.0, 65024.0);
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x7fffff;
        if exp <= 0 {
            0
        } else if exp >= 31 {
            (30 << mant_bits) | ((1 << mant_bits) - 1)
        } else {
            ((exp as u32) << mant_bits) | (mant >> (23 - mant_bits))
        }
    }
    f32_to_uf(r, 6) | (f32_to_uf(g, 6) << 11) | (f32_to_uf(b, 5) << 22)
}

fn unpack_b10g11r11(v: u32) -> [f32; 3] {
    fn uf_to_f32(u: u32, mant_bits: u32) -> f32 {
        let exp = (u >> mant_bits) & 0x1f;
        let mant = u & ((1 << mant_bits) - 1);
        if exp == 0 {
            if mant == 0 {
                0.0
            } else {
                (mant as f32) * 2.0f32.powi(-14 - (mant_bits as i32))
            }
        } else {
            (1.0 + (mant as f32) / ((1 << mant_bits) as f32)) * 2.0f32.powi((exp as i32) - 15)
        }
    }
    [
        uf_to_f32(v & 0x7ff, 6),
        uf_to_f32((v >> 11) & 0x7ff, 6),
        uf_to_f32((v >> 22) & 0x3ff, 5),
    ]
}

#[test]
fn m12_spatial_indirect_light_filter_and_clamps() {
    let backend = VulkanBackend::new(16).expect("VulkanBackend::new failed");
    let dev = backend.device.clone();
    let mut ring = CommandRing::with_slots(dev.clone(), 4).expect("CommandRing failed");
    let mut filter = IndirectLightFilter::new(dev.clone()).expect("IndirectLightFilter::new failed");

    let rw: u32 = 128;
    let rh: u32 = 72;
    let lw: u32 = 160;
    let lh: u32 = 90;
    let aw: u32 = 16;
    let ah: u32 = 16;
    let ad: u32 = 8;

    let rad_tex = VulkanTexture::new_2d(
        dev.clone(),
        rw,
        rh,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )
    .expect("rad_tex");
    let depth_tex = VulkanTexture::new_2d(
        dev.clone(),
        lw,
        lh,
        vk::Format::R32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )
    .expect("depth_tex");
    let light_tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex2D,
            width: lw,
            height: lh,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::R32_UINT,
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: true,
        },
    )
    .expect("light_tex");
    let e5b9g9r9_view = light_tex
        .create_subresource_view(
            vk::ImageViewType::TYPE_2D,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
            vk::ImageAspectFlags::COLOR,
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
        .expect("E5B9G9R9_UFLOAT_PACK32 SRV alias over R32_UINT STORAGE image must succeed");
    unsafe { dev.device.destroy_image_view(e5b9g9r9_view, None) };
    let air_tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: aw,
            height: ah,
            depth: ad,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::B10G11R11_UFLOAT_PACK32,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("air_tex");
    let refl_tex = VulkanTexture::new_2d(
        dev.clone(),
        lw / 2,
        lh / 2,
        vk::Format::B10G11R11_UFLOAT_PACK32,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("refl_tex");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let rad_bytes = (rw * rh * 16) as usize;
    let depth_bytes = (lw * lh * 4) as usize;
    let light_bytes = (lw * lh * 4) as usize;
    let air_bytes = (aw * ah * ad * 4) as usize;
    let refl_bytes = ((lw / 2) * (lh / 2) * 4) as usize;

    let off_rad = 0usize;
    let off_depth = (off_rad + rad_bytes).next_multiple_of(256);
    let off_light_in = (off_depth + depth_bytes).next_multiple_of(256);
    let off_light_out = (off_light_in + light_bytes).next_multiple_of(256);
    let off_air_in = (off_light_out + light_bytes).next_multiple_of(256);
    let off_air_out = (off_air_in + air_bytes).next_multiple_of(256);
    let off_refl_in = (off_air_out + air_bytes).next_multiple_of(256);
    let off_refl_out = (off_refl_in + refl_bytes).next_multiple_of(256);
    let total = (off_refl_out + refl_bytes).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { libc::posix_memalign(&mut raw_ptr, align, total) },
        0
    );
    let host = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total) };
    host.fill(0);
    let region =
        unsafe { backend.register_host_memory(raw_ptr, total) }.expect("register_host_memory");

    // 1. Black fade-in frame must NOT lock EMA to initialized=1.
    rad_tex
        .upload_from_host_region(&region, off_rad as u64, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("upload black rad");
    {
        let mut rec = ring.begin().expect("begin black");
        filter.record_radiance_cells(&mut rec, rad_tex.view, 0.08, 20.0, true);
        rec.submit_and_wait().expect("submit black");
    }
    let ema_black = filter.read_ema();
    assert!(
        ema_black[3] < 0.5,
        "black fade-in should leave EMA uninitialized, got {ema_black:?}"
    );

    // 2. Populate split bright-left / dark-right radiance & depth, plus magenta probe spike.
    let rad_f32 =
        unsafe { std::slice::from_raw_parts_mut(raw_ptr.add(off_rad).cast::<f32>(), (rw * rh * 4) as usize) };
    for y in 0..rh {
        for x in 0..rw {
            let i = ((y * rw + x) * 4) as usize;
            if x < rw / 2 {
                // Bright sunlit left half.
                rad_f32[i] = 1.6;
                rad_f32[i + 1] = 1.3;
                rad_f32[i + 2] = 0.9;
                rad_f32[i + 3] = 1.0;
            } else {
                // Dim indoor right half.
                rad_f32[i] = 0.04;
                rad_f32[i + 1] = 0.04;
                rad_f32[i + 2] = 0.05;
                rad_f32[i + 3] = 1.0;
            }
        }
    }
    let depth_f32 =
        unsafe { std::slice::from_raw_parts_mut(raw_ptr.add(off_depth).cast::<f32>(), (lw * lh) as usize) };
    let light_u32 = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.add(off_light_in).cast::<u32>(), (lw * lh) as usize)
    };
    let magenta_spike = pack_rgb9e5(2.5, 0.05, 2.5);
    for y in 0..lh {
        for x in 0..lw {
            let i = (y * lw + x) as usize;
            // Left half far outdoor plane (z ~ 15m), right half near indoor wall (z ~ 2m).
            depth_f32[i] = if x < lw / 2 { 0.01 } else { 0.075 };
            // Plant magenta probe garbage across right half and zero elsewhere.
            light_u32[i] = if x == (lw * 3 / 4) && y == (lh / 2) {
                magenta_spike
            } else {
                0
            };
        }
    }
    let air_u32 = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.add(off_air_in).cast::<u32>(), (aw * ah * ad) as usize)
    };
    air_u32.fill(pack_b10g11r11(8.0, 8.0, 8.0));
    let refl_u32 = unsafe {
        std::slice::from_raw_parts_mut(
            raw_ptr.add(off_refl_in).cast::<u32>(),
            ((lw / 2) * (lh / 2)) as usize,
        )
    };
    refl_u32.fill(pack_b10g11r11(15.0, 18.0, 25.0));

    rad_tex
        .upload_from_host_region(&region, off_rad as u64, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("upload rad");
    depth_tex
        .upload_from_host_region(&region, off_depth as u64, vk::ImageLayout::READ_ONLY_OPTIMAL)
        .expect("upload depth");
    light_tex
        .upload_from_host_region(&region, off_light_in as u64, vk::ImageLayout::GENERAL)
        .expect("upload light");
    air_tex
        .upload_from_host_region(&region, off_air_in as u64, vk::ImageLayout::GENERAL)
        .expect("upload air");
    refl_tex
        .upload_from_host_region(&region, off_refl_in as u64, vk::ImageLayout::GENERAL)
        .expect("upload refl");

    // 3. Execute full M12 spatial pipeline: keep -> mean -> place -> gather -> raise -> air -> reflect.
    for _ in 0..4 {
        let mut rec = ring.begin().expect("begin spatial");
        filter.record_radiance_cells(&mut rec, rad_tex.view, 0.15, 20.0, true);
        filter.record_resolve_diffuse_ex(
            &mut rec,
            light_tex.view,
            Some(depth_tex.view),
            lw,
            lh,
            0.8,
            4.0,
            1.0,
            0.6,
            0.15,
            0.577_350_26,
            true,
        );
        filter.record_clamp_air(&mut rec, air_tex.view, aw, ah, ad, 1.5);
        filter.record_reflect_specular(
            &mut rec,
            refl_tex.view,
            Some(depth_tex.view),
            lw / 2,
            lh / 2,
            lw,
            lh,
            1.0,
            0.0,
            0.15,
            0.577_350_26,
        );
        rec.submit_and_wait().expect("submit spatial");
    }

    let ema_lit = filter.read_ema();
    assert!(ema_lit[3] >= 0.5, "EMA should be initialized, got {ema_lit:?}");
    assert!(
        ema_lit[0] > 0.4 && ema_lit[0] < 1.2,
        "EMA red should stay bounded without runaway, got {ema_lit:?}"
    );

    // Read back light, air, and reflection buffers.
    {
        let mut rec = ring.begin().expect("begin readback");
        let sub_color = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        for img in [light_tex.image, air_tex.image, refl_tex.image] {
            rec.image_barrier(
                img,
                sub_color,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
        }
        let raw = &dev.device;
        let cmd = rec.raw();
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        unsafe {
            raw.cmd_copy_image_to_buffer(
                cmd,
                light_tex.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                region.buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: off_light_out as u64,
                    image_subresource: layers,
                    image_extent: vk::Extent3D { width: lw, height: lh, depth: 1 },
                    ..Default::default()
                }],
            );
            raw.cmd_copy_image_to_buffer(
                cmd,
                air_tex.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                region.buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: off_air_out as u64,
                    image_subresource: layers,
                    image_extent: vk::Extent3D { width: aw, height: ah, depth: ad },
                    ..Default::default()
                }],
            );
            raw.cmd_copy_image_to_buffer(
                cmd,
                refl_tex.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                region.buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: off_refl_out as u64,
                    image_subresource: layers,
                    image_extent: vk::Extent3D { width: lw / 2, height: lh / 2, depth: 1 },
                    ..Default::default()
                }],
            );
        }
        rec.submit_and_wait().expect("submit readback");
    }

    let light_out = unsafe {
        std::slice::from_raw_parts(raw_ptr.add(off_light_out).cast::<u32>(), (lw * lh) as usize)
    };
    let left_px = unpack_rgb9e5(light_out[((lh / 2) * lw + (lw / 4)) as usize]);
    let right_px = unpack_rgb9e5(light_out[((lh / 2) * lw + (lw * 3 / 4)) as usize]);
    let left_luma = 0.2126 * left_px[0] + 0.7152 * left_px[1] + 0.0722 * left_px[2];
    let right_luma = 0.2126 * right_px[0] + 0.7152 * right_px[1] + 0.0722 * right_px[2];

    // Spatial isolation: sunlit left half must be significantly brighter than dark indoor right half.
    assert!(
        left_luma > right_luma * 2.0,
        "expected spatial isolation (left_luma={left_luma:.4}, right_luma={right_luma:.4}, left={left_px:?}, right={right_px:?})"
    );
    // Magenta spike at (3/4, 1/2) must be scrubbed and bounded.
    assert!(
        right_px[0] < 0.6 && right_px[2] < 0.6 && right_px[1] > 0.02,
        "magenta spike not scrubbed or indoor blew out: right={right_px:?}"
    );

    // Volumetric air spike (8.0) must be clamped well below 2.5.
    let air_out = unsafe {
        std::slice::from_raw_parts(raw_ptr.add(off_air_out).cast::<u32>(), (aw * ah * ad) as usize)
    };
    let air_px = unpack_b10g11r11(air_out[0]);
    let air_luma = 0.2126 * air_px[0] + 0.7152 * air_px[1] + 0.0722 * air_px[2];
    assert!(
        air_luma.is_finite() && air_luma < 2.5,
        "air inscattering spike was not clamped: {air_px:?}"
    );

    // Missed-ray specular sky spike (15, 18, 25) must be clamped cleanly.
    let refl_out = unsafe {
        std::slice::from_raw_parts(
            raw_ptr.add(off_refl_out).cast::<u32>(),
            ((lw / 2) * (lh / 2)) as usize,
        )
    };
    let refl_px = unpack_b10g11r11(refl_out[(((lh / 2) / 2) * (lw / 2) + ((lw / 2) * 3 / 4)) as usize]);
    let refl_luma = 0.2126 * refl_px[0] + 0.7152 * refl_px[1] + 0.0722 * refl_px[2];
    assert!(
        refl_luma.is_finite() && refl_luma < 2.0,
        "specular sky spike was not clamped: {refl_px:?}"
    );

    drop(region);
    unsafe { libc::free(raw_ptr) };
}

fn pack_a2b10g10r10_unorm(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let q10 = |v: f32| (v.clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
    let q2 = (a.clamp(0.0, 1.0) * 3.0).round() as u32 & 0x3;
    q10(r) | (q10(g) << 10) | (q10(b) << 20) | (q2 << 30)
}

#[test]
fn m12_air_transmittance_optical_depth_bound() {
    let backend = match VulkanBackend::new(64) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Skipping M12 air transmittance test (no Vulkan GPU): {e:#}");
            return;
        }
    };
    let dev = backend.device.clone();
    let mut ring = CommandRing::new(dev.clone()).expect("CommandRing");
    let mut filter = IndirectLightFilter::new(dev.clone()).expect("IndirectLightFilter");

    let (rw, rh) = (64u32, 36u32);
    let (aw, ah, ad) = (16u32, 16u32, 4u32);
    let rad_tex = VulkanTexture::new_2d(
        dev.clone(),
        rw,
        rh,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )
    .expect("rad_tex");
    let air_tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: aw,
            height: ah,
            depth: ad,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::B10G11R11_UFLOAT_PACK32,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("air_tex");
    let trans_tex = VulkanTexture::new(
        dev.clone(),
        &TextureDesc {
            kind: TextureKind::Tex3D,
            width: aw,
            height: ah,
            depth: ad,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::A2B10G10R10_UNORM_PACK32,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        },
    )
    .expect("trans_tex");

    let align = dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
    let rad_bytes = (rw * rh * 16) as usize;
    let vol_bytes = (aw * ah * ad * 4) as usize;
    let off_rad = 0usize;
    let off_air_in = (off_rad + rad_bytes).next_multiple_of(256);
    let off_trans = (off_air_in + vol_bytes).next_multiple_of(256);
    let off_air_out = (off_trans + vol_bytes).next_multiple_of(256);
    let total = (off_air_out + vol_bytes).next_multiple_of(align);

    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut raw_ptr, align, total) }, 0);
    let host = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u8>(), total) };
    host.fill(0);
    let region =
        unsafe { backend.register_host_memory(raw_ptr, total) }.expect("register_host_memory");

    // Uniform indoor radiance of ~1.0 so EMA = 1.0 and 1.5 * (1 - T) * EMA is easy to check.
    let rad_f32 = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.add(off_rad).cast::<f32>(), (rw * rh * 4) as usize)
    };
    for px in rad_f32.chunks_exact_mut(4) {
        px.copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
    }
    let air_in = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.add(off_air_in).cast::<u32>(), (aw * ah * ad) as usize)
    };
    air_in.fill(pack_b10g11r11(20.0, 18.0, 14.0));
    let trans_in = unsafe {
        std::slice::from_raw_parts_mut(raw_ptr.add(off_trans).cast::<u32>(), (aw * ah * ad) as usize)
    };
    let slice = (aw * ah) as usize;
    // z=0: T=1.000 (clear camera air), z=1: T=0.991 (indoor room), z=2: T=0.950, z=3: T=0.700 (outdoor haze)
    for (z, t) in [1.000f32, 0.991, 0.950, 0.700].into_iter().enumerate() {
        trans_in[z * slice..(z + 1) * slice].fill(pack_a2b10g10r10_unorm(t, t, t, 1.0));
    }

    rad_tex
        .upload_from_host_region(&region, off_rad as u64, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .expect("upload rad");

    {
        let mut rec = ring.begin().expect("begin air_trans");
        let sub_color = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        for img in [air_tex.image, trans_tex.image] {
            rec.image_barrier(
                img,
                sub_color,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
        }
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        unsafe {
            dev.device.cmd_copy_buffer_to_image(
                rec.raw(),
                region.buffer,
                air_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy {
                    buffer_offset: off_air_in as u64,
                    image_subresource: layers,
                    image_extent: vk::Extent3D { width: aw, height: ah, depth: ad },
                    ..Default::default()
                }],
            );
            dev.device.cmd_copy_buffer_to_image(
                rec.raw(),
                region.buffer,
                trans_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy {
                    buffer_offset: off_trans as u64,
                    image_subresource: layers,
                    image_extent: vk::Extent3D { width: aw, height: ah, depth: ad },
                    ..Default::default()
                }],
            );
        }
        rec.image_barrier(
            air_tex.image,
            sub_color,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        rec.image_barrier(
            trans_tex.image,
            sub_color,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        filter.record_radiance_cells(&mut rec, rad_tex.view, 1.0, 20.0, false);
        filter.record_clamp_air_with_trans(
            &mut rec,
            air_tex.view,
            Some(trans_tex.view),
            aw,
            ah,
            ad,
            1.5,
        );
        rec.image_barrier(
            air_tex.image,
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        unsafe {
            dev.device.cmd_copy_image_to_buffer(
                rec.raw(),
                air_tex.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                region.buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: off_air_out as u64,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_extent: vk::Extent3D { width: aw, height: ah, depth: ad },
                    ..Default::default()
                }],
            );
        }
        rec.submit_and_wait().expect("submit air_trans");
    }

    let air_out = unsafe {
        std::slice::from_raw_parts(raw_ptr.add(off_air_out).cast::<u32>(), (aw * ah * ad) as usize)
    };
    let luma = |px: [f32; 3]| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
    let z0 = luma(unpack_b10g11r11(air_out[0]));
    let z1 = luma(unpack_b10g11r11(air_out[slice]));
    let z2 = luma(unpack_b10g11r11(air_out[2 * slice]));
    let z3 = luma(unpack_b10g11r11(air_out[3 * slice]));
    eprintln!("M12 air_trans ema={:?} z0={z0:.5} z1={z1:.5} z2={z2:.5} z3={z3:.5}", filter.read_ema());
    assert!(z0 < 1e-4, "T=1.000 near-camera air must clamp to 0, got {z0}");
    assert!(
        z1 > 0.005 && z1 < 0.025,
        "T=0.991 indoor air must clamp to ~1.5*0.009=0.0135, got {z1}"
    );
    assert!(
        z3 > 0.35 && z3 < 0.55,
        "T=0.700 outdoor haze must preserve ~1.5*0.30=0.45, got {z3}"
    );

    drop(region);
    unsafe { libc::free(raw_ptr) };
}
