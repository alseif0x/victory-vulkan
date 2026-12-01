//! 1:1 D3D12 timeline fence abstraction backed by `VK_KHR_timeline_semaphore`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use ash::vk;

use crate::device::VulkanDevice;

pub struct TimelineFence {
    dev: Arc<VulkanDevice>,
    pub semaphore: vk::Semaphore,
    next_value: AtomicU64,
}

impl TimelineFence {
    pub fn new(dev: Arc<VulkanDevice>, initial_value: u64) -> Result<Self> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let semaphore = unsafe {
            dev.device
                .create_semaphore(&create_info, None)
                .context("vkCreateSemaphore(TIMELINE) failed")?
        };
        Ok(Self {
            dev,
            semaphore,
            next_value: AtomicU64::new(initial_value),
        })
    }

    /// Reserves the next monotonically increasing signal value.
    pub fn reserve_signal(&self) -> u64 {
        self.next_value.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Reads the current GPU/host completed counter value without blocking.
    pub fn current_value(&self) -> Result<u64> {
        unsafe {
            self.dev
                .device
                .get_semaphore_counter_value(self.semaphore)
                .context("vkGetSemaphoreCounterValue failed")
        }
    }

    /// Blocks the calling host thread until the timeline semaphore reaches `value`.
    pub fn wait_host(&self, value: u64, timeout_ns: u64) -> Result<()> {
        let sems = [self.semaphore];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe {
            self.dev
                .device
                .wait_semaphores(&wait_info, timeout_ns)
                .context("vkWaitSemaphores failed")
        }
    }

    /// Signals the timeline semaphore from the host CPU.
    pub fn signal_host(&self, value: u64) -> Result<()> {
        let signal_info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        unsafe {
            self.dev
                .device
                .signal_semaphore(&signal_info)
                .context("vkSignalSemaphore failed")
        }
    }
}

impl Drop for TimelineFence {
    fn drop(&mut self) {
        unsafe {
            self.dev.device.destroy_semaphore(self.semaphore, None);
        }
    }
}
