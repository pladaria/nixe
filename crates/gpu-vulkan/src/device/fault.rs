use super::DeviceOwner;
use ash::vk;

impl DeviceOwner {
    /// Called only after this device has returned ERROR_DEVICE_LOST.
    #[cold]
    pub(crate) fn log_device_fault(&self) {
        let Some(query) = self.fault_query else {
            log::error!("Vulkan driver fault details unavailable on this device");
            return;
        };
        log_fault_records(self.device.handle(), query);
    }
}

fn log_fault_records(device: vk::Device, query: vk::PFN_vkGetDeviceFaultInfoEXT) {
    // Collect a bounded console report even when the device is lost under memory pressure.
    // vkGetDeviceFaultInfoEXT returns the number actually written and VK_INCOMPLETE on truncation.
    let mut addresses = [vk::DeviceFaultAddressInfoEXT::default(); 16];
    let mut vendors = [vk::DeviceFaultVendorInfoEXT::default(); 16];
    let mut counts = vk::DeviceFaultCountsEXT::default()
        .address_info_count(addresses.len() as u32)
        .vendor_info_count(vendors.len() as u32);
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: addresses.as_mut_ptr(),
        p_vendor_infos: vendors.as_mut_ptr(),
        ..Default::default()
    };
    // SAFETY: the owner keeps the lost device alive, with deviceFault enabled. Both
    // arrays have the specified capacities and no vendor binary was requested.
    let result = unsafe { query(device, &mut counts, &mut info) };
    if !matches!(result, vk::Result::SUCCESS | vk::Result::INCOMPLETE) {
        log::error!("vkGetDeviceFaultInfoEXT failed: {result:?}");
        return;
    }
    log::error!(
        "Vulkan driver fault: {} (addresses={}, vendor records={}, query={result:?})",
        info.description_as_c_str()
            .unwrap_or(c"<invalid description>")
            .to_string_lossy(),
        counts.address_info_count,
        counts.vendor_info_count,
    );
    for entry in addresses.iter().take(counts.address_info_count as usize) {
        log::error!(
            "Vulkan fault address: type={:?} address={:#x} precision={:#x}",
            entry.address_type,
            entry.reported_address,
            entry.address_precision,
        );
    }
    for entry in vendors.iter().take(counts.vendor_info_count as usize) {
        log::error!(
            "Vulkan vendor fault: {} code={:#x} data={:#x}",
            entry
                .description_as_c_str()
                .unwrap_or(c"<invalid description>")
                .to_string_lossy(),
            entry.vendor_fault_code,
            entry.vendor_fault_data,
        );
    }
}
