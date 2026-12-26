//! # The computer's memory, on every system
//!
//! tensmem reads the memory from Linux's `/proc/meminfo` and says nothing elsewhere. This asks Windows as well, for a
//! program that has to tell a person what their computer can run (`tensrun start`).

/// The system's memory and what of it programs can have now (free, or holding only copies of files the system can drop),
/// in bytes. `None` where the system was not asked: macOS, whose `sysctl` and `vm_stat` programs say it.
pub fn memory() -> Option<(u64, u64)> {
    let cpu = tensmem::device::list_devices().into_iter().find(|d| d.id.is_host())?;
    cpu.total_bytes.zip(cpu.free_bytes).or_else(from_windows)
}

#[cfg(not(windows))]
fn from_windows() -> Option<(u64, u64)> {
    None
}

/// `GlobalMemoryStatusEx`, of kernel32, which every Windows program has loaded.
#[cfg(windows)]
fn from_windows() -> Option<(u64, u64)> {
    /// MEMORYSTATUSEX (sysinfoapi.h).
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status { length: std::mem::size_of::<Status>() as u32, ..Status::default() };
    // SAFETY: the function writes one MEMORYSTATUSEX, which `Status` lays out field by field, to a place we own, and reads
    // only its length from it, which is set as it asks.
    let done = unsafe { GlobalMemoryStatusEx(&mut status) };
    (done != 0).then_some((status.total_physical, status.available_physical))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_memory_is_known_where_it_can_be_asked() {
        let asked = super::memory();
        if cfg!(any(windows, target_os = "linux")) {
            let (total, available) = asked.expect("this system says");
            assert!(total >= 1 << 29 && available > 0 && available <= total, "{available} of {total}");
        }
    }
}
