//! Peak memory use of this process, as the operating system counts it.

#[derive(Clone, Copy, Debug)]
pub struct PeakMemory {
    /// Most physical memory mapped at once, in bytes. Includes the pages of the
    /// model file that the CPU read, but not those that only the GPU read.
    pub resident: u64,
    /// macOS only: the figure Activity Monitor and the system's memory limits
    /// use. Leaves out pages of the model file, because the system can drop
    /// those without swapping, and any other pages that only the GPU has used.
    /// The Metal backend makes sure that it has none of the latter.
    pub footprint: Option<u64>,
}

/// What this process takes now, in bytes, without the pages of the model file. On macOS
/// this is the footprint, whose peak is in [`PeakMemory`].
#[cfg(target_os = "macos")]
pub fn memory_now() -> Option<u64> {
    usage().map(|info| info.ri_phys_footprint)
}

#[cfg(not(target_os = "macos"))]
pub fn memory_now() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("RssAnon:"))?;
    let kilobytes: u64 = line.trim().strip_suffix(" kB")?.parse().ok()?;
    Some(kilobytes * 1024)
}

pub fn peak_memory() -> PeakMemory {
    // SAFETY: `rusage` is plain data for which zeroes are valid, and getrusage
    // only writes to the struct it is given.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        let status = libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        assert_eq!(status, 0, "getrusage fails only for invalid arguments");
        usage
    };
    // Linux counts in kilobytes, macOS in bytes.
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    PeakMemory {
        resident: usage.ru_maxrss as u64 * unit,
        footprint: peak_footprint(),
    }
}

#[cfg(target_os = "macos")]
fn peak_footprint() -> Option<u64> {
    usage().map(|info| info.ri_lifetime_max_phys_footprint)
}

#[cfg(target_os = "macos")]
fn usage() -> Option<libc::rusage_info_v4> {
    // SAFETY: `rusage_info_v4` is plain data for which zeroes are valid, and it
    // is the type that RUSAGE_INFO_V4 makes proc_pid_rusage write.
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let status = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&raw mut info).cast::<libc::rusage_info_t>(),
        );
        (status == 0).then_some(info)
    }
}

#[cfg(not(target_os = "macos"))]
fn peak_footprint() -> Option<u64> {
    None
}
