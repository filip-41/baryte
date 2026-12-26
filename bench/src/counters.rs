//! Per-process hardware counters (retired instructions & cycles) and peak RSS measurement.
//!
//! - macOS: reads `proc_pid_rusage(..., RUSAGE_INFO_V4, ...)` (`ri_instructions`, `ri_cycles`,
//!   `ri_phys_footprint` / `getrusage` `ru_maxrss`).
//! - Linux: opens user-space `PERF_TYPE_HARDWARE` (`PERF_COUNT_HW_INSTRUCTIONS` and
//!   `PERF_COUNT_HW_CPU_CYCLES`) via `perf_event_open` on first use; degrades gracefully under
//!   restricted `perf_event_paranoid` or VMs.

/// Snapshot of retired instructions and CPU cycles for the current process/thread.
#[derive(Debug, Clone, Copy, Default)]
pub struct HwCounters {
    pub instructions: u64,
    pub cycles: u64,
}

/// Read native retired instructions and cycles when available on the host OS.
pub fn read_hw_counters() -> Option<HwCounters> {
    platform::read_hw_counters()
}

/// Read current process peak RSS in bytes (best-effort across macOS and Linux).
pub fn read_peak_rss_bytes() -> Option<u64> {
    platform::read_peak_rss_bytes()
}

/// Read child process peak RSS (`RUSAGE_CHILDREN`) delta/watermark helper.
/// On Unix, `wait4` returns exact per-child `ru_maxrss`; see `measure_child_rss`.
#[cfg(unix)]
pub fn maxrss_to_bytes(ru_maxrss: libc::c_long) -> u64 {
    if ru_maxrss <= 0 {
        return 0;
    }
    #[cfg(target_os = "macos")]
    {
        // macOS reports ru_maxrss in bytes.
        ru_maxrss as u64
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Linux and BSDs report ru_maxrss in KiB.
        (ru_maxrss as u64).saturating_mul(1024)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::HwCounters;

    const RUSAGE_INFO_V4: libc::c_int = 4;

    /// Matches Apple `<sys/resource.h>` `struct rusage_info_v4`.
    #[repr(C)]
    #[derive(Default)]
    struct RusageInfoV4 {
        ri_uuid: [u8; 16],
        _pad0: [u64; 29],
        ri_instructions: u64,
        ri_cycles: u64,
        _pad1: [u64; 5],
    }

    unsafe extern "C" {
        fn proc_pid_rusage(
            pid: libc::c_int,
            flavor: libc::c_int,
            buffer: *mut libc::c_void,
        ) -> libc::c_int;
    }

    pub fn read_hw_counters() -> Option<HwCounters> {
        let mut info = RusageInfoV4::default();
        // SAFETY: `info` is valid, properly aligned, and matches Apple's `rusage_info_v4` layout.
        let rc = unsafe {
            proc_pid_rusage(
                libc::getpid(),
                RUSAGE_INFO_V4,
                (&mut info as *mut RusageInfoV4).cast::<libc::c_void>(),
            )
        };
        if rc == 0 && info.ri_instructions != 0 {
            Some(HwCounters {
                instructions: info.ri_instructions,
                cycles: info.ri_cycles,
            })
        } else {
            None
        }
    }

    pub fn read_peak_rss_bytes() -> Option<u64> {
        let mut ru: libc::rusage =
            // SAFETY: `libc::rusage` is a plain C struct where all-zeroes is valid.
            unsafe { std::mem::zeroed() };
        // SAFETY: Valid pointer to `rusage` struct.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 && ru.ru_maxrss > 0 {
            Some(super::maxrss_to_bytes(ru.ru_maxrss))
        } else {
            None
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::HwCounters;
    use std::sync::OnceLock;

    const PERF_TYPE_HARDWARE: u32 = 0;
    const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
    const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
    const PERF_FLAG_FD_CLOEXEC: libc::c_ulong = 8;

    #[repr(C)]
    struct PerfEventAttr {
        type_: u32,
        size: u32,
        config: u64,
        sample_period_or_freq: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events_or_watermark: u32,
        bp_type: u32,
        config1: u64,
        config2: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        reserved2: u16,
        aux_sample_size: u32,
        reserved3: u32,
        sig_data: u64,
        config3: u64,
    }

    static PERF_FDS: OnceLock<Option<[libc::c_int; 2]>> = OnceLock::new();

    fn open_counter(config: u64) -> Option<libc::c_int> {
        // bit 1 = inherit (include worker threads on parallel benches), bit 5 = exclude_kernel, bit 6 = exclude_hv
        let flags = (1u64 << 1) | (1u64 << 5) | (1u64 << 6);
        let attr = PerfEventAttr {
            type_: PERF_TYPE_HARDWARE,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config,
            sample_period_or_freq: 0,
            sample_type: 0,
            read_format: 0,
            flags,
            wakeup_events_or_watermark: 0,
            bp_type: 0,
            config1: 0,
            config2: 0,
            branch_sample_type: 0,
            sample_regs_user: 0,
            sample_stack_user: 0,
            clockid: 0,
            sample_regs_intr: 0,
            aux_watermark: 0,
            sample_max_stack: 0,
            reserved2: 0,
            aux_sample_size: 0,
            reserved3: 0,
            sig_data: 0,
            config3: 0,
        };
        // SAFETY: `perf_event_open` syscall with valid `PerfEventAttr` pointer for calling thread.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &attr as *const PerfEventAttr,
                0 as libc::pid_t,
                -1 as libc::c_int,
                -1 as libc::c_int,
                PERF_FLAG_FD_CLOEXEC,
            )
        } as libc::c_int;
        (fd >= 0).then_some(fd)
    }

    pub fn read_hw_counters() -> Option<HwCounters> {
        let fds = PERF_FDS
            .get_or_init(|| {
                let insn_fd = open_counter(PERF_COUNT_HW_INSTRUCTIONS)?;
                let Some(cyc_fd) = open_counter(PERF_COUNT_HW_CYCLES) else {
                    // SAFETY: `insn_fd` is an open file descriptor owned by this initializer.
                    unsafe {
                        libc::close(insn_fd);
                    }
                    return None;
                };
                Some([insn_fd, cyc_fd])
            })
            .as_ref()?;
        let mut vals = [0u64; 2];
        for (i, &fd) in fds.iter().enumerate() {
            // SAFETY: Reading 8 bytes into a valid u64 from an open perf_event fd.
            let n = unsafe {
                libc::read(
                    fd,
                    (&mut vals[i] as *mut u64).cast::<libc::c_void>(),
                    std::mem::size_of::<u64>(),
                )
            };
            if n != std::mem::size_of::<u64>() as isize {
                return None;
            }
        }
        Some(HwCounters {
            instructions: vals[0],
            cycles: vals[1],
        })
    }

    pub fn read_peak_rss_bytes() -> Option<u64> {
        let mut ru: libc::rusage =
            // SAFETY: `libc::rusage` is a plain C struct where all-zeroes is valid.
            unsafe { std::mem::zeroed() };
        // SAFETY: Valid pointer to `rusage` struct.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 && ru.ru_maxrss > 0 {
            Some(super::maxrss_to_bytes(ru.ru_maxrss))
        } else {
            None
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod platform {
    use super::HwCounters;

    pub fn read_hw_counters() -> Option<HwCounters> {
        None
    }

    pub fn read_peak_rss_bytes() -> Option<u64> {
        None
    }
}
