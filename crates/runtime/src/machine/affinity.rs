//! Host placement for the two ordered GPU workers, independent of guest affinity.
use crate::RunnableProcess;
#[cfg(target_os = "linux")]
pub(crate) use linux::bind;

/// The command worker can spawn a copier later. Restore the inherited CPU set
/// there so that it does not compete for the command worker's physical core.
#[derive(Default)]
pub struct CommandAffinity {
    #[cfg(target_os = "linux")]
    masks: Option<(rustix::thread::CpuSet, rustix::thread::CpuSet)>,
}

impl CommandAffinity {
    pub fn bind_commands(&self) {
        #[cfg(target_os = "linux")]
        if let Some((commands, _)) = &self.masks {
            bind(commands);
        }
    }

    pub fn restore(&self) {
        #[cfg(target_os = "linux")]
        if let Some((_, inherited)) = &self.masks {
            bind(inherited);
        }
    }
}

impl RunnableProcess {
    /// Called by the graphics preparation worker after creating renderer and
    /// compiler threads. They must inherit the initial host mask.
    pub fn bind_graphics_workers(&self) -> CommandAffinity {
        #[cfg(target_os = "linux")]
        if !self.uses_nvn_hle()
            && let Some(runtime) = self.runtime.get().and_then(std::sync::Weak::upgrade)
            && let Some(plan) = linux::detect()
            && bind(&plan.preparation)
        {
            log::debug!(
                "Host CPU affinity for split graphics: commands={:?}, preparation={:?}, vCPUs={:?}",
                plan.commands,
                plan.preparation,
                plan.guest
            );
            let guest = std::sync::Arc::new(plan.guest);
            for signal in &runtime.signals {
                signal.set_host_affinity(guest.clone());
            }
            return CommandAffinity {
                masks: Some((plan.commands, plan.inherited)),
            };
        }
        CommandAffinity::default()
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};
    use std::{collections::BTreeMap, fs, io};

    pub(super) struct Plan {
        pub inherited: CpuSet,
        pub commands: CpuSet,
        pub preparation: CpuSet,
        pub guest: CpuSet,
    }

    pub(crate) fn bind(mask: &CpuSet) -> bool {
        if let Err(error) = sched_setaffinity(None, mask) {
            log::warn!("Failed to set host CPU affinity for {mask:?}: {error}");
            return false;
        }
        true
    }

    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/thread.cpp#L578-L611
    pub(super) fn detect() -> Option<Plan> {
        let inherited = sched_getaffinity(None).ok()?;
        let efficiency = match fs::read_to_string("/sys/devices/cpu_atom/cpus") {
            Ok(list) => cpu_list(&list)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => CpuSet::new(),
            Err(_) => return None,
        };
        plan(inherited, |cpu| {
            let read =
                |file: &str| fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{file}"));
            let id = |file| read(file).ok()?.trim().parse::<u32>().ok();
            let package = id("topology/physical_package_id")?;
            let core = id("topology/core_id")?;
            let capacity = match read("cpu_capacity") {
                Ok(value) => value.trim().parse::<u32>().ok()?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    if efficiency.is_set(cpu) {
                        512
                    } else {
                        1024
                    }
                }
                Err(_) => return None,
            };
            Some(((package, core), capacity.min(1024) >> 3))
        })
    }

    fn cpu_list(s: &str) -> Option<CpuSet> {
        let mut set = CpuSet::new();
        for entry in s.trim().split(',') {
            let (start, end) = entry.split_once('-').unwrap_or((entry, entry));
            let (start, end) = (start.parse::<usize>().ok()?, end.parse::<usize>().ok()?);
            if start > end || end >= CpuSet::MAX_CPU {
                return None;
            }
            for cpu in start..=end {
                set.set(cpu);
            }
        }
        Some(set)
    }

    // Leave the first available core for guests and the OS. Count cores of
    // the fastest class, including only logical CPUs allowed by the launcher.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/core_pinning.cpp#L11-L46
    fn plan(
        inherited: CpuSet,
        topology: impl Fn(usize) -> Option<((u32, u32), u32)>,
    ) -> Option<Plan> {
        let mut cores = BTreeMap::<_, Vec<usize>>::new();
        let mut fastest = 0;
        for cpu in (0..CpuSet::MAX_CPU).filter(|&cpu| inherited.is_set(cpu)) {
            let (key, rank) = topology(cpu)?;
            if rank > fastest {
                cores.clear();
                fastest = rank;
            }
            if rank == fastest {
                cores.entry(key).or_default().push(cpu);
            }
        }
        if cores.len() < 6 {
            return None;
        }
        let mut plan = Plan {
            inherited,
            commands: CpuSet::new(),
            preparation: CpuSet::new(),
            guest: CpuSet::new(),
        };
        for (index, siblings) in cores.into_values().enumerate() {
            let mask = match index {
                1 => &mut plan.commands,
                2 => &mut plan.preparation,
                _ => &mut plan.guest,
            };
            for cpu in siblings {
                mask.set(cpu);
            }
        }
        Some(plan)
    }

    #[test]
    fn only_allowed_siblings_of_fast_cores_are_assigned() {
        // Two packages reuse core numbers. CPUs 0 and 4 are efficiency cores,
        // CPU 11 is excluded by the launcher, and CPU 14 is a sibling of 6.
        let allowed = cpu_list("0-10,14\n").unwrap();
        let assignment = plan(allowed, |cpu| {
            let id = (cpu % 8) as u32;
            Some((
                (id / 4, id % 4),
                if id.is_multiple_of(4) { 64 } else { 128 },
            ))
        })
        .unwrap();
        assert_eq!(assignment.commands, cpu_list("2,10").unwrap());
        assert_eq!(assignment.preparation, cpu_list("3").unwrap());
        assert_eq!(assignment.guest, cpu_list("1,5-7,9,14").unwrap());
    }

    #[test]
    fn insufficient_or_incomplete_topology_retains_host_scheduling() {
        let cpus = cpu_list("0-11").unwrap();
        let core = |cpu: usize| (0, (cpu % 6) as u32);
        assert!(
            plan(cpus, |cpu| Some((
                core(cpu),
                if cpu % 6 == 1 { 64 } else { 128 }
            )))
            .is_none()
        );
        assert!(plan(cpus, |cpu| (cpu != 8).then_some((core(cpu), 128))).is_none());
        assert!(cpu_list("7-2").is_none());
        assert!(cpu_list(&CpuSet::MAX_CPU.to_string()).is_none());
    }
}
