//! What a benchmark ran on. The numbers come from `/proc`, so they are only
//! known on Linux.

use std::fs;

use serde::Serialize;

#[derive(Serialize)]
pub struct Machine {
    pub cpu: Option<String>,
    pub ram_bytes: Option<u64>,
    pub rustc: &'static str,
}

impl Machine {
    pub fn detect() -> Self {
        Machine {
            cpu: read_field("/proc/cpuinfo", "model name"),
            ram_bytes: read_field("/proc/meminfo", "MemTotal").and_then(|value| kilobytes(&value)),
            rustc: env!("RUSTC_VERSION"),
        }
    }
}

/// Physical memory this process uses now.
pub fn resident_bytes() -> Option<u64> {
    kilobytes(&read_field("/proc/self/status", "VmRSS")?)
}

fn read_field(path: &str, name: &str) -> Option<String> {
    field(&fs::read_to_string(path).ok()?, name)
}

/// Finds the first `name: value` line.
fn field(text: &str, name: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == name).then(|| value.trim().to_string())
    })
}

/// Reads a value such as `1024 kB`, where `/proc` means 1,024-byte units.
fn kilobytes(value: &str) -> Option<u64> {
    let number = value.strip_suffix(" kB")?;
    Some(number.parse::<u64>().ok()? * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fields_in_the_proc_format() {
        let status = "Name:\tvf\nVmPeak:\t    9000 kB\nVmRSS:\t    2048 kB\n";
        let rss = field(status, "VmRSS").unwrap();
        assert_eq!(rss, "2048 kB");
        assert_eq!(kilobytes(&rss), Some(2048 * 1024));
        assert_eq!(field(status, "VmSwap"), None);
    }
}
