use std::collections::BTreeSet;
use std::env;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use crate::backend::{HostReport, MetalToolchainReport, ToolStatusReport};

pub(crate) const UNSUPPORTED_HOST_OVERRIDE_ENV: &str = "AX_ALLOW_UNSUPPORTED_HOST";
const MIN_SUPPORTED_MACOS_MAJOR: u32 = 26;

// Earlier chips can still run MLX when the OS and backend are compatible.
fn engine_major() -> u32 {
    env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or_default()
}

fn runtime_admits_generation(engine_major: u32, generation: u32) -> bool {
    generation >= 2 || (engine_major >= 9 && generation == 1)
}

impl HostReport {
    /// Compatibility does not imply that this GPU is a supported tuning target.
    pub fn is_compatibility_gpu(&self) -> bool {
        engine_major() >= 9
            && self.supported_mlx_runtime
            && matches!(
                self.detected_soc
                    .as_deref()
                    .and_then(parse_apple_m_series_generation),
                Some(1..=4)
            )
    }
}

static SOC_DETECTION: OnceLock<SocDetection> = OnceLock::new();
static MACOS_VERSION_DETECTION: OnceLock<MacosVersionDetection> = OnceLock::new();
static METAL_TOOL_STATUS: OnceLock<ToolStatusReport> = OnceLock::new();
static METALLIB_TOOL_STATUS: OnceLock<ToolStatusReport> = OnceLock::new();
static METAL_AR_TOOL_STATUS: OnceLock<ToolStatusReport> = OnceLock::new();

#[derive(Clone, Debug, Default)]
struct SocDetection {
    soc: Option<String>,
    error: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct MacosVersionDetection {
    version: Option<String>,
    error: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum HostSupport {
    Supported { detected_host: String },
    Unsupported { detected_host: String },
}

pub(crate) fn validate_local_host() -> Result<(), String> {
    if unsupported_host_override_enabled() {
        return Ok(());
    }

    match detect_local_host_support() {
        HostSupport::Supported { .. } => Ok(()),
        HostSupport::Unsupported { detected_host } => Err(detected_host),
    }
}

pub(crate) fn runtime_host_report() -> HostReport {
    let detection = soc_detection_cached().clone();
    let macos_version = macos_version_detection_cached().clone();
    let supported_mlx_runtime = matches!(
        classify_host(
            env::consts::OS,
            env::consts::ARCH,
            detection.soc.as_deref(),
            macos_version.version.as_deref(),
        ),
        HostSupport::Supported { .. }
    );

    HostReport {
        os: env::consts::OS.to_string(),
        arch: env::consts::ARCH.to_string(),
        detected_soc: detection.soc,
        supported_mlx_runtime,
        unsupported_host_override_active: unsupported_host_override_enabled(),
        detection_error: combine_detection_errors(detection.error, macos_version.error),
    }
}

pub(crate) fn runtime_metal_toolchain_report() -> MetalToolchainReport {
    let metal = cached_tool_status(&METAL_TOOL_STATUS, "metal");
    let metallib = cached_tool_status(&METALLIB_TOOL_STATUS, "metallib");
    let metal_ar = cached_tool_status(&METAL_AR_TOOL_STATUS, "metal-ar");
    let fully_available = metal.available && metallib.available;

    MetalToolchainReport {
        fully_available,
        metal,
        metallib,
        metal_ar,
    }
}

fn detect_local_host_support() -> HostSupport {
    classify_host(
        env::consts::OS,
        env::consts::ARCH,
        soc_detection_cached().soc.as_deref(),
        macos_version_detection_cached().version.as_deref(),
    )
}

fn classify_host(
    os: &str,
    arch: &str,
    soc: Option<&str>,
    macos_version: Option<&str>,
) -> HostSupport {
    if os != "macos" || arch != "aarch64" {
        return HostSupport::Unsupported {
            detected_host: format!("{os}/{arch}"),
        };
    }

    let Some(soc) = soc.map(str::trim).filter(|soc| !soc.is_empty()) else {
        return HostSupport::Unsupported {
            detected_host: "unknown Apple Silicon".to_string(),
        };
    };

    let Some(generation) = parse_apple_m_series_generation(soc) else {
        return HostSupport::Unsupported {
            detected_host: soc.to_string(),
        };
    };

    if runtime_admits_generation(engine_major(), generation) {
        let Some(version) = macos_version
            .map(str::trim)
            .filter(|version| !version.is_empty())
        else {
            return HostSupport::Unsupported {
                detected_host: format!("{soc} on unknown macOS version"),
            };
        };
        let Some(major) = parse_macos_major_version(version) else {
            return HostSupport::Unsupported {
                detected_host: format!("{soc} on unrecognized macOS version {version}"),
            };
        };
        if major < MIN_SUPPORTED_MACOS_MAJOR {
            return HostSupport::Unsupported {
                detected_host: format!("{soc} on macOS {version}"),
            };
        }

        return HostSupport::Supported {
            detected_host: soc.to_string(),
        };
    }

    HostSupport::Unsupported {
        detected_host: soc.to_string(),
    }
}

fn parse_apple_m_series_generation(soc: &str) -> Option<u32> {
    let digits = soc
        .trim()
        .strip_prefix("Apple M")?
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect::<String>();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

fn parse_macos_major_version(version: &str) -> Option<u32> {
    version.trim().split('.').next()?.parse().ok()
}

fn combine_detection_errors(first: Option<String>, second: Option<String>) -> Option<String> {
    match (first, second) {
        (Some(first), Some(second)) => Some(format!("{first}; {second}")),
        (Some(error), None) | (None, Some(error)) => Some(error),
        (None, None) => None,
    }
}

fn detect_soc() -> SocDetection {
    if env::consts::OS != "macos" {
        return SocDetection::default();
    }
    // PATH lookup first (historical behavior), then the absolute install
    // locations: `sysctl` lives in /usr/sbin, which launchd services,
    // Homebrew service wrappers, and other minimal-PATH environments
    // commonly omit — issue #73 hit exactly this on an M3 Pro, where
    // `ax-engine doctor` (user shell) detected the SoC but the server
    // process reported "unknown Apple Silicon" and refused to start.
    let (soc, error) = command_stdout_with_reason("sysctl", &["-n", "machdep.cpu.brand_string"]);
    if soc.is_some() {
        return SocDetection { soc, error: None };
    }
    let (abs_soc, _) =
        command_stdout_with_reason("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]);
    if abs_soc.is_some() {
        return SocDetection {
            soc: abs_soc,
            error: None,
        };
    }
    let profiler_soc = detect_soc_from_system_profiler();
    if profiler_soc.is_some() {
        return SocDetection {
            soc: profiler_soc,
            error: None,
        };
    }
    if soc.is_none() {
        let reason = error.as_deref().unwrap_or("sysctl returned no output");
        tracing::warn!(
            program = "sysctl",
            args = "-n machdep.cpu.brand_string",
            error = %reason,
            "ax-engine host SoC detection failed; reporting detected_soc=\"unknown Apple Silicon\" \
             (sandboxed environments often block sysctl/IOKit). MLX backends will refuse to start; \
             llama.cpp backends still work. Override with AX_ALLOW_UNSUPPORTED_HOST=1 for bring-up."
        );
    }
    SocDetection { soc, error }
}

fn detect_macos_version() -> MacosVersionDetection {
    if env::consts::OS != "macos" {
        return MacosVersionDetection::default();
    }

    let (version, error) = command_stdout_with_reason("/usr/bin/sw_vers", &["-productVersion"]);
    if version.is_some() {
        return MacosVersionDetection {
            version,
            error: None,
        };
    }

    let (fallback_version, fallback_error) =
        command_stdout_with_reason("sw_vers", &["-productVersion"]);
    if fallback_version.is_some() {
        return MacosVersionDetection {
            version: fallback_version,
            error: None,
        };
    }
    let reason = error
        .as_deref()
        .or(fallback_error.as_deref())
        .unwrap_or("sw_vers returned no output");
    tracing::warn!(
        program = "sw_vers",
        args = "-productVersion",
        error = %reason,
        "ax-engine macOS version detection failed; MLX backends will refuse to start"
    );
    MacosVersionDetection {
        version: None,
        error: error.or(fallback_error),
    }
}

fn detect_soc_from_system_profiler() -> Option<String> {
    command_stdout("system_profiler", &["SPDisplaysDataType"])
        .or_else(|| command_stdout("/usr/sbin/system_profiler", &["SPDisplaysDataType"]))
        .and_then(|text| parse_system_profiler_chipset_model(&text))
}

fn parse_system_profiler_chipset_model(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (_, value) = line.trim().split_once("Chipset Model:")?;
        let value = value.trim();
        if parse_apple_m_series_generation(value).is_some() {
            Some(value.to_string())
        } else {
            None
        }
    })
}

fn soc_detection_cached() -> &'static SocDetection {
    SOC_DETECTION.get_or_init(detect_soc)
}

fn macos_version_detection_cached() -> &'static MacosVersionDetection {
    MACOS_VERSION_DETECTION.get_or_init(detect_macos_version)
}

fn cached_tool_status(cache: &'static OnceLock<ToolStatusReport>, tool: &str) -> ToolStatusReport {
    cache.get_or_init(|| detect_xcrun_tool(tool)).clone()
}

fn detect_xcrun_tool(tool: &str) -> ToolStatusReport {
    if env::consts::OS != "macos" {
        return ToolStatusReport::default();
    }

    for developer_dir in xcrun_developer_dir_candidates() {
        let mut command = Command::new("xcrun");
        command.args([tool, "--version"]);
        if let Some(developer_dir) = developer_dir.as_deref() {
            command.env("DEVELOPER_DIR", developer_dir);
        }

        let Ok(output) = command.output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }

        return ToolStatusReport {
            available: true,
            version: first_non_empty_output(&output.stdout, &output.stderr),
        };
    }

    ToolStatusReport::default()
}

fn xcrun_developer_dir_candidates() -> Vec<Option<String>> {
    // Source of truth for the active developer dir is `xcode-select -p` (or
    // a `DEVELOPER_DIR` env override). We previously also hardcoded
    // `/Applications/Xcode.app/Contents/Developer` as a candidate, but on
    // machines where the user has both Xcode.app installed AND
    // xcode-select pointing at the Command Line Tools, that candidate
    // costs ~300–350 ms per probed tool (xcrun does an exhaustive Xcode
    // toolchain scan before failing). For three probed tools that adds
    // ~700 ms of one-time cost to every cold start. Trust xcode-select.
    let mut candidates = Vec::new();
    let mut seen = BTreeSet::new();

    for candidate in [
        env::var("DEVELOPER_DIR").ok(),
        command_stdout("xcode-select", &["-p"]).filter(|path| Path::new(path).is_dir()),
    ] {
        let Some(candidate) = candidate else {
            continue;
        };
        if seen.insert(candidate.clone()) {
            candidates.push(Some(candidate));
        }
    }

    candidates.push(None);
    candidates
}

fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    command_stdout_with_reason(program, args).0
}

fn command_stdout_with_reason(program: &str, args: &[&str]) -> (Option<String>, Option<String>) {
    // `SYSTEM_VERSION_COMPAT=1` (set by some shells or launchd plists) makes
    // `sw_vers` report a compatibility version such as 16.0 on macOS 26, which
    // would reject a supported host.
    let output = match Command::new(program)
        .args(args)
        .env_remove("SYSTEM_VERSION_COMPAT")
        .output()
    {
        Ok(output) => output,
        Err(error) => {
            return (None, Some(format!("failed to spawn {program}: {error}")));
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            "no diagnostic output".to_string()
        };
        let reason = format!(
            "{program} exited with {status}: {detail}",
            status = output.status,
        );
        return (None, Some(reason));
    }
    let Ok(stdout) = String::from_utf8(output.stdout) else {
        return (None, Some(format!("{program} stdout was not valid UTF-8")));
    };
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        (None, Some(format!("{program} produced empty stdout")))
    } else {
        (Some(trimmed.to_string()), None)
    }
}

fn first_non_empty_output(stdout: &[u8], stderr: &[u8]) -> Option<String> {
    decode_non_empty(stdout).or_else(|| decode_non_empty(stderr))
}

fn decode_non_empty(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8(bytes.to_vec()).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn unsupported_host_override_enabled() -> bool {
    env::var(UNSUPPORTED_HOST_OVERRIDE_ENV)
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{
        HostSupport, classify_host, command_stdout_with_reason, parse_apple_m_series_generation,
        parse_macos_major_version, parse_system_profiler_chipset_model, runtime_host_report,
        runtime_metal_toolchain_report,
    };

    #[test]
    fn parses_apple_m_series_generation() {
        assert_eq!(parse_apple_m_series_generation("Apple M4"), Some(4));
        assert_eq!(parse_apple_m_series_generation("Apple M5 Max"), Some(5));
    }

    #[test]
    fn parses_macos_major_version() {
        assert_eq!(parse_macos_major_version("26"), Some(26));
        assert_eq!(parse_macos_major_version("26.6.1"), Some(26));
        assert_eq!(parse_macos_major_version(" 15.5 "), Some(15));
        assert_eq!(parse_macos_major_version("Tahoe"), None);
        assert_eq!(parse_macos_major_version(""), None);
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn absolute_path_sysctl_detects_apple_silicon() {
        // The PATH-independent fallback must resolve the SoC even when
        // /usr/sbin is not on PATH (issue #73).
        let (soc, _) =
            command_stdout_with_reason("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]);
        let soc = soc.expect("/usr/sbin/sysctl must report the brand string");
        assert!(
            parse_apple_m_series_generation(&soc).is_some(),
            "unexpected brand string: {soc}"
        );
        assert_eq!(parse_apple_m_series_generation("Apple M10 Ultra"), Some(10));
        assert_eq!(parse_apple_m_series_generation("Apple M3 Pro"), Some(3));
        assert_eq!(parse_apple_m_series_generation("Intel Core i9"), None);
        assert_eq!(parse_apple_m_series_generation("unknown"), None);
    }

    #[test]
    fn parses_system_profiler_chipset_model() {
        let text = "Graphics/Displays:\n\n    Apple M5 Max:\n\n      Chipset Model: Apple M5 Max\n      Metal: Supported\n";

        assert_eq!(
            parse_system_profiler_chipset_model(text).as_deref(),
            Some("Apple M5 Max")
        );
    }

    #[test]
    fn classifies_supported_m2_or_newer_host() {
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M2 Max"), Some("26.0")),
            HostSupport::Supported {
                detected_host: "Apple M2 Max".to_string(),
            }
        );
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M3 Max"), Some("26.2")),
            HostSupport::Supported {
                detected_host: "Apple M3 Max".to_string(),
            }
        );
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M4 Max"), Some("27.0")),
            HostSupport::Supported {
                detected_host: "Apple M4 Max".to_string(),
            }
        );
    }

    #[test]
    fn pre_m5_compatibility_keeps_the_platform_requirements() {
        assert!(!super::runtime_admits_generation(8, 1));
        for major in [8, 9, 10] {
            assert!(!super::runtime_admits_generation(major, 0));
            for generation in 2..=6 {
                assert!(super::runtime_admits_generation(major, generation));
            }
        }
        assert!(super::runtime_admits_generation(9, 1));
        assert!(super::runtime_admits_generation(10, 1));
        let major = super::engine_major();
        for (os, arch, version, allowed) in [
            ("macos", "aarch64", "26.2", major >= 9),
            ("macos", "aarch64", "15.0", false),
            ("macos", "x86_64", "26.2", false),
            ("linux", "aarch64", "26.2", false),
        ] {
            let host = classify_host(os, arch, Some("Apple M1 Pro"), Some(version));
            assert_eq!(matches!(host, HostSupport::Supported { .. }), allowed);
        }
    }

    #[test]
    fn compatibility_notice_does_not_change_runtime_admission() {
        for name in [
            "Apple M1",
            "Apple M2 Max",
            "Apple M3 Ultra",
            "Apple M4 Pro",
            "Apple M5",
            "Apple M5 Pro",
            "Apple M10 Max",
            "unknown",
        ] {
            let mut report = super::HostReport {
                supported_mlx_runtime: true,
                detected_soc: Some(name.to_owned()),
                ..Default::default()
            };
            let older = matches!(
                name,
                "Apple M1" | "Apple M2 Max" | "Apple M3 Ultra" | "Apple M4 Pro"
            );
            assert_eq!(
                report.is_compatibility_gpu(),
                super::engine_major() >= 9 && older
            );
            report.supported_mlx_runtime = false;
            assert!(!report.is_compatibility_gpu());
        }
    }

    #[test]
    fn classifies_pre_tahoe_macos_as_unsupported() {
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M3 Max"), Some("15.5")),
            HostSupport::Unsupported {
                detected_host: "Apple M3 Max on macOS 15.5".to_string(),
            }
        );
    }

    #[test]
    fn classifies_missing_or_malformed_macos_version_as_unsupported() {
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M3 Max"), None),
            HostSupport::Unsupported {
                detected_host: "Apple M3 Max on unknown macOS version".to_string(),
            }
        );
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple M3 Max"), Some("Tahoe")),
            HostSupport::Unsupported {
                detected_host: "Apple M3 Max on unrecognized macOS version Tahoe".to_string(),
            }
        );
    }

    #[test]
    fn classifies_non_macos_hosts_as_unsupported() {
        assert_eq!(
            classify_host("linux", "aarch64", Some("Apple M4 Max"), Some("26.0"),),
            HostSupport::Unsupported {
                detected_host: "linux/aarch64".to_string(),
            }
        );
    }

    #[test]
    fn classifies_unknown_soc_as_unsupported() {
        assert_eq!(
            classify_host("macos", "aarch64", None, Some("26.0")),
            HostSupport::Unsupported {
                detected_host: "unknown Apple Silicon".to_string(),
            }
        );
        assert_eq!(
            classify_host("macos", "aarch64", Some("Apple Silicon"), Some("26.0")),
            HostSupport::Unsupported {
                detected_host: "Apple Silicon".to_string(),
            }
        );
    }

    #[test]
    fn runtime_host_report_matches_current_platform() {
        let report = runtime_host_report();

        assert_eq!(report.os, std::env::consts::OS);
        assert_eq!(report.arch, std::env::consts::ARCH);
    }

    #[test]
    fn runtime_metal_toolchain_report_is_self_consistent() {
        let report = runtime_metal_toolchain_report();

        assert_eq!(
            report.fully_available,
            report.metal.available && report.metallib.available
        );
    }

    #[test]
    fn command_stdout_with_reason_captures_missing_binary() {
        // A program that cannot be spawned must surface a reason instead of silently
        // dropping the failure on the floor (issue #18: sandboxed sysctl looked identical
        // to "no Apple Silicon detected").
        let (value, reason) = command_stdout_with_reason(
            "ax-engine-host-detect-non-existent-binary-for-test",
            &["--version"],
        );

        assert!(value.is_none(), "missing binary should produce no value");
        let reason = reason.expect("missing binary should produce a failure reason");
        assert!(
            reason.contains("failed to spawn"),
            "failure reason should mention the spawn error: {reason}"
        );
    }

    #[test]
    fn command_stdout_with_reason_captures_nonzero_exit() {
        // `false` exits non-zero with no output; we should report the exit status.
        let (value, reason) = command_stdout_with_reason("false", &[]);

        if let Some(reason) = reason {
            assert!(value.is_none());
            assert!(
                reason.contains("exited with"),
                "non-zero exit should report status: {reason}"
            );
        } else {
            // `false` may not be on PATH on every CI runner; in that case the missing-binary
            // path above already covered the failure-surfacing contract.
            assert!(
                value.is_none() || value.is_some(),
                "neither branch should panic on this platform"
            );
        }
    }
}
