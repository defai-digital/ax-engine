//! Test-only helpers shared by `#[cfg(test)]` modules in this crate.

#![allow(clippy::expect_used)]

/// Run `measure` in a fresh process so the process-global MLX peak counter
/// cannot see allocations from other test threads. The parent asserts that
/// the child actually executed this test.
pub(crate) fn with_isolated_peak_memory(measure: impl FnOnce()) {
    with_isolated_test("AX_MLX_PEAK_TEST_ISOLATED", |_| {}, measure);
}

/// MLX caches numerical settings on first use. Configure the child before
/// MLX initializes instead of mutating the running test process.
pub(crate) fn with_isolated_test(
    flag: &str,
    configure: impl FnOnce(&mut std::process::Command),
    measure: impl FnOnce(),
) {
    if std::env::var_os(flag).is_some() {
        measure();
        return;
    }
    let name = std::thread::current()
        .name()
        .expect("libtest names the test thread")
        .to_owned();
    let exe = std::env::current_exe().expect("test executable");
    let mut command = std::process::Command::new(exe);
    command
        .args(["--exact", &name, "--test-threads=1", "--nocapture"])
        .env(flag, "1");
    configure(&mut command);
    let output = command.output().expect("spawn isolated MLX test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "isolated test failed for {name}\n{stdout}\n{stderr}"
    );
    let combined = format!("{stdout}{stderr}");
    assert!(
        combined.contains("test result: ok. 1 passed;"),
        "isolated test did not run {name}\n{combined}"
    );
}
