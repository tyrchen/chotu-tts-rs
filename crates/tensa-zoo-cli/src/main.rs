//! Binary entry point for `tz` — the unified pure-Rust `tensa-zoo` edge AI CLI.
#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let stdout = io::stdout();
    let mut stdout_lock = stdout.lock();
    let stderr = io::stderr();
    let mut stderr_lock = stderr.lock();

    match tensa_zoo_cli::run(
        std::env::args().skip(1),
        &mut stdin_lock,
        &mut stdout_lock,
        &mut stderr_lock,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let _ = writeln!(stderr_lock, "error: {err}");
            ExitCode::FAILURE
        }
    }
}
