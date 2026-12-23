use baryte::{VERSION, kern};
use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

fn write_line(s: &str) -> ExitCode {
    let mut out = io::stdout().lock();
    match writeln!(out, "{s}") {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "baryte: write failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let arg = env::args_os().nth(1);
    match arg.as_deref().and_then(|s| s.to_str()) {
        None | Some("-h" | "--help") => write_line(&format!(
            "baryte {VERSION}\n\nUsage: baryte [-h|--help] [-V|--version]"
        )),
        Some("-V" | "--version") => write_line(&format!(
            "baryte {VERSION} (isa={})",
            kern::detect_tier().as_str()
        )),
        _ => {
            let _ = writeln!(
                io::stderr().lock(),
                "baryte: unimplemented: {}",
                arg.unwrap_or_default().to_string_lossy()
            );
            ExitCode::from(2)
        }
    }
}
