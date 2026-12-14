use std::process::ExitCode;

use geoai_mcp::{ServerConfig, serve_stdio};

fn main() -> ExitCode {
    if let Err(err) = serve_stdio("auto", ServerConfig::default()) {
        eprintln!("geoai-mcp error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
