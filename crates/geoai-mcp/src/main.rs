use std::path::PathBuf;
use std::process::ExitCode;

use geoai_mcp::{ServerConfig, serve_stdio};

fn main() -> ExitCode {
    let mut device = String::from("auto");
    let mut config = ServerConfig::default();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                let Some(val) = args.next() else {
                    eprintln!("geoai-mcp error: --device requires a value");
                    return ExitCode::FAILURE;
                };
                device = val;
            }
            "--cache-size" => {
                let Some(val) = args.next() else {
                    eprintln!("geoai-mcp error: --cache-size requires a value");
                    return ExitCode::FAILURE;
                };
                match val.parse::<usize>() {
                    Ok(n) => config.tile_cache_capacity = n,
                    Err(e) => {
                        eprintln!("geoai-mcp error: invalid --cache-size `{val}`: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--output-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("geoai-mcp error: --output-dir requires a value");
                    return ExitCode::FAILURE;
                };
                config.output_dir = Some(PathBuf::from(val));
            }
            "--input-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("geoai-mcp error: --input-dir requires a value");
                    return ExitCode::FAILURE;
                };
                config.input_dirs.push(PathBuf::from(val));
            }
            "--no-remote" => {
                config.allow_remote = false;
            }
            "--offline" => {
                config.offline = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: geoai-mcp [--device auto|cpu|cuda|metal] [--cache-size N] [--output-dir DIR] [--input-dir DIR]... [--no-remote] [--offline]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("geoai-mcp error: unknown argument `{other}`");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Err(err) = device.parse::<geoai::candle::DevicePreference>() {
        eprintln!("geoai-mcp error: {err}");
        return ExitCode::FAILURE;
    }

    if let Err(err) = serve_stdio(&device, config) {
        eprintln!("geoai-mcp error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
