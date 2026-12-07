//! `palmera`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod replay;
mod run;
mod shader;
#[cfg(windows)]
mod translate;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "gdk-run",
    version,
    about = "General-purpose Xbox Series X|S (GDK) compatibility runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find standalone DXBC/DXIL shader containers in files or directories
    /// and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every standalone DXBC/DXIL shader container found through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`PALMERA_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Translate for a host whose waves have at most 32 lanes (NVIDIA,
        /// Intel, Apple Silicon): wave64 compute programs in halves.
        /// With `--pipelines`, set by the GPU that makes them.
        #[arg(long, conflicts_with = "cache")]
        wave32: bool,
        /// Positive worker thread count (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// Only translate into the shader cache `run` reads (the warm-up):
        /// every container found, once, nothing else checked or listed.
        #[arg(long, conflicts_with_all = ["validate", "list"])]
        cache: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesS)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Run a captured frame's GPU work again without the title, with what
    /// it costs and experiments on it (docs/replay.md).
    Replay(Box<replay::Replay>),
    /// Show the resolved configuration and check it.
    Config,
    /// Check the host D3D12 device for mesh shaders and shader model 6.6.
    GpuCheck,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Diagnostics: the heap bytes Rust code holds, for the statistics.
#[cfg(all(windows, feature = "diagnostics"))]
#[global_allocator]
static ALLOC: gdk_gpu::CountingAlloc = gdk_gpu::CountingAlloc;

fn main() -> Result<()> {
    gdk_core::logging::init("info");
    // The audio recorder `run` starts for `PALMERA_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if gdk_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            jobs,
            cache: true,
            ..
        } => {
            #[cfg(windows)]
            {
                translate::warm(paths, jobs.map(NonZeroUsize::get))
            }
            #[cfg(not(windows))]
            {
                let _ = (paths, jobs);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            cache: false,
            wave32,
        } => {
            #[cfg(windows)]
            {
                translate::run(
                    paths,
                    validate,
                    pipelines,
                    list,
                    jobs.map(NonZeroUsize::get),
                    wave32,
                )
            }
            // Translation checks shaders with the Windows DXC host, which
            // other hosts do not have yet.
            #[cfg(not(windows))]
            {
                let _ = (paths, validate, pipelines, list, jobs, wave32);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => {
            let code = run::run(&exe, unimplemented, strict, execute, console)?;
            if code != 0 {
                // Preserve all 32 bits of the Windows process status.
                std::process::exit(code as i32);
            }
            Ok(())
        }
        Command::Replay(options) => replay::run(*options),
        Command::Config => show_config(),
        Command::GpuCheck => gpu_check(),
    }
}

#[cfg(windows)]
fn gpu_check() -> Result<()> {
    let support = gdk_gpu::host_mesh_support()
        .ok_or_else(|| anyhow::anyhow!("could not initialise Palmera's D3D12 host"))?;
    let status = |feature| match feature {
        Some(true) => "supported",
        Some(false) => "unsupported",
        None => "query failed",
    };
    println!("Mesh shaders: {}", status(support.mesh_shaders));
    println!("Shader model 6.6: {}", status(support.shader_model_6_6));
    anyhow::ensure!(
        support.supported(),
        "could not confirm both mesh pipeline requirements"
    );
    Ok(())
}

#[cfg(not(windows))]
fn gpu_check() -> Result<()> {
    anyhow::bail!(
        "gpu-check requires the Windows build of Palmera. On macOS run tools/macos/run.sh gpu-check"
    )
}

fn show_config() -> Result<()> {
    let cfg = gdk_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    println!("fidelityfx  : {}", status(&cfg.fidelityfx_dir));
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    check_policy(&cfg)
}

/// Reports each configured path the asset policy refuses, and fails if
/// there is one, so that `palmera config` exits nonzero.
fn check_policy(cfg: &gdk_core::Config) -> Result<()> {
    let mut violations = 0;
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = gdk_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
            violations += 1;
        }
    }
    anyhow::ensure!(
        violations == 0,
        "{violations} configured path(s) violate the asset policy"
    );
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = gdk_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see palmera.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::check_policy;

    #[test]
    fn run_defaults_to_series_s_and_accepts_series_x() {
        use clap::Parser;
        use super::{Cli, Command, Console};

        let default = Cli::try_parse_from(["gdk-run", "run", "probe.exe"]).unwrap();
        assert!(matches!(default.command, Command::Run { console: Console::SeriesS, .. }));
        let explicit = Cli::try_parse_from(["gdk-run", "run", "probe.exe", "--console", "series-x"]).unwrap();
        assert!(matches!(explicit.command, Command::Run { console: Console::SeriesX, .. }));
    }

    fn outside() -> PathBuf {
        std::env::temp_dir().join("palmera-config-test")
    }

    #[test]
    fn config_check_passes_paths_outside_the_repository() {
        let cfg = gdk_core::Config {
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        assert!(check_policy(&cfg).is_ok());
    }

    #[test]
    fn config_check_fails_a_path_inside_the_repository() {
        let cfg = gdk_core::Config {
            game_dir: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("game")),
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        let err = check_policy(&cfg).unwrap_err();
        assert!(err.to_string().contains("1 configured path"), "{err}");
    }
}
