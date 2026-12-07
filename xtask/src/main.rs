//! Repository maintenance. Run with `cargo xtask <command>`.

mod gdk_slots;
mod policy;
mod wide_stores;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check file formats and content markers in tracked and non-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
    /// List the title's 256-bit stores for `PALMERA_PATCH_WIDE` (macOS):
    /// `cargo xtask wide-stores <cached title image> > wide-sites.txt`.
    WideStores {
        /// The mapped title image in Palmera's cache (`images/palmera-image-<hash>.dll`).
        image: PathBuf,
    },
    /// Our D3D12.X method tables beside the console SDK's (local only):
    /// `cargo xtask gdk-slots <GDK>/xbox/include/gen9/d3d12_xs.h`.
    GdkSlots {
        /// The header from your own copy of the Microsoft GDK.
        header: PathBuf,
    },
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::WideStores { image } => wide_stores::run(&image),
        Cmd::GdkSlots { header } => gdk_slots::run(&root, &header),
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}
