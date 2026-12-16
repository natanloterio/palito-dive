use clap::Parser;
use palito::manager::{HardwareProbe, Manifest, ModelManager};
use palito_dive::agent::{DiveSession, DiveSessionConfig, UnifiedSingleModelAgent};
use palito_dive::os::wayland::{WaylandAdapter, WaylandSessionConfig};
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

#[derive(Debug, Parser)]
#[command(
    name = "palito-dive",
    version,
    about = "Local text-driven desktop automation agent powered by Palito"
)]
struct Cli {
    /// Path to a palito.toml model manifest (uses embedded default if omitted).
    #[arg(long, value_name = "PATH")]
    manifest: Option<PathBuf>,

    /// Explicit hardware profile name to resolve from the manifest.
    #[arg(long, value_name = "NAME")]
    profile: Option<String>,

    /// Opt-in directory for local JSONL trajectory recording (writes trajectory.jsonl).
    #[arg(long, value_name = "DIR")]
    record: Option<PathBuf>,

    /// Natural-language desktop instruction to execute.
    #[arg(long, value_name = "TEXT")]
    instruction: Option<String>,

    /// Maximum Planner + Grounder iterations before stopping.
    #[arg(long, default_value_t = 32)]
    max_steps: usize,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("palito-dive error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let instruction = match cli.instruction {
        Some(text) if !text.trim().is_empty() => text,
        _ => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            let trimmed = buf.trim().to_string();
            if trimmed.is_empty() {
                return Err("no instruction provided (pass --instruction <text> or pipe via stdin)".into());
            }
            trimmed
        }
    };

    let manifest = match &cli.manifest {
        Some(path) => {
            let content = fs::read_to_string(path)?;
            Manifest::from_toml_str(&content)?
        }
        None => Manifest::embedded_default(),
    };

    let device = manifest.runtime.device.unwrap_or(0);
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
    let resolved = manifest.resolve_profile(&hw, cli.profile.as_deref())?;
    let manager = ModelManager::from_manifest(resolved)?;

    let agent = Arc::new(UnifiedSingleModelAgent::new(manager));

    let os = connect_wayland_adapter(WaylandSessionConfig::default())?;
    let session = DiveSession::new(
        os,
        agent.clone(),
        agent,
        DiveSessionConfig {
            max_steps: cli.max_steps,
            record_dir: cli.record,
        },
    );

    let report = session.run_instruction(&instruction)?;
    println!(
        "palito-dive finished: {:?} ({} steps executed)",
        report.stop_reason, report.steps_executed
    );
    if let Some(path) = report.trajectory_path {
        println!("trajectory written to: {}", path.display());
    }
    Ok(())
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<Arc<dyn palito_dive::os::OsAdapter>, Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let adapter = rt.block_on(WaylandAdapter::connect(config))?;
    Ok(Arc::new(adapter))
}

#[cfg(not(all(feature = "wayland", target_os = "linux")))]
fn connect_wayland_adapter(
    config: WaylandSessionConfig,
) -> Result<Arc<dyn palito_dive::os::OsAdapter>, Box<dyn std::error::Error>> {
    let adapter = WaylandAdapter::connect(config)?;
    Ok(Arc::new(adapter))
}
