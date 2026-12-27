use clap::{Parser, Subcommand};
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use vision_autoaim::config::AutoAimConfig;
use vision_core::time::Nanos;
use vision_runtime::{run_named, EngineOutput, Simulation, SCENARIOS};

#[derive(Parser)]
#[command(
    name = "vision-cli",
    version,
    about = "Deterministic Rust auto-aim core replay; no camera or network access"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}
#[derive(Subcommand)]
enum Commands {
    /// Run synthetic closed-loop scenarios and emit one JSON object per control tick.
    Simulate {
        #[arg(long, default_value = "all")]
        scenario: String,
        #[arg(long, default_value = "configs/simulation.yaml")]
        config: PathBuf,
        /// Also write JSONL here; stdout remains a human-readable summary.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Suppress per-step JSONL on stdout when --out is not used.
        #[arg(long)]
        quiet: bool,
    },
}
#[derive(serde::Serialize)]
struct JsonStep<'a> {
    scenario: &'a str,
    index: usize,
    now: Nanos,
    output: &'a EngineOutput,
}

fn main() -> ExitCode {
    let args = Cli::parse();
    match args.command {
        Commands::Simulate {
            scenario,
            config,
            out,
            quiet,
        } => run_simulate(&scenario, &config, out, quiet),
    }
}
fn run_simulate(selection: &str, config: &PathBuf, out: Option<PathBuf>, quiet: bool) -> ExitCode {
    let names: Vec<&str> = if selection == "all" {
        SCENARIOS.to_vec()
    } else if SCENARIOS.contains(&selection) {
        vec![selection]
    } else {
        eprintln!("scenario error: unknown scenario {selection}");
        return ExitCode::from(2);
    };
    // Validate an in-place output request before even reading, let alone replacing, the input.
    if let Some(out_path) = out.as_ref() {
        if let (Ok(config_path), Ok(out_path)) = (config.canonicalize(), out_path.canonicalize()) {
            if config_path == out_path {
                eprintln!("output path must not be the input configuration");
                return ExitCode::from(2);
            }
        }
    }
    let cfg = match AutoAimConfig::from_path(config) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("configuration error: {e}");
            return ExitCode::from(2);
        }
    };
    // Finish every named simulation before touching the destination. Unknown/invalid work
    // can never truncate an existing report, and no partial report replaces it.
    let mut simulations: Vec<(String, Simulation)> = Vec::new();
    for name in names {
        match run_named(name, cfg.clone()) {
            Ok(sim) => simulations.push((name.to_string(), sim)),
            Err(e) => {
                eprintln!("scenario error: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let mut failed = false;
    for (name, sim) in &simulations {
        if out.is_none() && !quiet {
            for step in &sim.steps {
                let line = JsonStep {
                    scenario: name.as_str(),
                    index: step.index,
                    now: step.now,
                    output: &step.output,
                };
                println!(
                    "{}",
                    serde_json::to_string(&line).expect("serializable finite output")
                );
            }
        }
        print_summary(sim, out.is_some() || quiet);
        if !sim.passed() {
            failed = true;
        }
    }
    if let Some(out_path) = out {
        if let Err(e) = write_report(&out_path, &simulations) {
            eprintln!("cannot write JSONL report: {e}");
            return ExitCode::from(2);
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
/// Write a sibling temporary file completely before replacing the destination. Existing
/// reports survive serialization, flush, or temporary-file errors.
fn write_report(
    out_path: &std::path::Path,
    simulations: &[(String, Simulation)],
) -> std::io::Result<()> {
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let tmp = parent.join(format!(".vision-cli-{}.tmp", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let file = File::create(&tmp)?;
        let mut w = BufWriter::new(file);
        for (scenario, sim) in simulations {
            for step in &sim.steps {
                let line = JsonStep {
                    scenario,
                    index: step.index,
                    now: step.now,
                    output: &step.output,
                };
                serde_json::to_writer(&mut w, &line).map_err(std::io::Error::other)?;
                w.write_all(b"\n")?;
            }
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        drop(w);
        if out_path.exists() {
            std::fs::remove_file(out_path)?;
        }
        std::fs::rename(&tmp, out_path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}
fn print_summary(sim: &Simulation, to_stdout: bool) {
    let mut control = 0usize;
    let mut tracking = 0usize;
    let mut hold = 0usize;
    let mut search = 0usize;
    for s in &sim.steps {
        if s.output.plan.control {
            control += 1;
        }
        match s.output.reason {
            vision_runtime::OutputReason::Tracking
            | vision_runtime::OutputReason::FireRequested => tracking += 1,
            vision_runtime::OutputReason::HoldAfterLoss => hold += 1,
            vision_runtime::OutputReason::Searching => search += 1,
            _ => {}
        }
    }
    let summary = json!({"scenario":sim.name,"passed":sim.passed(),"steps":sim.steps.len(),"control_steps":control,"tracking_steps":tracking,"hold_steps":hold,"search_steps":search,"fire_requests":sim.fire_requests,"failures":sim.failures});
    if to_stdout {
        println!("{summary}");
    } else {
        eprintln!("{summary}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn temporary(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vision-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
    #[test]
    fn invalid_selection_and_in_place_output_preserve_existing_files() {
        let dir = temporary("negative");
        let cfg = dir.join("cfg.yaml");
        std::fs::write(&cfg, include_str!("../../../configs/simulation.yaml")).unwrap();
        let out = dir.join("report.jsonl");
        std::fs::write(&out, "SENTINEL\n").unwrap();
        assert_eq!(
            run_simulate("statci", &cfg, Some(out.clone()), true),
            ExitCode::from(2)
        );
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "SENTINEL\n");
        let fresh = dir.join("fresh.jsonl");
        assert_eq!(
            run_simulate("unknown", &cfg, Some(fresh.clone()), true),
            ExitCode::from(2)
        );
        assert!(!fresh.exists());
        let before = std::fs::read(&cfg).unwrap();
        assert_eq!(
            run_simulate("static", &cfg, Some(cfg.clone()), true),
            ExitCode::from(2)
        );
        assert_eq!(std::fs::read(&cfg).unwrap(), before);
        let cfg2 = dir.join("not-a-config.yaml");
        std::fs::write(&cfg2, "not: [valid").unwrap();
        assert_eq!(
            run_simulate("static", &cfg2, Some(out.clone()), true),
            ExitCode::from(2)
        );
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "SENTINEL\n");
        let _ = std::fs::remove_dir_all(dir);
    }
    #[test]
    fn successful_report_replaces_destination_and_leaves_no_temporary_file() {
        let dir = temporary("positive");
        let cfg = dir.join("cfg.yaml");
        std::fs::write(&cfg, include_str!("../../../configs/simulation.yaml")).unwrap();
        let out = dir.join("report.jsonl");
        std::fs::write(&out, "old report").unwrap();
        assert_eq!(
            run_simulate("static", &cfg, Some(out.clone()), true),
            ExitCode::SUCCESS
        );
        let report = std::fs::read_to_string(&out).unwrap();
        let rows: Vec<serde_json::Value> = report
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 220);
        assert_eq!(rows[0]["scenario"], "static");
        assert_eq!(rows[0]["output"]["reason"], "tracking_confirming");
        assert_eq!(rows[0]["output"]["plan"]["control"], false);
        assert!(!dir
            .join(format!(".vision-cli-{}.tmp", std::process::id()))
            .exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
