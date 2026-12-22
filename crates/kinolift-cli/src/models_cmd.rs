//! `kinolift models`: the upscaling models Kinolift can find.

use crate::exit;
use crate::fmt;
use crate::output;
use crate::term::outln;
use crate::ui::Ui;
use kinolift_fast::catalog::{CatalogProblem, ShadowedModel};
use kinolift_fast::{ALIASES, Alias, Catalog, DEFAULT_ALIAS, ModelInfo, Speed};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// A model family as the listing shows it (and the MCP server's
/// `list_models`).
#[derive(Serialize)]
pub struct Family<'a> {
    /// The name `--model` takes.
    name: &'a str,
    /// `kinolift run` uses it when no model is named.
    default: bool,
    /// Its models, smallest scale first.
    models: &'a [&'a str],
    /// Those of them that are installed.
    installed: Vec<&'a str>,
    /// How fast its models run.
    speed: Speed,
    /// What it is for.
    use_for: &'a str,
    /// The licences of its installed models.
    licenses: Vec<&'a str>,
    /// It takes a denoise strength (`--denoise`).
    denoise: bool,
}

impl<'a> Family<'a> {
    fn of(alias: &'a Alias, models: &'a [ModelInfo]) -> Self {
        let found: Vec<&ModelInfo> = alias
            .models
            .iter()
            .filter_map(|name| models.iter().find(|m| m.name == *name))
            .collect();
        let mut licenses: Vec<&str> = found.iter().filter_map(|m| m.license.as_deref()).collect();
        licenses.dedup();
        Self {
            name: alias.name,
            default: alias.name == DEFAULT_ALIAS,
            models: alias.models,
            installed: found.iter().map(|m| m.name.as_str()).collect(),
            speed: alias.speed,
            use_for: alias.use_for,
            licenses,
            denoise: found.iter().any(|m| m.denoise),
        }
    }
}

/// Every model family, with what of it is among the installed `models`.
pub fn families(models: &[ModelInfo]) -> Vec<Family<'_>> {
    ALIASES.iter().map(|a| Family::of(a, models)).collect()
}

/// The listing, as `--json` prints it.
#[derive(Serialize)]
struct Listing<'a> {
    /// The folders searched, in order.
    dirs: &'a [PathBuf],
    /// The model families `--model` takes by name.
    aliases: &'a [Family<'a>],
    models: &'a [ModelInfo],
    problems: &'a [CatalogProblem],
    /// Valid models not used because one of the same name comes first.
    shadowed: &'a [ShadowedModel],
}

/// List the models, for people or as JSON; returns the exit code.
pub fn run(catalog: &Catalog, json: bool) -> u8 {
    let report = catalog.report();
    let (models, problems, shadowed) = (&report.models, &report.problems, &report.shadowed);
    let families = families(models);
    if json {
        return output::json(&Listing {
            dirs: catalog.dirs(),
            aliases: &families,
            models,
            problems,
            shadowed,
        });
    }
    let ui = Ui::stdout();
    for line in family_lines(&ui, &families) {
        outln!("{line}");
    }
    outln!();
    if models.is_empty() {
        outln!("{}", ui.warn("No models found."));
    }
    let width = models.iter().map(|m| m.name.len()).max().unwrap_or(0);
    for m in models {
        let denoise = if m.denoise { ", denoise" } else { "" };
        outln!(
            "{}  ×{}  {}",
            ui.bold(&format!("{:<width$}", m.name)),
            m.scale,
            ui.dim(&format!(
                "{:>8}  {:<5}  {}{denoise}",
                fmt::size(m.weight_bytes),
                m.speed.label(),
                m.license.as_deref().unwrap_or("licence not recorded")
            ))
        );
    }
    for p in problems {
        outln!(
            "{} {} cannot be used: {}",
            ui.warn("  !"),
            p.sidecar.display(),
            p.reason
        );
    }
    for s in shadowed {
        outln!(
            "{} {}",
            ui.dim("  ·"),
            shadowed_text(s, &|p: &Path| p.display().to_string())
        );
    }
    outln!();
    outln!("{}", ui.dim("Searched, in order:"));
    for dir in catalog.dirs() {
        let mark = if dir.is_dir() {
            ui.good("✓")
        } else {
            ui.dim("·")
        };
        outln!("  {mark} {}", ui.dim(&dir.display().to_string()));
    }
    exit::OK
}

/// The families, for people: name, models, speed, use and whether they are
/// installed.
fn family_lines(ui: &Ui, families: &[Family]) -> Vec<String> {
    let mut lines = vec![ui.dim("Families (--model NAME; the variant follows the size):")];
    let names: Vec<String> = families
        .iter()
        .map(|f| {
            if f.default {
                format!("{} (default)", f.name)
            } else {
                f.name.to_string()
            }
        })
        .collect();
    let width = names.iter().map(|n| n.chars().count()).max().unwrap_or(0);
    for (family, name) in families.iter().zip(&names) {
        let state = if family.installed.len() == family.models.len() {
            ui.good("✓")
        } else if family.installed.is_empty() {
            ui.warn("not installed")
        } else {
            ui.warn(&format!("only {}", family.installed.join(", ")))
        };
        let licence = if family.licenses.is_empty() {
            String::new()
        } else {
            format!(", {}", family.licenses.join(", "))
        };
        lines.push(format!(
            "  {}  {}  {} {}",
            ui.bold(&format!("{name:<width$}")),
            family.models.join(", "),
            ui.dim(&format!(
                "({}, {}{licence})",
                family.speed.label(),
                family.use_for
            )),
            state
        ));
    }
    lines
}

/// A model that is not used because one of the same name comes first, for
/// people: an override, intended or not, and never a model that "cannot be
/// used".
pub(crate) fn shadowed_text(s: &ShadowedModel, path: &dyn Fn(&Path) -> String) -> String {
    format!(
        "{} not used: {} comes first",
        path(&s.sidecar),
        path(&s.used)
    )
}
