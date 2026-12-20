//! Where the fast tier finds its models and its Vulkan driver.
//!
//! # The executable's directories
//!
//! Both searches start from the executable: first the directory it really is
//! in (symbolic links resolved, as for a Homebrew or `WinGet` link), then the
//! directory it was started from, if that differs. A directory beside the
//! executable's own belongs to the install only in a layout that says so:
//!
//! - `<prefix>/bin/kinolift`, a Unix or Homebrew prefix: `<prefix>/lib/` and
//!   `<prefix>/share/`;
//! - `<name>.app/Contents/MacOS/kinolift`, a macOS app bundle:
//!   `Contents/Frameworks/` and `Contents/Resources/`.
//!
//! Anywhere else, such as an unpacked release archive, only the executable's
//! own directory is part of the install: a `lib/` folder that merely sits
//! next to it (in `~/Downloads`, say) is never searched.
//!
//! # Models
//!
//! Models are ncnn `.param`/`.bin` pairs described by a JSON sidecar
//! ([`kinolift_ncnn::ModelSpec`]). They are looked for, in order:
//!
//! 1. directories the caller names (`--models-dir`);
//! 2. `KINOLIFT_MODELS`, a list of directories like `PATH`;
//! 3. for each of the executable's directories: `models/` in it, then
//!    `<prefix>/share/kinolift/models/` or `Contents/Resources/models/`;
//! 4. debug builds only: the source tree's `third_party/models/`. Release
//!    builds contain no path from the machine that built them.
//!
//! A directory may hold sidecars itself or in subdirectories one level down
//! (one per model pack). Hidden files and directories are skipped, and so
//! are the directories the fetch scripts install through or keep as backups
//! (`<pack>.previous`, `<pack>.previous.<time>`, `<pack>.partial.<id>`,
//! `<pack>.stage.<id>`, `<pack>.staging`). Sidecars that cannot be used are
//! reported as [`CatalogProblem`]s. The first model with a given name wins;
//! [`Catalog::report`] also lists the later ones it hides.
//!
//! # Model families
//!
//! A few short names stand for families of models ([`ALIASES`]): `general`
//! (the default), `anime`, `general-hq` and `anime-hq`. A family may hold
//! models of several scales (`anime` has ×2, ×3 and ×4); for an output size
//! [`Catalog::choose`] runs the installed one with the smallest scale that
//! reaches it, else the largest. These names always mean the families, even
//! if a model of the same name is installed.
//!
//! # Vulkan driver
//!
//! ncnn loads the Vulkan driver itself. Unpatched, given no driver or one that
//! fails to load, it falls back to bare library names (`libvulkan.dylib`,
//! `libMoltenVK.dylib`, `vulkan-1.dll`, ...), and macOS and Windows look for a
//! bare name in the current directory, so the fallback would run a library
//! planted next to the video being processed. Kinolift's patch 0003
//! (`tools/ncnn/patches`) ends ncnn's search at a driver the caller names and
//! keeps it to absolute paths on macOS, but on Windows ncnn's own search still
//! opens `vulkan-1.dll` and `momoten.dll` by name, and on macOS it does not
//! find the `MoltenVK` Kinolift ships. On these systems
//! [`locate_vulkan_driver`] therefore only considers absolute paths, checks
//! that the chosen file loads and is a Vulkan driver before ncnn sees it, and
//! reports an error instead of leaving the choice to ncnn.
//!
//! `KINOLIFT_VULKAN_DRIVER`, if set, names the only driver considered, on
//! every system, and must be an absolute path: a relative one would be
//! looked up in the current directory. Otherwise, on macOS, the search is:
//!
//! 1. for each of the executable's directories: `libMoltenVK.dylib` in it,
//!    then in `<prefix>/lib/` or `Contents/Frameworks/`;
//! 2. debug builds only: the newest `third_party/moltenvk/<version>/` that
//!    `tools/moltenvk/fetch.sh` installs in the source tree;
//! 3. `libMoltenVK.dylib`, then the Vulkan loader `libvulkan.1.dylib`, in the
//!    `LunarG` SDK (`$VULKAN_SDK/lib`) and Homebrew's `lib/` directories.
//!
//! A file found this way is not loaded if it, or a directory above it, lies
//! in a directory every user can write to (`/tmp`, `/Users/Shared`) and
//! belongs to someone other than root, the current user or the owner of the
//! executable: another user could have planted it there.
//!
//! On Windows: `vulkan-1.dll` next to the executable, then in the system
//! directory, where graphics drivers install it. Linux and the other Unix
//! systems use [`VulkanDriver::Auto`], the system's Vulkan loader: their
//! dynamic loader never looks for a bare name in the current directory.

use kinolift_ncnn::{DRIVER_ENV, ModelSpec, VulkanDriver};
use serde::{Deserialize, Serialize};
use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};

/// Environment variable listing extra model directories.
pub const MODELS_ENV: &str = "KINOLIFT_MODELS";

/// `MoltenVK`, the Vulkan driver for macOS that Kinolift ships.
const MOLTENVK: &str = "libMoltenVK.dylib";
/// The Vulkan loader on macOS (`LunarG` SDK, Homebrew `vulkan-loader`).
const MACOS_LOADER: &str = "libvulkan.1.dylib";
/// The Vulkan loader on Windows.
const WINDOWS_LOADER: &str = "vulkan-1.dll";
/// The Vulkan loader-driver interface version ncnn's `simplevk.cpp` offers.
#[cfg(any(target_os = "macos", windows))]
const LOADER_INTERFACE_VERSION: u32 = 5;

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

/// A model the catalog found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Name, as given to `--model`.
    pub name: String,
    /// Upscale factor.
    pub scale: u32,
    /// The sidecar's path.
    pub sidecar: PathBuf,
    /// SPDX licence of the weights, if recorded.
    pub license: Option<String>,
    /// Size of the weights in bytes: a rough measure of speed.
    pub weight_bytes: u64,
    /// How fast the model runs, from what its network computes per output
    /// pixel.
    #[serde(default)]
    pub speed: Speed,
    /// The model has a weak-denoise twin installed (its sidecar's `denoise`
    /// field), so it takes a denoise strength.
    #[serde(default)]
    pub denoise: bool,
}

/// How fast a model runs, from the multiply-accumulates its network spends
/// per output pixel: the compact video models are fast, the RRDB still-image
/// models several times slower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speed {
    /// Made for video: frames at video sizes in a fraction of a second on a
    /// GPU.
    Fast,
    /// Made for stills: several times slower per frame.
    Slow,
    /// The network could not be measured.
    #[default]
    Unknown,
}

impl Speed {
    /// The speed of a network described by `param` (ncnn's `.param` text)
    /// that upscales `scale` times.
    pub(crate) fn of(param: &str, scale: u32) -> Self {
        let scale = f64::from(scale.max(1));
        match crate::cost::per_input_pixel(param) {
            Some(cost) if cost.macs / (scale * scale) > crate::cost::HEAVY_MACS => Speed::Slow,
            Some(_) => Speed::Fast,
            None => Speed::Unknown,
        }
    }

    /// The speed for people.
    pub fn label(self) -> &'static str {
        match self {
            Speed::Fast => "fast",
            Speed::Slow => "slow",
            Speed::Unknown => "speed unknown",
        }
    }
}

/// A short name for a family of models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Alias {
    /// The name `--model` takes.
    pub name: &'static str,
    /// The models in the family, smallest scale first.
    pub models: &'static [&'static str],
    /// What the family is for, for people.
    pub use_for: &'static str,
    /// How fast the family's models run.
    pub speed: Speed,
    /// What installs the family's models, from a source checkout.
    pub fetch: &'static str,
}

/// The family `kinolift run` uses when no model is named.
pub const DEFAULT_ALIAS: &str = "general";

/// The model families, the default first.
pub const ALIASES: &[Alias] = &[
    Alias {
        name: "general",
        models: &["realesr-general-x4v3"],
        use_for: "real footage: film, video, camera recordings",
        speed: Speed::Fast,
        fetch: "tools/models/fetch-general.sh",
    },
    Alias {
        name: "anime",
        models: &[
            "realesr-animevideov3-x2",
            "realesr-animevideov3-x3",
            "realesr-animevideov3-x4",
        ],
        use_for: "animation and drawn content",
        speed: Speed::Fast,
        fetch: "tools/models/fetch-dev-ncnn.sh",
    },
    Alias {
        name: "general-hq",
        models: &["realesrgan-x4plus"],
        use_for: "photos and stills",
        speed: Speed::Slow,
        fetch: "tools/models/fetch-dev-ncnn.sh",
    },
    Alias {
        name: "anime-hq",
        models: &["realesrgan-x4plus-anime"],
        use_for: "anime and drawn stills",
        speed: Speed::Slow,
        fetch: "tools/models/fetch-dev-ncnn.sh",
    },
];

/// The family named `name`, if it is one.
pub fn alias(name: &str) -> Option<&'static Alias> {
    ALIASES.iter().find(|a| a.name == name)
}

/// The model [`Catalog::choose`] picked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// The model's sidecar.
    pub sidecar: PathBuf,
    /// The family it was chosen from, when it was asked for by a family name.
    pub alias: Option<&'static str>,
    /// The model's own scale, when its sidecar can be read (a model given
    /// by a path that cannot be is reported when it loads).
    pub scale: Option<u32>,
}

/// A sidecar the catalog cannot use; reported rather than hidden.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogProblem {
    /// The sidecar.
    pub sidecar: PathBuf,
    /// Why it cannot be used.
    pub reason: String,
}

/// A valid sidecar that is not used because a model of the same name comes
/// earlier in the search order: an override, intended or not.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowedModel {
    /// The model name both sidecars give.
    pub name: String,
    /// The sidecar that is not used.
    pub sidecar: PathBuf,
    /// The sidecar used instead.
    pub used: PathBuf,
}

/// Everything a scan of the catalog finds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CatalogReport {
    /// Every model found, sorted by name.
    pub models: Vec<ModelInfo>,
    /// Sidecars that cannot be used.
    pub problems: Vec<CatalogProblem>,
    /// Valid sidecars hidden by a model of the same name found earlier, in
    /// search order.
    pub shadowed: Vec<ShadowedModel>,
}

/// Why a model could not be found.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogError {
    /// No model by that name in any catalog directory.
    #[error(
        "no model named {name:?}{}{}{}",
        known(.available),
        searched_in(.searched),
        unusable(.problems)
    )]
    NotFound {
        /// What was asked for.
        name: String,
        /// Names that do exist.
        available: Vec<String>,
        /// The directories searched, in order.
        searched: Vec<PathBuf>,
        /// Sidecars named after the model (`<name>.json`) that cannot be
        /// read: often the reason the model is missing.
        problems: Vec<CatalogProblem>,
    },
    /// None of a family's models is installed, or none can be used.
    #[error(
        "the {alias} models {} ({}){}{}",
        if .problems.is_empty() { "are not installed" } else { "cannot be used" },
        .models.join(", "),
        unusable(.problems),
        searched_in(.searched)
    )]
    NotInstalled {
        /// The family asked for.
        alias: String,
        /// Its models.
        models: Vec<String>,
        /// The directories searched, in order.
        searched: Vec<PathBuf>,
        /// What installs them, from a source checkout.
        fetch: String,
        /// The family's sidecars that were found but cannot be used (a
        /// damaged or partial install): the reason the family is missing.
        problems: Vec<CatalogProblem>,
    },
    /// The model was given as a file path, and there is no such file.
    #[error("model file {} does not exist or is not a file", .path.display())]
    NoSuchFile {
        /// The path as given.
        path: PathBuf,
    },
    /// A `.param` or `.bin` file was given, but the JSON sidecar describing
    /// the model is missing.
    #[error("{} has no JSON sidecar describing the model (expected {})", .file.display(), .sidecar.display())]
    NoSidecar {
        /// The file as given.
        file: PathBuf,
        /// Where the sidecar should be.
        sidecar: PathBuf,
    },
}

impl CatalogError {
    /// The stable error code: `model_not_found` for every variant.
    pub fn code(&self) -> &'static str {
        "model_not_found"
    }

    /// What to do about this very error, when there is more to say than the
    /// advice every `model_not_found` gets.
    pub fn hint(&self) -> Option<String> {
        match self {
            CatalogError::NotInstalled { fetch, .. } => Some(format!(
                "Kinolift's release archives include these models: reinstall Kinolift, or in a \
                 source checkout run {fetch}. `kinolift models` lists what is installed."
            )),
            _ => None,
        }
    }
}

fn known(available: &[String]) -> String {
    if available.is_empty() {
        "; no models are installed".to_string()
    } else {
        format!("; available: {}", available.join(", "))
    }
}

fn searched_in(dirs: &[PathBuf]) -> String {
    if dirs.is_empty() {
        String::new()
    } else {
        let dirs: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        format!("; searched {}", dirs.join(", "))
    }
}

fn unusable(problems: &[CatalogProblem]) -> String {
    let mut text = String::new();
    for p in problems {
        let _ = write!(
            text,
            "; {} cannot be used: {}",
            p.sidecar.display(),
            p.reason
        );
    }
    text
}

/// The model directories, searched in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    dirs: Vec<PathBuf>,
}

impl Catalog {
    /// The standard search order (see the module docs), starting with
    /// `extra`.
    pub fn standard(extra: &[PathBuf]) -> Self {
        Self::with(
            extra,
            std::env::var_os(MODELS_ENV),
            &exe_dirs(),
            source_tree().as_deref(),
        )
    }

    /// The search order for an explicit environment (for tests).
    pub(crate) fn with(
        extra: &[PathBuf],
        env: Option<OsString>,
        exe_dirs: &[PathBuf],
        source_tree: Option<&Path>,
    ) -> Self {
        let mut dirs: Vec<PathBuf> = extra.to_vec();
        if let Some(list) = env {
            dirs.extend(std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()));
        }
        for exe in exe_dirs {
            dirs.push(exe.join("models"));
            if let Some(up) = exe.parent() {
                match Layout::of(exe) {
                    Layout::Prefix => dirs.push(up.join("share").join("kinolift").join("models")),
                    Layout::AppBundle => dirs.push(up.join("Resources").join("models")),
                    Layout::Folder => {}
                }
            }
        }
        if let Some(root) = source_tree {
            dirs.push(root.join("third_party").join("models"));
        }
        let mut unique = Vec::new();
        for dir in dirs {
            let dir = dir.canonicalize().map_or(dir, |real| plain_path(&real));
            if !unique.contains(&dir) {
                unique.push(dir);
            }
        }
        Self { dirs: unique }
    }

    /// The directories, in search order (existing or not).
    pub fn dirs(&self) -> &[PathBuf] {
        &self.dirs
    }

    /// Every model found, sorted by name, and the sidecars that cannot be
    /// used. [`Catalog::report`] also lists the models hidden by others of
    /// the same name.
    pub fn scan(&self) -> (Vec<ModelInfo>, Vec<CatalogProblem>) {
        let report = self.report();
        (report.models, report.problems)
    }

    /// Everything a scan finds: the models, the sidecars that cannot be
    /// used, and the valid sidecars a model of the same name found earlier
    /// hides (a user's copy that overrides a bundled model, say).
    pub fn report(&self) -> CatalogReport {
        let mut report = CatalogReport::default();
        for dir in &self.dirs {
            for sidecar in sidecars(dir) {
                match ModelSpec::load(&sidecar) {
                    Ok(files) => {
                        let first = report.models.iter().find(|m| m.name == files.spec.name);
                        if let Some(first) = first {
                            // The same file reached twice (a pack directory that is also
                            // named on its own) hides nothing.
                            if !same_file(&first.sidecar, &sidecar) {
                                report.shadowed.push(ShadowedModel {
                                    name: files.spec.name,
                                    sidecar,
                                    used: first.sidecar.clone(),
                                });
                            }
                            continue;
                        }
                        let weight_bytes =
                            std::fs::metadata(&files.bin_path).map_or(0, |m| m.len());
                        let speed = std::fs::read_to_string(&files.param_path)
                            .map_or(Speed::Unknown, |param| Speed::of(&param, files.spec.scale));
                        report.models.push(ModelInfo {
                            name: files.spec.name,
                            scale: files.spec.scale,
                            sidecar,
                            license: files.spec.license,
                            weight_bytes,
                            speed,
                            denoise: files.weak.is_some(),
                        });
                    }
                    Err(e) => report.problems.push(CatalogProblem {
                        sidecar,
                        reason: e.to_string(),
                    }),
                }
            }
        }
        report.models.sort_by(|a, b| a.name.cmp(&b.name));
        report
    }

    /// The model to run for `model` (a family name, a model name or a file
    /// path) to make `to`-sized frames from `from`-sized ones. A family runs
    /// its installed model with the smallest scale that reaches `to` on both
    /// axes, else its largest; anything else is [`Catalog::resolve`]d.
    ///
    /// # Errors
    ///
    /// [`CatalogError::NotInstalled`] when none of a family's models is
    /// installed, otherwise as [`Catalog::resolve`].
    pub fn choose(
        &self,
        model: &str,
        from: (u32, u32),
        to: (u32, u32),
    ) -> Result<Choice, CatalogError> {
        let Some(family) = alias(model) else {
            let sidecar = self.resolve(model)?;
            let scale = ModelSpec::load(&sidecar).ok().map(|f| f.spec.scale);
            return Ok(Choice {
                sidecar,
                alias: None,
                scale,
            });
        };
        let (models, problems) = self.scan();
        let mut installed: Vec<&ModelInfo> = family
            .models
            .iter()
            .filter_map(|name| models.iter().find(|m| m.name == *name))
            .collect();
        installed.sort_by_key(|m| m.scale);
        let reaches = |m: &&ModelInfo| {
            let s = u64::from(m.scale);
            s * u64::from(from.0) >= u64::from(to.0) && s * u64::from(from.1) >= u64::from(to.1)
        };
        let chosen = installed
            .iter()
            .copied()
            .find(reaches)
            .or(installed.last().copied())
            .ok_or_else(|| CatalogError::NotInstalled {
                alias: family.name.to_string(),
                models: family.models.iter().map(ToString::to_string).collect(),
                searched: self.dirs.clone(),
                fetch: family.fetch.to_string(),
                problems: problems
                    .into_iter()
                    .filter(|p| {
                        let stem = p.sidecar.file_stem().and_then(OsStr::to_str);
                        stem.is_some_and(|stem| family.models.contains(&stem))
                    })
                    .collect(),
            })?;
        Ok(Choice {
            sidecar: chosen.sidecar.clone(),
            alias: Some(family.name),
            scale: Some(chosen.scale),
        })
    }

    /// The sidecar for `model`, which is either a file path or a model name.
    ///
    /// It is a path if it contains a path separator or ends in `.json`,
    /// `.param` or `.bin`; a `.param` or `.bin` file stands for the sidecar
    /// next to it (`x.param` → `x.json`). Anything else is a name, looked up
    /// in the catalog's directories only: a file in the current directory
    /// never stands in for a model by name.
    ///
    /// # Errors
    ///
    /// [`CatalogError::NotFound`] (listing the names that exist, the
    /// directories searched and any unreadable `<name>.json`),
    /// [`CatalogError::NoSuchFile`] or [`CatalogError::NoSidecar`].
    pub fn resolve(&self, model: &str) -> Result<PathBuf, CatalogError> {
        if let Some(path) = model_path(model) {
            return sidecar_of(path);
        }
        let (models, problems) = self.scan();
        if let Some(found) = models.iter().find(|m| m.name == model) {
            return Ok(found.sidecar.clone());
        }
        Err(CatalogError::NotFound {
            name: model.to_string(),
            available: models.into_iter().map(|m| m.name).collect(),
            searched: self.dirs.clone(),
            problems: problems
                .into_iter()
                .filter(|p| p.sidecar.file_stem() == Some(OsStr::new(model)))
                .collect(),
        })
    }
}

/// `model` as a file path, if it is one (see [`Catalog::resolve`]).
fn model_path(model: &str) -> Option<&Path> {
    let path = Path::new(model);
    let model_file = path.extension().and_then(OsStr::to_str).is_some_and(|e| {
        ["json", "param", "bin"]
            .iter()
            .any(|k| e.eq_ignore_ascii_case(k))
    });
    (model_file || model.chars().any(std::path::is_separator)).then_some(path)
}

/// The sidecar a model file path stands for.
fn sidecar_of(path: &Path) -> Result<PathBuf, CatalogError> {
    if !path.is_file() {
        return Err(CatalogError::NoSuchFile {
            path: path.to_path_buf(),
        });
    }
    let weights_or_graph = path
        .extension()
        .and_then(OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("param") || e.eq_ignore_ascii_case("bin"));
    if !weights_or_graph {
        return Ok(path.to_path_buf());
    }
    let sidecar = ModelSpec::sidecar_for(path);
    if sidecar.is_file() {
        Ok(sidecar)
    } else {
        Err(CatalogError::NoSidecar {
            file: path.to_path_buf(),
            sidecar,
        })
    }
}

/// Whether two paths name the same existing file.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// JSON sidecars in `dir` and in its immediate subdirectories, sorted;
/// see the module docs for what is skipped.
fn sidecars(dir: &Path) -> Vec<PathBuf> {
    let is_sidecar = |p: &Path| p.is_file() && p.extension().is_some_and(|e| e == "json");
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return found;
    };
    let mut entries: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| !is_hidden(p))
        .collect();
    entries.sort();
    for entry in entries {
        if is_sidecar(&entry) {
            found.push(entry);
        } else if entry.is_dir()
            && !is_install_leftover(&entry)
            && let Ok(inner) = std::fs::read_dir(&entry)
        {
            let mut inner: Vec<PathBuf> = inner
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| !is_hidden(p) && is_sidecar(p))
                .collect();
            inner.sort();
            found.extend(inner);
        }
    }
    found
}

/// A hidden file or directory, such as the `._<name>` metadata files macOS
/// writes on file systems without extended attributes.
fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.as_encoded_bytes().first() == Some(&b'.'))
}

/// A directory a fetch script installs through or keeps as a backup:
/// `<pack>.previous`, `<pack>.previous.<time>`, `<pack>.partial.<id>`,
/// `<pack>.stage.<id>`, `<pack>.staging`. It may hold a half-installed or
/// outdated copy of a pack.
fn is_install_leftover(dir: &Path) -> bool {
    const MARKERS: [&str; 4] = ["previous", "partial", "stage", "staging"];
    dir.file_name().and_then(OsStr::to_str).is_some_and(|name| {
        name.split('.')
            .skip(1)
            .any(|part| MARKERS.iter().any(|m| part.eq_ignore_ascii_case(m)))
    })
}

// ---------------------------------------------------------------------------------------------
// Locations shared by models and drivers
// ---------------------------------------------------------------------------------------------

/// The source tree this crate was built from, for the development
/// fallbacks. Debug builds only: a release build must neither contain nor
/// search a path from the machine that built it.
#[cfg(debug_assertions)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the release build's twin returns None"
)]
fn source_tree() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Some(root.canonicalize().unwrap_or(root))
}

/// The source tree this crate was built from: never known to a release
/// build.
#[cfg(not(debug_assertions))]
fn source_tree() -> Option<PathBuf> {
    None
}

/// How an executable is installed, as far as its directory shows: which
/// directories beside its own belong to the same install (see the module
/// docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// `<prefix>/bin/kinolift`: a Unix or Homebrew prefix, with `lib/` and
    /// `share/` beside `bin/`.
    Prefix,
    /// `<name>.app/Contents/MacOS/kinolift`: a macOS app bundle, with
    /// `Frameworks/` and `Resources/` beside `MacOS/`.
    AppBundle,
    /// Anything else, such as an unpacked release archive: only the
    /// executable's own directory belongs to the install.
    Folder,
}

impl Layout {
    /// The layout of an executable in `exe_dir`.
    fn of(exe_dir: &Path) -> Self {
        let name = exe_dir.file_name();
        if name == Some(OsStr::new("bin")) {
            return Self::Prefix;
        }
        let bundle = exe_dir
            .parent()
            .filter(|contents| contents.file_name() == Some(OsStr::new("Contents")))
            .and_then(Path::parent);
        let in_bundle = bundle
            .and_then(Path::extension)
            .is_some_and(|e| e.eq_ignore_ascii_case("app"));
        if name == Some(OsStr::new("MacOS")) && in_bundle {
            Self::AppBundle
        } else {
            Self::Folder
        }
    }
}

/// The running executable and its directories (see [`exe_dirs_of`]).
fn executable() -> (Option<PathBuf>, Vec<PathBuf>) {
    let Ok(exe) = std::env::current_exe() else {
        return (None, Vec::new());
    };
    let dirs = exe_dirs_of(&exe);
    let file = exe.canonicalize().map_or_else(
        |_| exe.is_absolute().then(|| exe.clone()),
        |real| Some(plain_path(&real)),
    );
    (file, dirs)
}

/// The directories of the running executable (see [`exe_dirs_of`]).
fn exe_dirs() -> Vec<PathBuf> {
    executable().1
}

/// The directory `exe` really is in (symbolic links resolved), then the
/// directory it was started from if that differs. Only absolute paths: a
/// relative one would be resolved against the current directory.
fn exe_dirs_of(exe: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let real_dir = exe
        .canonicalize()
        .ok()
        .and_then(|real| real.parent().map(Path::to_path_buf));
    if let Some(dir) = &real_dir {
        dirs.push(plain_path(dir));
    }
    if let Some(dir) = exe.parent().filter(|d| d.is_absolute()) {
        let same = real_dir
            .as_ref()
            .is_some_and(|real| dir.canonicalize().is_ok_and(|c| &c == real));
        if !same && !dirs.iter().any(|known| known == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    dirs
}

/// A canonical path as people write it. Windows canonical paths are
/// verbatim (`\\?\C:\dir`); this gives the plain form (`C:\dir`) whenever it
/// names the same file, which is also the form ncnn's `LoadLibraryW` can be
/// relied on to open.
/// Other systems' paths are returned as they are.
fn plain_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(plain) = path.to_str().and_then(plain_windows_path) {
        return PathBuf::from(plain);
    }
    path.to_path_buf()
}

/// Whether `path` is a Windows verbatim path (`\\?\...`), which ncnn's
/// `LoadLibraryW` cannot be relied on to open.
fn is_verbatim(path: &Path) -> bool {
    path.as_os_str().as_encoded_bytes().starts_with(br"\\?\")
}

/// The plain form of a Windows verbatim drive path (`\\?\C:\dir` →
/// `C:\dir`), or `None` when the plain form would name another file or none:
/// outside verbatim paths Windows treats `.` and `..`, trailing dots and
/// spaces, `/` and device names such as `NUL` or `COM1.txt` specially, and
/// limits a path to 260 characters. These are the rules of the `dunce`
/// crate. Network (`\\?\UNC\`) and volume paths stay verbatim.
#[cfg(any(windows, test))]
fn plain_windows_path(path: &str) -> Option<&str> {
    const MAX_PATH: usize = 260;
    let plain = path.strip_prefix(r"\\?\")?;
    let drive = plain.as_bytes();
    let is_drive =
        drive.len() >= 3 && drive[0].is_ascii_alphabetic() && drive[1] == b':' && drive[2] == b'\\';
    if !is_drive || path.encode_utf16().count() > MAX_PATH {
        return None;
    }
    let names: Vec<&str> = plain[3..].split('\\').collect();
    let last = names.len() - 1;
    let all_plain = names.iter().enumerate().all(|(i, name)| {
        // An empty name is only the end of a path with a trailing separator.
        if name.is_empty() {
            return i == last;
        }
        let bad_char = name.bytes().any(|c| {
            matches!(
                c,
                0..=31 | b'<' | b'>' | b':' | b'"' | b'/' | b'|' | b'?' | b'*'
            )
        });
        !bad_char && !name.ends_with(['.', ' ']) && !is_device_name(name)
    });
    all_plain.then_some(plain)
}

/// A name Windows reserves for a device in every directory, with or without
/// an extension (`CON`, `nul.txt`, `COM1`, `LPT²`): the list in Microsoft's
/// "Naming Files, Paths, and Namespaces", and the console names.
#[cfg(any(windows, test))]
fn is_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    let stem = stem.to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    // COM0 to COM9 and LPT0 to LPT9; Windows also reads the superscript digits as port numbers.
    let Some(port) = stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
    else {
        return false;
    };
    let mut digits = port.chars();
    matches!(
        (digits.next(), digits.next()),
        (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
    )
}

// ---------------------------------------------------------------------------------------------
// Vulkan driver
// ---------------------------------------------------------------------------------------------

/// Where a Vulkan driver candidate comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DriverSource {
    /// `KINOLIFT_VULKAN_DRIVER` ([`kinolift_ncnn::DRIVER_ENV`]).
    Environment,
    /// Installed with the executable.
    Bundled,
    /// The source tree's `third_party/moltenvk/` (debug builds only).
    SourceTree,
    /// The `LunarG` Vulkan SDK (`VULKAN_SDK`).
    VulkanSdk,
    /// A system-wide install: Homebrew on macOS, the system directory on
    /// Windows.
    System,
    /// The operating system's own library search (Linux and the other Unix
    /// systems), which never consults the current directory.
    Platform,
}

/// What [`locate_vulkan_driver`] found at one place it looked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CandidateStatus {
    /// A Vulkan driver that loads: the one used.
    Usable,
    /// No such file.
    Missing,
    /// The file exists but cannot be used.
    Unusable {
        /// Why, for example the dynamic loader's message.
        reason: String,
    },
}

/// One place [`locate_vulkan_driver`] looked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriverCandidate {
    /// The file, always an absolute path.
    pub path: PathBuf,
    /// Why this place is searched.
    pub source: DriverSource,
    /// What was found there.
    #[serde(flatten)]
    pub status: CandidateStatus,
}

impl fmt::Display for DriverCandidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path.display();
        match &self.status {
            CandidateStatus::Usable => write!(f, "{path}"),
            CandidateStatus::Missing => write!(f, "{path} (missing)"),
            CandidateStatus::Unusable { reason } => write!(f, "{path} ({reason})"),
        }
    }
}

/// The Vulkan driver to use, and how it was found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DriverLookup {
    /// What to put in [`kinolift_ncnn::GpuConfig::driver`]: an absolute
    /// [`VulkanDriver::Path`] (checked on macOS and Windows), or
    /// [`VulkanDriver::Auto`] for the system's Vulkan loader on Linux and the
    /// other Unix systems.
    pub driver: VulkanDriver,
    /// Where the driver comes from.
    pub source: DriverSource,
    /// The places looked at, in order; the last one is the driver used
    /// (empty when the platform's own search is used).
    pub searched: Vec<DriverCandidate>,
}

impl DriverLookup {
    /// The driver file, unless the platform's own search is used.
    pub fn path(&self) -> Option<&Path> {
        match &self.driver {
            VulkanDriver::Path(path) => Some(path),
            VulkanDriver::Auto | VulkanDriver::System => None,
        }
    }
}

/// Why no Vulkan driver can be used. The GPU is unavailable; the CPU still
/// works.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DriverError {
    /// `KINOLIFT_VULKAN_DRIVER` holds a relative path, which the system would
    /// look up in the current directory.
    #[error(
        "{DRIVER_ENV} must be an absolute path, not \"{}\": a relative path would be looked up in the current directory",
        .value.display()
    )]
    RelativeEnv {
        /// The variable's value.
        value: PathBuf,
    },
    /// `KINOLIFT_VULKAN_DRIVER` names a file that cannot be used.
    #[error("{DRIVER_ENV} names {candidate}")]
    EnvUnusable {
        /// The file and what is wrong with it.
        candidate: DriverCandidate,
    },
    /// None of the usual places holds a usable driver.
    #[error("no usable Vulkan driver was found{}", looked_for(.searched))]
    NotFound {
        /// Every place looked at, in order.
        searched: Vec<DriverCandidate>,
    },
}

impl DriverError {
    /// The stable error code, the same as a GPU that fails to start:
    /// `vulkan_unavailable`.
    pub fn code(&self) -> &'static str {
        "vulkan_unavailable"
    }

    /// What the user can do about it.
    pub fn hint(&self) -> &'static str {
        match self {
            Self::RelativeEnv { .. } | Self::EnvUnusable { .. } => {
                "Set KINOLIFT_VULKAN_DRIVER to the absolute path of a Vulkan driver, or unset it."
            }
            Self::NotFound { .. } if cfg!(target_os = "macos") => {
                "Keep libMoltenVK.dylib next to the kinolift program, as the release archives ship it, or install MoltenVK with Homebrew; or run on the CPU."
            }
            Self::NotFound { .. } => {
                "Install your graphics card's current driver, which provides the Vulkan loader; or run on the CPU."
            }
        }
    }

    /// The path [`vulkan_driver`] hands on in place of a driver when this is
    /// why none can be used: an absolute path that is not a file, chosen as
    /// [`vulkan_driver`] describes. Whoever is given it loads nothing and
    /// says so: [`kinolift_ncnn::GpuInstance::new`] fails with
    /// `DriverNotFound`, and the hardware probe reports `library_not_found`
    /// and lists no Vulkan device. Nothing is searched or loaded to make it.
    pub fn stand_in(&self) -> PathBuf {
        DriverSearch::from_process().stand_in(self)
    }
}

fn looked_for(searched: &[DriverCandidate]) -> String {
    if searched.is_empty() {
        "; there was nowhere to look".to_string()
    } else {
        let list: Vec<String> = searched.iter().map(ToString::to_string).collect();
        format!("; looked for {}", list.join(", "))
    }
}

/// Find the Vulkan driver to use, as the module docs describe, and check on
/// macOS and Windows that it loads and is a Vulkan driver.
///
/// The check loads the driver, which runs its initialisers, and a driver
/// that passes stays loaded for the life of the process, so that ncnn's own
/// attempt on the same file finds the library that passed.
/// Call this only when the GPU may be used, never for a run on the CPU.
///
/// # Errors
///
/// [`DriverError`] when no usable driver is found; it lists every place
/// looked at and why each was passed over.
pub fn locate_vulkan_driver() -> Result<DriverLookup, DriverError> {
    locate(&DriverSearch::from_process(), &check_driver)
}

/// The Vulkan driver to load: [`locate_vulkan_driver`]'s choice.
///
/// Like [`locate_vulkan_driver`], this loads the chosen driver on macOS and
/// Windows and keeps it loaded: call it only when the GPU may be used. A run
/// on the CPU gets [`no_vulkan_driver`] instead.
///
/// When no usable driver is found this returns a [`VulkanDriver::Path`]
/// that is not a file, so that [`kinolift_ncnn::GpuInstance::new`] fails with
/// `DriverNotFound` before ncnn is called (ncnn's own search could load a
/// library from the current directory) and
/// [`DeviceChoice::Auto`](crate::DeviceChoice::Auto) falls back to the CPU.
/// That happens on every system: on Linux and the other Unix systems when
/// `KINOLIFT_VULKAN_DRIVER` is relative or names a missing file. The path is
/// chosen to read well in that error: the missing driver file, an unusable
/// one followed by `(not a usable Vulkan driver)`, or, for a relative
/// variable, the executable followed by a note. Where the reason can be
/// shown, use [`locate_vulkan_driver`]: its error says what was searched and
/// why nothing could be used.
pub fn vulkan_driver() -> VulkanDriver {
    let search = DriverSearch::from_process();
    match locate(&search, &check_driver) {
        Ok(found) => found.driver,
        Err(e) => {
            tracing::info!("the GPU is unavailable: {e}");
            VulkanDriver::Path(search.stand_in(&e))
        }
    }
}

/// A driver that is never loaded, for a run that must not use the GPU
/// (`--device cpu`): a path that is not a file, which
/// [`kinolift_ncnn::GpuInstance::new`] refuses before ncnn's own search could
/// run. Nothing is searched or loaded to make it.
pub fn no_vulkan_driver() -> VulkanDriver {
    let search = DriverSearch {
        platform: Platform::current(),
        exe: executable().0,
        ..DriverSearch::default()
    };
    VulkanDriver::Path(search.nowhere(NOT_USED))
}

// The notes that end the paths `vulkan_driver` and `no_vulkan_driver` return in place of a
// driver. Each follows a regular file or the root directory, so no such file can exist. No
// colons: Windows would read one as the start of a stream name.

/// After a driver file that exists but cannot be used.
const UNUSABLE: &str = "(not a usable Vulkan driver)";
/// After the executable, when `KINOLIFT_VULKAN_DRIVER` is relative.
const RELATIVE: &str = "(KINOLIFT_VULKAN_DRIVER must be an absolute path)";
/// After the executable, when there was nowhere to look.
const NOT_FOUND: &str = "(no Vulkan driver was found)";
/// After the executable, for a run on the CPU.
const NOT_USED: &str = "(no Vulkan driver for a run on the CPU)";

/// The operating system families the driver search distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Platform {
    MacOs,
    Windows,
    #[default]
    Other,
}

impl Platform {
    fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(windows) {
            Self::Windows
        } else {
            Self::Other
        }
    }
}

/// Everything the driver search depends on, so that tests can inject it.
#[derive(Debug, Clone, Default)]
struct DriverSearch {
    platform: Platform,
    /// `KINOLIFT_VULKAN_DRIVER`.
    env: Option<OsString>,
    /// The executable file, symbolic links resolved.
    exe: Option<PathBuf>,
    /// See [`exe_dirs_of`].
    exe_dirs: Vec<PathBuf>,
    /// See [`source_tree`].
    source_tree: Option<PathBuf>,
    /// `VULKAN_SDK`.
    sdk: Option<OsString>,
    /// Homebrew's `lib/` directories on macOS, the system directory on
    /// Windows.
    system_dirs: Vec<PathBuf>,
    /// The user IDs whose files are trusted in a directory every user can
    /// write to (see [`foreign_entry`]); `None` where the rule does not apply.
    trusted_owners: Option<Vec<u32>>,
}

impl DriverSearch {
    fn from_process() -> Self {
        let (exe, exe_dirs) = executable();
        Self {
            platform: Platform::current(),
            env: std::env::var_os(DRIVER_ENV),
            trusted_owners: trusted_owners(exe.as_deref()),
            exe,
            exe_dirs,
            source_tree: source_tree(),
            sdk: std::env::var_os("VULKAN_SDK"),
            system_dirs: system_dirs(),
        }
    }

    /// The files to try, in order, after `KINOLIFT_VULKAN_DRIVER`: absolute
    /// paths only, each once.
    fn candidates(&self) -> Vec<(PathBuf, DriverSource)> {
        let mut out: Vec<(PathBuf, DriverSource)> = Vec::new();
        match self.platform {
            Platform::MacOs => {
                for dir in &self.exe_dirs {
                    out.push((dir.join(MOLTENVK), DriverSource::Bundled));
                    if let Some(up) = dir.parent() {
                        match Layout::of(dir) {
                            Layout::AppBundle => {
                                out.push((
                                    up.join("Frameworks").join(MOLTENVK),
                                    DriverSource::Bundled,
                                ));
                            }
                            Layout::Prefix => {
                                out.push((up.join("lib").join(MOLTENVK), DriverSource::Bundled));
                            }
                            Layout::Folder => {}
                        }
                    }
                }
                if let Some(dev) = self.source_tree.as_deref().and_then(newest_dev_moltenvk) {
                    out.push((dev, DriverSource::SourceTree));
                }
                let sdk = self
                    .sdk
                    .as_ref()
                    .map(PathBuf::from)
                    .filter(|p| p.is_absolute())
                    .map(|p| p.join("lib"));
                // MoltenVK itself first: the loader also needs a driver manifest
                // installed before it can do anything.
                for lib in [MOLTENVK, MACOS_LOADER] {
                    if let Some(sdk) = &sdk {
                        out.push((sdk.join(lib), DriverSource::VulkanSdk));
                    }
                    for dir in &self.system_dirs {
                        out.push((dir.join(lib), DriverSource::System));
                    }
                }
            }
            Platform::Windows => {
                // ncnn opens the driver with LoadLibraryW, which cannot be relied on to
                // open a verbatim (`\\?\`) path: an executable directory that has no
                // plain form is left out.
                for dir in self.exe_dirs.iter().filter(|d| !is_verbatim(d)) {
                    out.push((dir.join(WINDOWS_LOADER), DriverSource::Bundled));
                }
                for dir in &self.system_dirs {
                    out.push((dir.join(WINDOWS_LOADER), DriverSource::System));
                }
            }
            Platform::Other => {}
        }
        let mut unique: Vec<(PathBuf, DriverSource)> = Vec::with_capacity(out.len());
        for (path, source) in out {
            if path.is_absolute() && !unique.iter().any(|(p, _)| *p == path) {
                unique.push((path, source));
            }
        }
        unique
    }

    /// What [`vulkan_driver`] returns when `err` leaves no driver: a path
    /// that is not a file, which [`kinolift_ncnn::GpuInstance::new`] rejects
    /// with `DriverNotFound` ("Vulkan driver <path> does not exist or is not
    /// a file") before it calls ncnn. Chosen to make that message as true as
    /// a path can: the missing file itself, or the unusable one followed by
    /// [`UNUSABLE`]. It is never a directory, and never a relative path,
    /// which would be looked up in the current directory.
    fn stand_in(&self, err: &DriverError) -> PathBuf {
        match err {
            DriverError::RelativeEnv { .. } => self.nowhere(RELATIVE),
            DriverError::EnvUnusable { candidate } => match &candidate.status {
                // As kinolift-ncnn itself would have said.
                CandidateStatus::Missing => candidate.path.clone(),
                CandidateStatus::Unusable { .. } | CandidateStatus::Usable => {
                    candidate.path.join(UNUSABLE)
                }
            },
            DriverError::NotFound { searched } => {
                let unusable = searched
                    .iter()
                    .find(|c| matches!(c.status, CandidateStatus::Unusable { .. }));
                match (unusable, searched.first()) {
                    // Something is installed but broken: the more useful thing to name.
                    (Some(bad), _) => bad.path.join(UNUSABLE),
                    // Nothing anywhere: name the first place, where the release archives put it.
                    (None, Some(first)) => first.path.clone(),
                    (None, None) => self.nowhere(NOT_FOUND),
                }
            }
        }
    }

    /// An absolute path ending in `note` that cannot exist: below the
    /// executable, a regular file; failing that, below the root directory
    /// (only root can create anything there, and on macOS not even root) or
    /// the Windows system directory.
    fn nowhere(&self, note: &str) -> PathBuf {
        let base = self.exe.clone().unwrap_or_else(|| match self.platform {
            Platform::Windows => self
                .system_dirs
                .first()
                .cloned()
                .unwrap_or_else(|| PathBuf::from(r"\\?\")),
            Platform::MacOs | Platform::Other => PathBuf::from("/"),
        });
        base.join(note)
    }
}

/// [`locate_vulkan_driver`] for an explicit environment and driver check.
fn locate(
    search: &DriverSearch,
    check: &dyn Fn(&Path) -> Result<(), String>,
) -> Result<DriverLookup, DriverError> {
    if let Some(value) = search.env.as_ref().filter(|v| !v.is_empty()) {
        let path = PathBuf::from(value);
        if !path.is_absolute() {
            return Err(DriverError::RelativeEnv { value: path });
        }
        // The user named this file: the ownership rule is for files found by searching.
        let candidate = examine(path, DriverSource::Environment, check, None);
        return if candidate.status == CandidateStatus::Usable {
            Ok(DriverLookup {
                driver: VulkanDriver::Path(candidate.path.clone()),
                source: DriverSource::Environment,
                searched: vec![candidate],
            })
        } else {
            Err(DriverError::EnvUnusable { candidate })
        };
    }
    if search.platform == Platform::Other {
        return Ok(DriverLookup {
            driver: VulkanDriver::Auto,
            source: DriverSource::Platform,
            searched: Vec::new(),
        });
    }
    let mut searched = Vec::new();
    for (path, source) in search.candidates() {
        let candidate = examine(path, source, check, search.trusted_owners.as_deref());
        let usable = candidate.status == CandidateStatus::Usable;
        let path = candidate.path.clone();
        searched.push(candidate);
        if usable {
            return Ok(DriverLookup {
                driver: VulkanDriver::Path(path),
                source,
                searched,
            });
        }
    }
    Err(DriverError::NotFound { searched })
}

/// What is at `path`. A file is checked with `check`, which loads it, unless
/// `trusted` is given and another user could have put it there (see
/// [`foreign_entry`]): such a file is never loaded.
fn examine(
    path: PathBuf,
    source: DriverSource,
    check: &dyn Fn(&Path) -> Result<(), String>,
    trusted: Option<&[u32]>,
) -> DriverCandidate {
    let status = if !path.is_file() {
        CandidateStatus::Missing
    } else if let Some(reason) = trusted.and_then(|owners| foreign_entry(&path, owners)) {
        CandidateStatus::Unusable { reason }
    } else {
        match check(&path) {
            Ok(()) => CandidateStatus::Usable,
            Err(reason) => CandidateStatus::Unusable { reason },
        }
    };
    DriverCandidate {
        path,
        source,
        status,
    }
}

/// The user IDs trusted to have put a driver in a directory every user can
/// write to: root, the current user and the owner of the executable (whoever
/// can replace the executable can replace anything next to it). `None` on
/// systems whose driver search the rule does not apply to.
#[cfg(target_os = "macos")]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the same signature as on the systems where the rule does not apply"
)]
fn trusted_owners(exe: Option<&Path>) -> Option<Vec<u32>> {
    use std::os::unix::fs::MetadataExt as _;
    let mut owners = vec![0, dl::effective_uid()];
    owners.extend(
        exe.and_then(|exe| std::fs::metadata(exe).ok())
            .map(|m| m.uid()),
    );
    owners.sort_unstable();
    owners.dedup();
    Some(owners)
}

/// See the macOS version: Windows has no such permission bits, and Linux
/// and the other Unix systems do not search for a driver.
#[cfg(not(target_os = "macos"))]
fn trusted_owners(_: Option<&Path>) -> Option<Vec<u32>> {
    None
}

/// Why another user could have put the file at `path` there, if they could:
/// the file, or a directory above it, lies in a directory every user can
/// write to (such as `/tmp` or `/Users/Shared`) and belongs to a user not in
/// `trusted`. Both the path as given and the one its symbolic links lead to
/// are checked. Directories writable by a group are fine (Homebrew makes its
/// prefix writable by the admin group), and so is a file of a trusted user
/// in a world-writable directory, which others cannot rename or remove when
/// that directory is sticky, as shared directories are.
#[cfg(unix)]
fn foreign_entry(path: &Path, trusted: &[u32]) -> Option<String> {
    use std::os::unix::fs::MetadataExt as _;
    let stat = |path: &Path, follow: bool| {
        let meta = if follow {
            std::fs::metadata(path)
        } else {
            std::fs::symlink_metadata(path)
        };
        meta.map(|m| (m.uid(), m.mode()))
    };
    let real = path.canonicalize().ok();
    std::iter::once(path)
        .chain(real.as_deref())
        .find_map(|p| foreign_in(p, path, trusted, &stat))
}

/// Windows has no such permission bits: nothing to check.
#[cfg(not(unix))]
fn foreign_entry(_: &Path, _: &[u32]) -> Option<String> {
    None
}

/// Reads a file system entry's owner and mode bits; the flag says whether
/// to follow a symbolic link.
#[cfg(any(unix, test))]
type Stat = dyn Fn(&Path, bool) -> std::io::Result<(u32, u32)>;

/// [`foreign_entry`] along one path, with the file system injected as
/// `stat`. `candidate` is the path the search found, to word the reason.
#[cfg(any(unix, test))]
fn foreign_in(path: &Path, candidate: &Path, trusted: &[u32], stat: &Stat) -> Option<String> {
    /// Writable by every user.
    const OTHERS_WRITE: u32 = 0o002;
    let mut entry = path;
    while let Some(dir) = entry.parent().filter(|d| !d.as_os_str().is_empty()) {
        let shared = stat(dir, true).is_ok_and(|(_, mode)| mode & OTHERS_WRITE != 0);
        if shared {
            let what = if entry == candidate {
                "it".to_string()
            } else {
                entry.display().to_string()
            };
            match stat(entry, false) {
                Ok((uid, _)) if trusted.contains(&uid) => {}
                Ok((uid, _)) => {
                    return Some(format!(
                        "not loaded: {what} belongs to another user (uid {uid}) and lies in {}, which every user can write to",
                        dir.display()
                    ));
                }
                Err(e) => {
                    return Some(format!(
                        "not loaded: cannot tell who owns {what}, which lies in {}, a directory every user can write to: {e}",
                        dir.display()
                    ));
                }
            }
        }
        entry = dir;
    }
    None
}

/// Homebrew's `lib/` directories, the native one first.
#[cfg(target_os = "macos")]
fn system_dirs() -> Vec<PathBuf> {
    let dirs = if cfg!(target_arch = "aarch64") {
        ["/opt/homebrew/lib", "/usr/local/lib"]
    } else {
        ["/usr/local/lib", "/opt/homebrew/lib"]
    };
    dirs.into_iter().map(PathBuf::from).collect()
}

/// The system directory, where graphics drivers install the Vulkan loader.
#[cfg(windows)]
fn system_dirs() -> Vec<PathBuf> {
    win::system_dir().into_iter().collect()
}

/// None: the platform's own library search is used.
#[cfg(not(any(target_os = "macos", windows)))]
fn system_dirs() -> Vec<PathBuf> {
    Vec::new()
}

/// The newest `third_party/moltenvk/<version>/libMoltenVK.dylib` under
/// `root` (version directories only: staging and backup copies are named
/// differently and never match).
fn newest_dev_moltenvk(root: &Path) -> Option<PathBuf> {
    let mut versions: Vec<(Vec<u32>, PathBuf)> =
        std::fs::read_dir(root.join("third_party").join("moltenvk"))
            .ok()?
            .filter_map(Result::ok)
            .filter_map(|e| {
                let lib = e.path().join(MOLTENVK);
                let version = e
                    .file_name()
                    .to_str()?
                    .split('.')
                    .map(str::parse)
                    .collect::<Result<Vec<u32>, _>>()
                    .ok()?;
                lib.is_file().then_some((version, lib))
            })
            .collect();
    versions.sort();
    versions.pop().map(|(_, lib)| lib)
}

#[cfg(target_os = "macos")]
use dl as loader;
#[cfg(windows)]
use win as loader;

/// Check a driver file as ncnn will load it (module `dl` on macOS, `win` on
/// Windows), under [`kinolift_ncnn::vulkan_first_use`].
///
/// The check may be the first call into a driver, and a driver may set
/// itself up then without a lock of its own: MoltenVK 1.4.2 marks its
/// settings as read before it has read them, so a thread that calls in
/// meanwhile gets settings of zero. MoltenVK then offers Vulkan 0.0 and no
/// extensions, the instance ncnn creates on it has no
/// `vkEnumeratePhysicalDevices`, and ncnn calls a null pointer. The lock is
/// the one [`kinolift_ncnn::GpuInstance::new`] creates its instance under
/// (and the CLI's hardware probe takes), so the first call into a driver
/// finishes before any other thread can make one, whichever makes it.
#[cfg(any(target_os = "macos", windows))]
fn check_driver(path: &Path) -> Result<(), String> {
    let _first_use = kinolift_ncnn::vulkan_first_use();
    loader::check_driver(path)
}

/// Linux and the other Unix systems: nothing to check. A driver that fails to
/// load sends ncnn to the system's Vulkan loader, never to the current
/// directory.
#[cfg(not(any(target_os = "macos", windows)))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the same signature as the macOS and Windows checks"
)]
fn check_driver(_: &Path) -> Result<(), String> {
    Ok(())
}

/// The driver as the Vulkan loader-driver interface defines it.
#[cfg(any(target_os = "macos", windows))]
type NegotiateFn = unsafe extern "system" fn(*mut u32) -> i32;

/// Load a driver the way ncnn's `simplevk.cpp` does and check it the same
/// way: an installable driver exports `vk_icdGetInstanceProcAddr` and, if it
/// exports `vk_icdNegotiateLoaderICDInterfaceVersion`, must accept interface
/// version 5; a Vulkan loader exports `vkGetInstanceProcAddr`.
#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "dlopen and dlsym: the only way to check a driver before ncnn loads it"
)]
mod dl {
    use super::{LOADER_INTERFACE_VERSION, NegotiateFn};
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Path;

    // <dlfcn.h> on Apple platforms.
    const RTLD_NOW: c_int = 0x2;
    const RTLD_LOCAL: c_int = 0x4;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *mut c_char;
        fn geteuid() -> u32;
    }

    /// The user ID the process runs as.
    pub(super) fn effective_uid() -> u32 {
        // SAFETY: geteuid takes no arguments, always succeeds and touches no memory.
        unsafe { geteuid() }
    }

    #[cfg(test)]
    unsafe extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(index: u32) -> *const c_char;
    }

    /// For tests: the file of every image (executable and libraries) loaded in the process.
    #[cfg(test)]
    pub(super) fn loaded_images() -> Vec<std::path::PathBuf> {
        // SAFETY: reads dyld's image count; no arguments.
        let count = unsafe { _dyld_image_count() };
        (0..count)
            .filter_map(|index| {
                // SAFETY: an index past the end gives null, checked below; the name is copied
                // at once, while the image is still loaded.
                let name = unsafe { _dyld_get_image_name(index) };
                (!name.is_null()).then(|| {
                    // SAFETY: dyld's image names are NUL-terminated strings.
                    let bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
                    std::path::PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
                })
            })
            .collect()
    }

    /// See the module docs. A driver that passes stays loaded, so that ncnn's
    /// `dlopen` of the same path gets this very library.
    pub(super) fn check_driver(path: &Path) -> Result<(), String> {
        if !path.is_absolute() {
            return Err("not an absolute path".to_string());
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "the path contains a NUL byte".to_string())?;
        // SAFETY: dlerror takes no arguments; this clears a stale message.
        unsafe { dlerror() };
        // SAFETY: c_path is NUL-terminated and outlives the call; the same flags as ncnn.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!(
                "cannot be loaded: {}",
                last_error().unwrap_or_else(|| "unknown error".to_string())
            ));
        }
        let verdict = check_symbols(handle);
        if verdict.is_err() {
            // SAFETY: handle came from the dlopen above and is closed exactly once.
            unsafe { dlclose(handle) };
        }
        verdict
    }

    fn check_symbols(handle: *mut c_void) -> Result<(), String> {
        if symbol(handle, c"vk_icdGetInstanceProcAddr").is_null() {
            return if symbol(handle, c"vkGetInstanceProcAddr").is_null() {
                Err("not a Vulkan driver: it exports neither vk_icdGetInstanceProcAddr nor vkGetInstanceProcAddr".to_string())
            } else {
                Ok(())
            };
        }
        let negotiate = symbol(handle, c"vk_icdNegotiateLoaderICDInterfaceVersion");
        if negotiate.is_null() {
            return Ok(());
        }
        // SAFETY: the Vulkan loader-driver interface defines this symbol as
        // `VkResult vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t*)`.
        let negotiate = unsafe { std::mem::transmute::<*mut c_void, NegotiateFn>(negotiate) };
        let mut version = LOADER_INTERFACE_VERSION;
        // SAFETY: version is a valid, writable u32 for the duration of the call.
        let result = unsafe { negotiate(&raw mut version) };
        if result == 0 {
            Ok(())
        } else {
            Err(format!(
                "refuses Vulkan loader interface version {LOADER_INTERFACE_VERSION} (VkResult {result})"
            ))
        }
    }

    fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: handle is a live dlopen handle and name is NUL-terminated.
        unsafe { dlsym(handle, name.as_ptr()) }
    }

    /// The dynamic loader's message, without the `dlopen(<path>, <mode>): `
    /// prefix that repeats what the caller already shows.
    fn last_error() -> Option<String> {
        // SAFETY: dlerror returns null or a NUL-terminated string that stays valid until the
        // next dl* call on this thread; it is copied right away.
        let message = unsafe { dlerror() };
        if message.is_null() {
            return None;
        }
        // SAFETY: checked non-null above; see the previous comment.
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        let message = match message.split_once("): ") {
            Some((head, tail)) if head.starts_with("dlopen(") => tail,
            _ => &message,
        };
        Some(message.to_string())
    }
}

/// See [`dl`]: the same checks with `LoadLibraryExW` and `GetProcAddress`.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "LoadLibraryExW and GetProcAddress: the only way to check a driver before ncnn loads it"
)]
mod win {
    use super::{LOADER_INTERFACE_VERSION, NegotiateFn};
    use std::ffi::{CStr, OsString, c_char, c_void};
    use std::os::windows::ffi::{OsStrExt as _, OsStringExt as _};
    use std::path::{Path, PathBuf};

    // The DLL's own directory, then the application directory, System32 and directories added
    // with AddDllDirectory: never the current directory or PATH.
    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(file: *const u16, reserved: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    }

    /// `C:\Windows\System32`, as the system reports it.
    pub(super) fn system_dir() -> Option<PathBuf> {
        let mut buffer = vec![0u16; 260];
        // Two attempts: the second has the size the first one asked for.
        for _ in 0..2 {
            let size = u32::try_from(buffer.len()).ok()?;
            // SAFETY: buffer holds `size` writable u16s.
            let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), size) } as usize;
            if len == 0 {
                return None;
            }
            if len < buffer.len() {
                buffer.truncate(len);
                return Some(PathBuf::from(OsString::from_wide(&buffer)));
            }
            buffer.resize(len, 0);
        }
        None
    }

    /// See the module docs. A driver that passes stays loaded, so that ncnn's
    /// `LoadLibraryW` of the same path gets this very library.
    pub(super) fn check_driver(path: &Path) -> Result<(), String> {
        /// The longest path `LoadLibraryW` takes in a process that has not opted into long
        /// paths, terminating NUL included.
        const MAX_PATH: usize = 260;
        if !path.is_absolute() {
            return Err("not an absolute path".to_string());
        }
        // ncnn opens the path with LoadLibraryW (Kinolift's patch 0003): a driver this check
        // could open but ncnn cannot would leave the GPU unavailable after the check passed.
        if super::is_verbatim(path) {
            return Err(r"ncnn cannot load a driver through a \\?\ path".to_string());
        }
        if path.as_os_str().encode_wide().count() >= MAX_PATH {
            return Err(format!(
                "ncnn cannot load a driver whose path is longer than {} characters",
                MAX_PATH - 1
            ));
        }
        // The path reaches ncnn as UTF-8 (kinolift_ncnn), which ncnn turns back into UTF-16 for
        // LoadLibraryW: any Unicode path works, a name Windows allows but Unicode does not
        // (an unpaired surrogate) cannot be passed on.
        if path.to_str().is_none() {
            return Err("ncnn cannot load a driver whose path is not valid Unicode".to_string());
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        if wide[..wide.len() - 1].contains(&0) {
            return Err("the path contains a NUL character".to_string());
        }
        // SAFETY: wide is NUL-terminated and outlives the call; the reserved argument is null.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if module.is_null() {
            return Err(format!(
                "cannot be loaded: {}",
                std::io::Error::last_os_error()
            ));
        }
        let verdict = check_symbols(module);
        if verdict.is_err() {
            // SAFETY: module came from the LoadLibraryExW above and is freed exactly once.
            unsafe { FreeLibrary(module) };
        }
        verdict
    }

    fn check_symbols(module: *mut c_void) -> Result<(), String> {
        if symbol(module, c"vk_icdGetInstanceProcAddr").is_null() {
            return if symbol(module, c"vkGetInstanceProcAddr").is_null() {
                Err("not a Vulkan driver: it exports neither vk_icdGetInstanceProcAddr nor vkGetInstanceProcAddr".to_string())
            } else {
                Ok(())
            };
        }
        let negotiate = symbol(module, c"vk_icdNegotiateLoaderICDInterfaceVersion");
        if negotiate.is_null() {
            return Ok(());
        }
        // SAFETY: the Vulkan loader-driver interface defines this symbol as
        // `VkResult vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t*)`.
        let negotiate = unsafe { std::mem::transmute::<*mut c_void, NegotiateFn>(negotiate) };
        let mut version = LOADER_INTERFACE_VERSION;
        // SAFETY: version is a valid, writable u32 for the duration of the call.
        let result = unsafe { negotiate(&raw mut version) };
        if result == 0 {
            Ok(())
        } else {
            Err(format!(
                "refuses Vulkan loader interface version {LOADER_INTERFACE_VERSION} (VkResult {result})"
            ))
        }
    }

    fn symbol(module: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: module is a live module handle and name is NUL-terminated.
        unsafe { GetProcAddress(module, name.as_ptr()) }
    }

    #[cfg(test)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetModuleFileNameW(module: *mut c_void, buffer: *mut u16, size: u32) -> u32;
    }

    /// For tests: the file the loaded module named `name` (a file name such as
    /// `vulkan-1.dll`) came from, symbolic links resolved, if one is loaded.
    #[cfg(test)]
    pub(super) fn loaded_module(name: &str) -> Option<PathBuf> {
        let wide: Vec<u16> = std::ffi::OsStr::new(name)
            .encode_wide()
            .chain(Some(0))
            .collect();
        // SAFETY: wide is NUL-terminated and outlives the call; the handle is not kept.
        let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let mut buffer = vec![0u16; 32_768];
        let size = u32::try_from(buffer.len()).ok()?;
        // SAFETY: module is a loaded module and buffer holds `size` writable u16s.
        let len = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), size) } as usize;
        if len == 0 || len >= buffer.len() {
            return None;
        }
        buffer.truncate(len);
        let path = PathBuf::from(OsString::from_wide(&buffer));
        Some(path.canonicalize().unwrap_or(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn sidecar(dir: &Path, name: &str, scale: u32) {
        fs::write(dir.join(format!("{name}.param")), b"7767517\n0 0\n").unwrap();
        fs::write(dir.join(format!("{name}.bin")), [0u8; 16]).unwrap();
        fs::write(
            dir.join(format!("{name}.json")),
            format!(
                r#"{{"schema": 1, "name": "{name}", "param": "{name}.param", "bin": "{name}.bin",
                   "scale": {scale}, "input_blob": "data", "output_blob": "output", "license": "MIT"}}"#
            ),
        )
        .unwrap();
    }

    /// A temporary directory with its canonical path (macOS: /var → /private/var;
    /// Windows: the plain form of the verbatim path), since the catalog canonicalises
    /// what it searches.
    fn tempdir() -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let base = plain_path(&tmp.path().canonicalize().unwrap());
        (tmp, base)
    }

    // --- models -------------------------------------------------------------------------------

    #[test]
    fn directories_come_in_the_documented_order() {
        let (_tmp, base) = tempdir();
        let (a, b) = (base.join("a"), base.join("b"));
        let prefix = base.join("Cellar/kinolift/0.1.0/bin");
        let bundle = base.join("Kinolift.app/Contents/MacOS");
        let archive = base.join("Downloads/kinolift-0.1.0-macos-arm64");
        let env = std::env::join_paths([&b]).unwrap();
        let root = base.join("src");
        let catalog = Catalog::with(
            std::slice::from_ref(&a),
            Some(env),
            &[prefix.clone(), bundle.clone(), archive.clone()],
            Some(&root),
        );
        assert_eq!(
            catalog.dirs(),
            [
                a,
                b,
                prefix.join("models"),
                base.join("Cellar/kinolift/0.1.0/share/kinolift/models"),
                bundle.join("models"),
                base.join("Kinolift.app/Contents/Resources/models"),
                // An unpacked archive: nothing beside it belongs to the install.
                archive.join("models"),
                root.join("third_party/models"),
            ]
        );
    }

    #[test]
    fn the_layout_says_which_neighbouring_directories_belong_to_the_install() {
        for (dir, layout) in [
            ("/opt/homebrew/Cellar/kinolift/0.1.0/bin", Layout::Prefix),
            ("/usr/bin", Layout::Prefix),
            (
                "/Applications/Kinolift.app/Contents/MacOS",
                Layout::AppBundle,
            ),
            (
                "/Applications/Kinolift.APP/Contents/MacOS",
                Layout::AppBundle,
            ),
            (
                "/Users/me/Downloads/kinolift-0.1.0-macos-arm64",
                Layout::Folder,
            ),
            ("/Users/me/Downloads", Layout::Folder),
            ("/Users/me/Contents/MacOS", Layout::Folder),
            ("/Users/me/Kinolift.app/MacOS", Layout::Folder),
            ("/Users/me/binaries", Layout::Folder),
            ("/", Layout::Folder),
        ] {
            assert_eq!(Layout::of(Path::new(dir)), layout, "{dir}");
        }
    }

    #[test]
    fn models_beside_an_unpacked_archive_are_not_part_of_it() {
        // ~/Downloads/kinolift-0.1.0/kinolift, with share/ and Resources/ folders that merely
        // sit in ~/Downloads.
        let (_tmp, base) = tempdir();
        let archive = base.join("Downloads/kinolift-0.1.0");
        let share = base.join("Downloads/share/kinolift/models");
        let resources = base.join("Downloads/Resources/models");
        for dir in [&archive, &share, &resources] {
            fs::create_dir_all(dir).unwrap();
        }
        sidecar(&share, "planted-x2", 2);
        sidecar(&resources, "planted-x4", 4);
        let catalog = Catalog::with(&[], None, std::slice::from_ref(&archive), None);
        assert_eq!(catalog.dirs(), [archive.join("models")]);
        let (models, problems) = catalog.scan();
        assert!(
            models.is_empty() && problems.is_empty(),
            "{models:?} {problems:?}"
        );
    }

    #[test]
    fn without_a_source_tree_no_development_directory_is_searched() {
        // What a release build does: `source_tree()` is `None` there.
        let (_tmp, base) = tempdir();
        let catalog = Catalog::with(&[], None, &[base.join("bin")], None);
        assert!(
            catalog
                .dirs()
                .iter()
                .all(|d| d.starts_with(&base) && !d.ends_with("third_party/models")),
            "{:?}",
            catalog.dirs()
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    fn debug_builds_fall_back_to_the_source_tree() {
        let root = source_tree().expect("debug builds know their source tree");
        assert!(root.join("crates/kinolift-fast/src/catalog.rs").is_file());
        let dev = root.join("third_party/models");
        let dev = dev.canonicalize().unwrap_or(dev);
        let catalog = Catalog::with(&[], None, &exe_dirs(), source_tree().as_deref());
        assert_eq!(catalog.dirs().last(), Some(&dev));
        assert_eq!(DriverSearch::from_process().source_tree, Some(root));
    }

    /// `cargo test --release` runs this one: release builds must not search, or even contain,
    /// the build machine's source tree.
    #[cfg(not(debug_assertions))]
    #[test]
    fn release_builds_know_no_source_tree() {
        assert_eq!(source_tree(), None);
        assert_eq!(DriverSearch::from_process().source_tree, None);
        // Test code may name the tree: test binaries are not shipped. (The executable itself
        // may live in the tree's target/ directory; its own directories are fine.)
        let third_party = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap()
            .join("third_party");
        let catalog = Catalog::with(&[], None, &exe_dirs(), source_tree().as_deref());
        assert!(
            catalog.dirs().iter().all(|d| !d.starts_with(&third_party)),
            "{:?}",
            catalog.dirs()
        );
    }

    #[test]
    fn a_symlinked_executable_finds_what_is_installed_next_to_the_real_one() {
        // The Homebrew layout, bin/kinolift -> ../Cellar/kinolift/0.1.0/bin/kinolift; on
        // Windows, a WinGet link to the package's kinolift.exe.
        let (_tmp, base) = tempdir();
        let exe = if cfg!(windows) {
            "kinolift.exe"
        } else {
            "kinolift"
        };
        let real_bin = base
            .join("Cellar")
            .join("kinolift")
            .join("0.1.0")
            .join("bin");
        let pack = real_bin.join("models").join("pack");
        let link = base.join("bin").join(exe);
        fs::create_dir_all(&pack).unwrap();
        fs::create_dir_all(base.join("bin")).unwrap();
        fs::write(real_bin.join(exe), b"").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("../Cellar/kinolift/0.1.0/bin/kinolift", &link).unwrap();
        #[cfg(windows)]
        if let Err(e) = std::os::windows::fs::symlink_file(real_bin.join(exe), &link) {
            // Creating one takes Developer Mode or administrator rights.
            eprintln!("SKIP: cannot create a symbolic link: {e}");
            return;
        }
        sidecar(&pack, "alpha-x2", 2);

        let dirs = exe_dirs_of(&link);
        // Windows: the plain form, not the verbatim (\\?\) one canonicalize gives.
        assert_eq!(dirs, [real_bin.clone(), base.join("bin")]);
        let catalog = Catalog::with(&[], None, &dirs, None);
        assert_eq!(
            catalog.resolve("alpha-x2").unwrap(),
            pack.join("alpha-x2.json")
        );
        // Started directly, the directory appears once.
        assert_eq!(exe_dirs_of(&real_bin.join(exe)), [real_bin]);
        // A relative path is never used.
        assert!(
            exe_dirs_of(Path::new("kinolift"))
                .iter()
                .all(|d| d.is_absolute())
        );
    }

    #[test]
    fn windows_verbatim_paths_are_made_plain_only_when_that_names_the_same_file() {
        for (verbatim, plain) in [
            (
                r"\\?\C:\Program Files\Kinolift",
                Some(r"C:\Program Files\Kinolift"),
            ),
            (
                r"\\?\c:\Users\me\.cargo\bin\",
                Some(r"c:\Users\me\.cargo\bin\"),
            ),
            (r"\\?\D:\", Some(r"D:\")),
            (r"\\?\C:\a\COM10\x.y", Some(r"C:\a\COM10\x.y")),
            (r"\\?\C:\a\.hidden", Some(r"C:\a\.hidden")),
            // Already plain, or not a drive path.
            (r"C:\Program Files", None),
            (r"\\?\UNC\server\share\dir", None),
            (
                r"\\?\Volume{0b1c2d3e-0000-0000-0000-100000000000}\dir",
                None,
            ),
            (r"\\?\C:", None),
            // Names Windows reads differently outside a verbatim path.
            (r"\\?\C:\a\NUL", None),
            (r"\\?\C:\a\com1.txt", None),
            (r"\\?\C:\a\COM0", None),
            (r"\\?\C:\a\conin$", None),
            (r"\\?\C:\a\nul .txt", None),
            (r"\\?\C:\a\Aux .log\b", None),
            ("\\\\?\\C:\\a\\lpt\u{b9}", None),
            ("\\\\?\\C:\\a\\COM\u{b2}.txt", None),
            (r"\\?\C:\a\trailing.", None),
            (r"\\?\C:\a\trailing ", None),
            (r"\\?\C:\a\..\b", None),
            (r"\\?\C:\a\.\b", None),
            (r"\\?\C:\a\\b", None),
            (r"\\?\C:\a/b", None),
            (r"\\?\C:\a\b:stream", None),
            (r"\\?\C:\a\what?", None),
        ] {
            assert_eq!(plain_windows_path(verbatim), plain, "{verbatim}");
        }
        // Too long for a plain path.
        let long = format!(r"\\?\C:\{}", "d\\".repeat(130));
        assert_eq!(plain_windows_path(&long), None);
        assert!(is_verbatim(Path::new(r"\\?\C:\x")));
        assert!(!is_verbatim(Path::new(r"C:\x")));
    }

    #[test]
    fn the_first_model_of_a_name_wins_and_packs_are_searched() {
        let (_tmp, base) = tempdir();
        let (first, second) = (base.join("first"), base.join("second"));
        let pack = second.join("some-pack");
        for d in [&first, &pack] {
            fs::create_dir_all(d).unwrap();
        }
        sidecar(&first, "alpha-x2", 2);
        sidecar(&pack, "alpha-x2", 4);
        sidecar(&pack, "beta-x4", 4);
        fs::write(second.join("broken.json"), b"{ not json").unwrap();
        let catalog = Catalog::with(&[first.clone(), second.clone()], None, &[], None);
        let (models, problems) = catalog.scan();
        let alpha = models.iter().find(|m| m.name == "alpha-x2").unwrap();
        assert_eq!(
            (alpha.scale, alpha.weight_bytes),
            (2, 16),
            "the earlier directory wins"
        );
        assert!(
            models.iter().any(|m| m.name == "beta-x4"),
            "packs one level down are found"
        );
        // Only the sidecar that cannot be used is a problem: the hidden copy of alpha-x2 is
        // valid, and `kinolift models` and `doctor` print every problem as "cannot be used".
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].sidecar.ends_with("broken.json"));
        let report = catalog.report();
        assert_eq!((report.models, report.problems), (models.clone(), problems));
        assert_eq!(
            report.shadowed,
            [ShadowedModel {
                name: "alpha-x2".to_string(),
                sidecar: pack.join("alpha-x2.json"),
                used: first.join("alpha-x2.json"),
            }]
        );

        assert_eq!(
            catalog.resolve("beta-x4").unwrap(),
            pack.join("beta-x4.json")
        );
        let missing = catalog.resolve("gamma").unwrap_err();
        assert!(
            missing.to_string().contains("alpha-x2, beta-x4"),
            "{missing}"
        );
    }

    #[test]
    fn the_same_file_reached_twice_is_no_conflict() {
        let (_tmp, base) = tempdir();
        let pack = base.join("models/pack");
        fs::create_dir_all(&pack).unwrap();
        sidecar(&pack, "alpha-x2", 2);
        let catalog = Catalog::with(&[pack.clone(), base.join("models")], None, &[], None);
        let report = catalog.report();
        assert_eq!(report.models.len(), 1);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert!(report.shadowed.is_empty(), "{:?}", report.shadowed);
    }

    #[test]
    fn staging_backup_and_hidden_entries_are_skipped() {
        let (_tmp, base) = tempdir();
        for dir in [
            "pack",
            "pack.previous",
            "pack.previous.20261220093000",
            "pack.partial.4242",
            "pack.stage.Ab12Cd",
            "pack.staging",
            ".hidden",
            "v1.5-models",
        ] {
            fs::create_dir_all(base.join(dir)).unwrap();
        }
        sidecar(&base.join("pack"), "current", 2);
        sidecar(&base.join("v1.5-models"), "dotted", 2);
        for (dir, name) in [
            ("pack.previous", "old"),
            ("pack.previous.20261220093000", "older"),
            ("pack.partial.4242", "partial"),
            ("pack.stage.Ab12Cd", "staged"),
            ("pack.staging", "staging"),
            (".hidden", "hidden"),
        ] {
            sidecar(&base.join(dir), name, 2);
        }
        // AppleDouble metadata, as macOS writes it on exFAT and network volumes.
        fs::write(base.join("pack/._current.json"), [0u8, 5, 22, 7]).unwrap();
        fs::write(base.join("._top.json"), [0u8, 5, 22, 7]).unwrap();

        let (models, problems) = Catalog::with(&[base], None, &[], None).scan();
        let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["current", "dotted"]);
        assert!(problems.is_empty(), "{problems:?}");
    }

    /// A family runs the installed model with the smallest scale that
    /// reaches the output size, else its largest; a family with nothing
    /// installed says what installs it.
    #[test]
    fn families_pick_the_variant_for_the_size() {
        let (_tmp, base) = tempdir();
        let catalog = Catalog::with(std::slice::from_ref(&base), None, &[], None);
        let pick = |model: &str, to: (u32, u32)| {
            catalog.choose(model, (100, 50), to).map(|c| {
                (
                    c.sidecar.file_stem().unwrap().to_str().unwrap().to_string(),
                    c.alias,
                )
            })
        };
        // Nothing installed yet.
        let err = pick("anime", (200, 100)).unwrap_err();
        assert_eq!(err.code(), "model_not_found");
        assert!(err.to_string().contains("realesr-animevideov3-x2"), "{err}");
        assert!(
            err.hint()
                .unwrap()
                .contains("tools/models/fetch-dev-ncnn.sh")
        );
        let err = pick("general", (200, 100)).unwrap_err();
        assert!(err.hint().unwrap().contains("fetch-general.sh"), "{err:?}");
        assert!(err.to_string().contains("are not installed"), "{err}");
        // Exact names still need the model itself.
        assert!(matches!(
            pick("realesr-animevideov3-x2", (200, 100)),
            Err(CatalogError::NotFound { .. })
        ));

        sidecar(&base, "realesr-animevideov3-x2", 2);
        sidecar(&base, "realesr-animevideov3-x4", 4);
        let anime = |to| pick("anime", to).unwrap();
        assert_eq!(
            anime((200, 100)),
            ("realesr-animevideov3-x2".into(), Some("anime"))
        );
        assert_eq!(
            anime((150, 75)),
            ("realesr-animevideov3-x2".into(), Some("anime"))
        );
        // ×3 is not installed: ×4 reaches it.
        assert_eq!(
            anime((300, 150)),
            ("realesr-animevideov3-x4".into(), Some("anime"))
        );
        // One axis past ×2 is enough to need ×4.
        assert_eq!(
            anime((200, 101)),
            ("realesr-animevideov3-x4".into(), Some("anime"))
        );
        // Past every scale: the largest.
        assert_eq!(
            anime((700, 350)),
            ("realesr-animevideov3-x4".into(), Some("anime"))
        );
        sidecar(&base, "realesr-animevideov3-x3", 3);
        assert_eq!(
            anime((300, 150)),
            ("realesr-animevideov3-x3".into(), Some("anime"))
        );
        // A name is run as it is, whatever the size.
        assert_eq!(
            pick("realesr-animevideov3-x4", (200, 100)).unwrap(),
            ("realesr-animevideov3-x4".into(), None)
        );
        // The families are the documented ones, the default first.
        assert_eq!(ALIASES[0].name, DEFAULT_ALIAS);
        let names: Vec<_> = ALIASES.iter().map(|a| a.name).collect();
        assert_eq!(names, ["general", "anime", "general-hq", "anime-hq"]);
        assert!(alias("general").is_some() && alias("realesr-general-x4v3").is_none());
    }

    /// A family whose sidecar is there but cannot be used (its weak twin is
    /// missing, say) says why, rather than that it is not installed; other
    /// sidecars' problems are not its business.
    #[test]
    fn a_damaged_family_says_what_is_wrong() {
        let (_tmp, base) = tempdir();
        sidecar(&base, "realesr-general-x4v3", 4);
        let json = base.join("realesr-general-x4v3.json");
        let text = fs::read_to_string(&json).unwrap().replace(
            r#""license": "MIT""#,
            r#""license": "MIT", "denoise": {"weak": "realesr-general-wdn-x4v3", "default": 0.5}"#,
        );
        fs::write(&json, text).unwrap();
        fs::write(base.join("unrelated.json"), "{").unwrap();
        let catalog = Catalog::with(std::slice::from_ref(&base), None, &[], None);
        let err = catalog
            .choose("general", (100, 50), (200, 100))
            .unwrap_err();
        let CatalogError::NotInstalled { problems, .. } = &err else {
            panic!("{err:?}");
        };
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert_eq!(problems[0].sidecar, json);
        let text = err.to_string();
        assert!(
            text.contains("the general models cannot be used (realesr-general-x4v3)")
                && text.contains("realesr-general-x4v3.json cannot be used")
                && text.contains("realesr-general-wdn-x4v3")
                && !text.contains("unrelated"),
            "{text}"
        );
        assert!(
            err.hint().unwrap().contains("reinstall Kinolift"),
            "{err:?}"
        );
    }

    #[test]
    fn model_files_stand_for_their_sidecar() {
        let (_tmp, base) = tempdir();
        sidecar(&base, "alpha-x2", 2);
        let catalog = Catalog::with(&[], None, &[], None);
        let json = base.join("alpha-x2.json");
        for given in ["alpha-x2.json", "alpha-x2.param", "alpha-x2.bin"] {
            let given = base.join(given);
            assert_eq!(catalog.resolve(given.to_str().unwrap()).unwrap(), json);
        }

        fs::remove_file(&json).unwrap();
        let bin = base.join("alpha-x2.bin");
        assert_eq!(
            catalog.resolve(bin.to_str().unwrap()),
            Err(CatalogError::NoSidecar {
                file: bin.clone(),
                sidecar: json.clone()
            })
        );
        assert_eq!(
            catalog.resolve(json.to_str().unwrap()),
            Err(CatalogError::NoSuchFile { path: json })
        );
    }

    #[test]
    fn a_bare_name_never_resolves_from_the_current_directory() {
        // Cargo runs unit tests from the package root, which holds a file named Cargo.toml.
        assert!(Path::new("Cargo.toml").is_file());
        let catalog = Catalog::with(&[], None, &[], None);
        assert!(matches!(
            catalog.resolve("Cargo.toml"),
            Err(CatalogError::NotFound { .. })
        ));
        assert_eq!(model_path("realesrgan-x4plus"), None);
        assert_eq!(model_path("model-v1.5"), None);
        for path in ["x.json", "x.PARAM", "x.bin", "./x", "dir/x"] {
            assert_eq!(model_path(path), Some(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn a_missing_model_says_where_it_was_looked_for_and_what_was_wrong() {
        let (_tmp, base) = tempdir();
        let (mine, other) = (base.join("mine"), base.join("other"));
        fs::create_dir_all(&mine).unwrap();
        sidecar(&mine, "beta-x4", 4);
        fs::write(
            mine.join("mymodel.json"),
            r#"{"schema": 1, "name": "mymodel", "param": "m.param", "bin": "m.bin", "scale": 2,
                "input_blob": "data", "output_blob": "output", "contex": 8}"#,
        )
        .unwrap();
        let catalog = Catalog::with(&[mine.clone(), other.clone()], None, &[], None);
        let err = catalog.resolve("mymodel").unwrap_err();
        let CatalogError::NotFound {
            available,
            searched,
            problems,
            ..
        } = &err
        else {
            panic!("{err:?}");
        };
        assert_eq!(available, &["beta-x4"]);
        assert_eq!(searched, &[mine.clone(), other.clone()]);
        assert_eq!(problems.len(), 1);
        let text = err.to_string();
        for needle in [
            "no model named \"mymodel\"",
            "available: beta-x4",
            &format!("searched {}, {}", mine.display(), other.display()),
            "mymodel.json cannot be used",
            "contex",
        ] {
            assert!(text.contains(needle), "{needle:?} missing from {text}");
        }
        assert_eq!(err.code(), "model_not_found");
    }

    // --- Vulkan driver: the search, with an injected check ------------------------------------

    /// A check that accepts every file except those whose contents start with "corrupt".
    fn fake_check(path: &Path) -> Result<(), String> {
        if fs::read(path).unwrap().starts_with(b"corrupt") {
            Err("cannot be loaded: not a mach-o file".to_string())
        } else {
            Ok(())
        }
    }

    fn mac_search(base: &Path) -> DriverSearch {
        DriverSearch {
            platform: Platform::MacOs,
            exe_dirs: vec![base.join("Cellar/bin"), base.join("bin")],
            sdk: Some(base.join("sdk").into_os_string()),
            system_dirs: vec![base.join("homebrew/lib"), base.join("usr/local/lib")],
            ..DriverSearch::default()
        }
    }

    #[test]
    fn macos_candidates_are_absolute_and_in_the_documented_order() {
        let (_tmp, base) = tempdir();
        let dev = base.join("src/third_party/moltenvk");
        for version in ["1.2.11", "1.4.2", "1.4.2.partial.77", "downloads"] {
            fs::create_dir_all(dev.join(version)).unwrap();
            fs::write(dev.join(version).join(MOLTENVK), b"").unwrap();
        }
        let search = DriverSearch {
            source_tree: Some(base.join("src")),
            ..mac_search(&base)
        };
        let candidates: Vec<(PathBuf, DriverSource)> = search.candidates();
        // Both executable directories are named bin: prefixes, with lib/ beside them.
        let expected = [
            ("Cellar/bin/libMoltenVK.dylib", DriverSource::Bundled),
            ("Cellar/lib/libMoltenVK.dylib", DriverSource::Bundled),
            ("bin/libMoltenVK.dylib", DriverSource::Bundled),
            ("lib/libMoltenVK.dylib", DriverSource::Bundled),
            (
                "src/third_party/moltenvk/1.4.2/libMoltenVK.dylib",
                DriverSource::SourceTree,
            ),
            ("sdk/lib/libMoltenVK.dylib", DriverSource::VulkanSdk),
            ("homebrew/lib/libMoltenVK.dylib", DriverSource::System),
            ("usr/local/lib/libMoltenVK.dylib", DriverSource::System),
            ("sdk/lib/libvulkan.1.dylib", DriverSource::VulkanSdk),
            ("homebrew/lib/libvulkan.1.dylib", DriverSource::System),
            ("usr/local/lib/libvulkan.1.dylib", DriverSource::System),
        ]
        .map(|(p, s)| (base.join(p), s));
        assert_eq!(candidates, expected);

        // Relative locations are dropped, never offered to the dynamic loader.
        let relative = DriverSearch {
            platform: Platform::MacOs,
            exe_dirs: vec![PathBuf::from("bin")],
            sdk: Some("sdk".into()),
            system_dirs: vec![PathBuf::from("lib")],
            ..DriverSearch::default()
        };
        assert_eq!(relative.candidates(), []);
    }

    #[test]
    fn macos_candidates_follow_the_install_layout() {
        let (_tmp, base) = tempdir();
        let bundle = base.join("Kinolift.app/Contents/MacOS");
        let archive = base.join("Downloads/kinolift-0.1.0");
        let search = DriverSearch {
            platform: Platform::MacOs,
            exe_dirs: vec![bundle.clone(), archive.clone()],
            ..DriverSearch::default()
        };
        assert_eq!(
            search.candidates(),
            [
                (bundle.join(MOLTENVK), DriverSource::Bundled),
                (
                    base.join("Kinolift.app/Contents/Frameworks").join(MOLTENVK),
                    DriverSource::Bundled
                ),
                (archive.join(MOLTENVK), DriverSource::Bundled),
            ]
        );
    }

    #[test]
    fn a_driver_beside_an_unpacked_archive_is_never_loaded() {
        // ~/Downloads/kinolift-0.1.0/kinolift, with lib/ and Frameworks/ folders that merely
        // sit in ~/Downloads: what is in them is not part of the install.
        let (_tmp, base) = tempdir();
        let archive = base.join("Downloads/kinolift-0.1.0");
        fs::create_dir_all(&archive).unwrap();
        for dir in ["Downloads/lib", "Downloads/Frameworks"] {
            fs::create_dir_all(base.join(dir)).unwrap();
            fs::write(base.join(dir).join(MOLTENVK), b"").unwrap();
        }
        let search = DriverSearch {
            platform: Platform::MacOs,
            exe_dirs: vec![archive.clone()],
            ..DriverSearch::default()
        };
        let err = locate(&search, &|path| panic!("{} was loaded", path.display())).unwrap_err();
        let DriverError::NotFound { searched } = &err else {
            panic!("{err:?}")
        };
        let bundled = archive.join(MOLTENVK);
        let looked_at: Vec<&Path> = searched.iter().map(|c| c.path.as_path()).collect();
        assert_eq!(looked_at, [bundled.as_path()]);
    }

    #[test]
    fn windows_candidates_are_the_loader_next_to_the_program_then_the_system_one() {
        let (_tmp, base) = tempdir();
        let search = DriverSearch {
            platform: Platform::Windows,
            exe_dirs: vec![base.join("app")],
            system_dirs: vec![base.join("System32")],
            ..DriverSearch::default()
        };
        assert_eq!(
            search.candidates(),
            [
                (base.join("app/vulkan-1.dll"), DriverSource::Bundled),
                (base.join("System32/vulkan-1.dll"), DriverSource::System),
            ]
        );
        // A directory left verbatim (no plain form names it) would reach LoadLibraryW as a
        // \\?\ path: it is left out. (Elsewhere such a path is not even absolute.)
        let verbatim = DriverSearch {
            exe_dirs: vec![PathBuf::from(r"\\?\C:\Program Files\NUL")],
            ..search
        };
        assert_eq!(
            verbatim.candidates(),
            [(base.join("System32/vulkan-1.dll"), DriverSource::System)]
        );
    }

    #[test]
    fn other_systems_keep_the_platform_search() {
        let (_tmp, base) = tempdir();
        let exe = base.join("bin/kinolift");
        let search = DriverSearch {
            platform: Platform::Other,
            exe: Some(exe.clone()),
            exe_dirs: vec![base.join("bin")],
            ..DriverSearch::default()
        };
        assert_eq!(search.candidates(), []);
        let found = locate(&search, &|_| panic!("nothing is checked")).unwrap();
        assert_eq!(found.driver, VulkanDriver::Auto);
        assert_eq!(found.source, DriverSource::Platform);
        assert_eq!(found.path(), None);

        // The variable follows the same rules everywhere: on Linux too, dlopen resolves a
        // relative path that contains a slash against the current directory.
        let with_env = |value: &OsStr| DriverSearch {
            env: Some(value.to_os_string()),
            ..search.clone()
        };
        let relative = locate(
            &with_env(OsStr::new("drivers/libvulkan_lvp.so")),
            &fake_check,
        )
        .unwrap_err();
        assert!(matches!(relative, DriverError::RelativeEnv { .. }));
        let lavapipe = base.join("libvulkan_lvp.so");
        fs::write(&lavapipe, b"").unwrap();
        let found = locate(&with_env(lavapipe.as_os_str()), &fake_check).unwrap();
        assert_eq!(
            (found.driver, found.source),
            (VulkanDriver::Path(lavapipe), DriverSource::Environment)
        );
        // What `vulkan_driver` hands on then: never the system loader, which the variable
        // was meant to replace.
        let missing = base.join("missing/libvulkan_lvp.so");
        let err = locate(&with_env(missing.as_os_str()), &fake_check).unwrap_err();
        assert_eq!(search.stand_in(&err), missing);
        assert_eq!(search.stand_in(&relative), exe.join(RELATIVE));
    }

    #[test]
    fn the_first_usable_driver_wins_and_the_ones_before_it_are_reported() {
        let (_tmp, base) = tempdir();
        fs::create_dir_all(base.join("bin")).unwrap();
        fs::create_dir_all(base.join("homebrew/lib")).unwrap();
        fs::write(base.join("bin/libMoltenVK.dylib"), b"corrupt").unwrap();
        fs::write(base.join("homebrew/lib/libMoltenVK.dylib"), b"").unwrap();
        let found = locate(&mac_search(&base), &fake_check).unwrap();
        let used = base.join("homebrew/lib/libMoltenVK.dylib");
        assert_eq!(found.driver, VulkanDriver::Path(used.clone()));
        assert_eq!(found.path(), Some(used.as_path()));
        assert_eq!(found.source, DriverSource::System);
        let statuses: Vec<(&Path, &CandidateStatus)> = found
            .searched
            .iter()
            .map(|c| (c.path.as_path(), &c.status))
            .collect();
        assert_eq!(statuses.len(), 6, "{statuses:?}");
        assert_eq!(
            statuses[2],
            (
                base.join("bin/libMoltenVK.dylib").as_path(),
                &CandidateStatus::Unusable {
                    reason: "cannot be loaded: not a mach-o file".to_string()
                }
            )
        );
        assert_eq!(statuses[5], (used.as_path(), &CandidateStatus::Usable));
        assert!(
            statuses[..5]
                .iter()
                .enumerate()
                .all(|(i, (_, s))| i == 2 || **s == CandidateStatus::Missing)
        );
    }

    #[test]
    fn the_driver_variable_must_be_an_absolute_path_to_a_usable_driver() {
        let (_tmp, base) = tempdir();
        let with_env = |value: &OsStr| DriverSearch {
            env: Some(value.to_os_string()),
            ..mac_search(&base)
        };
        // Relative: refused without looking at the file system.
        for value in [
            "libvulkan.dylib",
            "./libMoltenVK.dylib",
            "drivers/libMoltenVK.dylib",
        ] {
            assert_eq!(
                locate(&with_env(OsStr::new(value)), &|_| panic!("not checked")),
                Err(DriverError::RelativeEnv {
                    value: PathBuf::from(value)
                })
            );
        }
        // Absolute: the only candidate, whatever else is installed.
        fs::create_dir_all(base.join("homebrew/lib")).unwrap();
        fs::write(base.join("homebrew/lib/libMoltenVK.dylib"), b"").unwrap();
        let missing = base.join("missing/libMoltenVK.dylib");
        let err = locate(&with_env(missing.as_os_str()), &fake_check).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "KINOLIFT_VULKAN_DRIVER names {} (missing)",
                missing.display()
            )
        );
        let corrupt = base.join("corrupt.dylib");
        fs::write(&corrupt, b"corrupt").unwrap();
        assert!(matches!(
            locate(&with_env(corrupt.as_os_str()), &fake_check),
            Err(DriverError::EnvUnusable { candidate }) if candidate.path == corrupt
        ));
        let good = base.join("good.dylib");
        fs::write(&good, b"").unwrap();
        let found = locate(&with_env(good.as_os_str()), &fake_check).unwrap();
        assert_eq!(
            (found.driver, found.source),
            (VulkanDriver::Path(good), DriverSource::Environment)
        );
        // Empty means unset.
        let found = locate(&with_env(OsStr::new("")), &fake_check).unwrap();
        assert_eq!(found.source, DriverSource::System);
    }

    /// What `GpuInstance::new` makes of a path handed on in place of a driver: it must refuse
    /// it with `DriverNotFound` before calling ncnn. Returns the error message.
    fn refused(path: &Path) -> String {
        assert!(path.is_absolute(), "{path:?} is relative");
        // Neither a file nor a directory: nothing that could ever be loaded.
        assert!(!path.exists(), "{path:?} exists");
        let err = VulkanDriver::Path(path.to_path_buf())
            .resolve()
            .unwrap_err();
        assert!(
            matches!(&err, kinolift_ncnn::Error::DriverNotFound { path: p } if p == path),
            "{err:?}"
        );
        err.to_string()
    }

    #[test]
    fn without_a_usable_driver_ncnn_is_never_reached() {
        let (_tmp, base) = tempdir();
        fs::create_dir_all(base.join("bin")).unwrap();
        let exe = base.join("bin/kinolift");
        fs::write(&exe, b"").unwrap();
        let search = DriverSearch {
            exe: Some(exe.clone()),
            ..mac_search(&base)
        };
        let err = locate(&search, &fake_check).unwrap_err();
        let DriverError::NotFound { searched } = &err else {
            panic!("{err:?}")
        };
        assert_eq!(searched.len(), search.candidates().len());
        assert!(err.to_string().starts_with(&format!(
            "no usable Vulkan driver was found; looked for {} (missing), ",
            base.join("Cellar/bin/libMoltenVK.dylib").display()
        )));
        assert_eq!(err.code(), "vulkan_unavailable");

        // Nothing installed: the stand-in names the place the release archives put it.
        let path = search.stand_in(&err);
        assert_eq!(path, base.join("Cellar/bin").join(MOLTENVK));
        refused(&path);

        // A bundled driver that cannot be used: named with a note, never handed on, and
        // never replaced by the directory it is in.
        let bundled = base.join("bin").join(MOLTENVK);
        fs::write(&bundled, b"corrupt").unwrap();
        let err = locate(&search, &fake_check).unwrap_err();
        let path = search.stand_in(&err);
        assert_eq!(path, bundled.join(UNUSABLE));
        let message = refused(&path);
        assert!(message.contains(&path.display().to_string()), "{message}");

        // KINOLIFT_VULKAN_DRIVER: a missing file is named as it is, as kinolift-ncnn itself
        // names it; an unusable one gets the note; a relative one names the variable.
        let with_env = |value: &Path| DriverSearch {
            env: Some(value.as_os_str().to_os_string()),
            ..search.clone()
        };
        let missing = base.join("drivers/libMoltenVK.dylib");
        let err = locate(&with_env(&missing), &fake_check).unwrap_err();
        assert_eq!(search.stand_in(&err), missing);
        refused(&missing);
        let corrupt = base.join("corrupt.dylib");
        fs::write(&corrupt, b"corrupt").unwrap();
        let err = locate(&with_env(&corrupt), &fake_check).unwrap_err();
        assert_eq!(search.stand_in(&err), corrupt.join(UNUSABLE));
        refused(&corrupt.join(UNUSABLE));
        let err = locate(&with_env(Path::new("libvulkan.dylib")), &fake_check).unwrap_err();
        assert_eq!(search.stand_in(&err), exe.join(RELATIVE));
        refused(&exe.join(RELATIVE));

        // Nowhere to look, and no executable to name.
        let nowhere = DriverSearch {
            platform: Platform::current(),
            ..DriverSearch::default()
        };
        let path = nowhere.stand_in(&DriverError::NotFound { searched: vec![] });
        #[cfg(unix)]
        assert_eq!(path, Path::new("/").join(NOT_FOUND));
        refused(&path);
    }

    #[test]
    fn every_caller_gets_the_same_stand_in_for_an_error() {
        let (_tmp, base) = tempdir();
        let search = DriverSearch::from_process();
        let missing = base.join("missing/libMoltenVK.dylib");
        let errors = [
            DriverError::EnvUnusable {
                candidate: DriverCandidate {
                    path: missing.clone(),
                    source: DriverSource::Environment,
                    status: CandidateStatus::Missing,
                },
            },
            DriverError::RelativeEnv {
                value: PathBuf::from("libvulkan.dylib"),
            },
            DriverError::NotFound { searched: vec![] },
        ];
        for err in &errors {
            // What `vulkan_driver` hands on for the same error in this process.
            let path = err.stand_in();
            assert_eq!(path, search.stand_in(err), "{err}");
            refused(&path);
        }
        assert_eq!(errors[0].stand_in(), missing, "named as it is");
        assert!(errors[1].stand_in().ends_with(RELATIVE));
        assert!(errors[2].stand_in().ends_with(NOT_FOUND));
    }

    #[test]
    fn a_run_on_the_cpu_gets_a_driver_that_is_never_loaded() {
        let VulkanDriver::Path(path) = no_vulkan_driver() else {
            panic!("not a path")
        };
        assert!(path.ends_with(NOT_USED), "{path:?}");
        refused(&path);
    }

    // --- Vulkan driver: files another user could have planted ---------------------------------

    /// A file system for `foreign_in`: path → (owner, mode). A path not listed cannot be read.
    fn fake_fs(
        entries: &[(&str, u32, u32)],
    ) -> impl Fn(&Path, bool) -> std::io::Result<(u32, u32)> {
        let entries: Vec<(PathBuf, u32, u32)> = entries
            .iter()
            .map(|&(path, uid, mode)| (PathBuf::from(path), uid, mode))
            .collect();
        move |path: &Path, _follow: bool| {
            entries
                .iter()
                .find(|(p, _, _)| p == path)
                .map(|&(_, uid, mode)| (uid, mode))
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::PermissionDenied))
        }
    }

    #[test]
    fn a_driver_in_a_shared_directory_must_belong_to_a_trusted_user() {
        const ME: u32 = 501;
        const OTHER: u32 = 502;
        let files = fake_fs(&[
            ("/", 0, 0o755),
            ("/tmp", 0, 0o1777),
            ("/tmp/mine", ME, 0o755),
            ("/tmp/mine/libMoltenVK.dylib", ME, 0o644),
            ("/tmp/theirs", OTHER, 0o755),
            ("/tmp/theirs/libMoltenVK.dylib", OTHER, 0o644),
            ("/tmp/libMoltenVK.dylib", OTHER, 0o644),
            // Homebrew's prefix is writable by the admin group, not by everyone.
            ("/opt", 0, 0o755),
            ("/opt/homebrew", ME, 0o755),
            ("/opt/homebrew/lib", ME, 0o775),
            ("/opt/homebrew/lib/libMoltenVK.dylib", OTHER, 0o644),
            // exFAT and FAT: everything everyone's, and owned by whoever looks.
            ("/Volumes", 0, 0o755),
            ("/Volumes/USB", ME, 0o777),
            ("/Volumes/USB/kinolift", ME, 0o777),
            ("/Volumes/USB/kinolift/libMoltenVK.dylib", ME, 0o777),
        ]);
        let check = |path: &str| foreign_in(Path::new(path), Path::new(path), &[0, ME], &files);
        for fine in [
            "/tmp/mine/libMoltenVK.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/Volumes/USB/kinolift/libMoltenVK.dylib",
        ] {
            assert_eq!(check(fine), None, "{fine}");
        }
        assert_eq!(
            check("/tmp/libMoltenVK.dylib").as_deref(),
            Some(
                "not loaded: it belongs to another user (uid 502) and lies in /tmp, which every \
                 user can write to"
            )
        );
        let reason = check("/tmp/theirs/libMoltenVK.dylib").unwrap();
        assert!(
            reason.contains("/tmp/theirs belongs to another user (uid 502)"),
            "{reason}"
        );
        // An entry of a shared directory whose owner cannot be read is not trusted either.
        let reason = check("/tmp/gone/libMoltenVK.dylib").unwrap();
        assert!(
            reason.starts_with("not loaded: cannot tell who owns /tmp/gone, which lies in /tmp"),
            "{reason}"
        );
        // Trusting the other user too (the executable's owner, say) accepts their files.
        let trusting =
            |path: &str| foreign_in(Path::new(path), Path::new(path), &[0, ME, OTHER], &files);
        assert_eq!(trusting("/tmp/theirs/libMoltenVK.dylib"), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_driver_another_user_could_have_planted_is_not_loaded() {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        let (_tmp, base) = tempdir();
        let me = fs::metadata(&base).unwrap().uid();
        // shared/ is writable by everyone, like /tmp or /Users/Shared.
        let shared = base.join("shared");
        let bin = shared.join("kinolift/bin");
        fs::create_dir_all(&bin).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
        let driver = bin.join(MOLTENVK);
        fs::write(&driver, b"").unwrap();
        // A symbolic link elsewhere does not hide where the file really is.
        std::os::unix::fs::symlink(&bin, base.join("link")).unwrap();
        let linked = base.join("link").join(MOLTENVK);

        assert_eq!(foreign_entry(&driver, &[0, me]), None);
        assert_eq!(foreign_entry(&linked, &[0, me]), None);
        // As another user would see it: shared/kinolift is not theirs.
        let owned = format!(
            "{} belongs to another user (uid {me})",
            shared.join("kinolift").display()
        );
        for path in [&driver, &linked] {
            let reason = foreign_entry(path, &[]).unwrap();
            assert!(reason.contains(&owned), "{reason}");
        }

        // The search reports such a file and never loads it.
        let search = DriverSearch {
            platform: Platform::MacOs,
            exe_dirs: vec![bin.clone()],
            trusted_owners: Some(Vec::new()),
            ..DriverSearch::default()
        };
        let err = locate(&search, &|path| panic!("{} was loaded", path.display())).unwrap_err();
        let DriverError::NotFound { searched } = &err else {
            panic!("{err:?}")
        };
        assert!(
            matches!(&searched[0].status, CandidateStatus::Unusable { reason } if reason.contains(&owned)),
            "{searched:?}"
        );
        let trusting = DriverSearch {
            trusted_owners: Some(vec![0, me]),
            ..search
        };
        let found = locate(&trusting, &fake_check).unwrap();
        assert_eq!(found.driver, VulkanDriver::Path(driver));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn root_the_current_user_and_the_owner_of_the_executable_are_trusted() {
        use std::os::unix::fs::MetadataExt as _;
        // A new file belongs to the user the process runs as.
        let probe = tempfile::NamedTempFile::new().unwrap();
        assert_eq!(
            dl::effective_uid(),
            fs::metadata(probe.path()).unwrap().uid()
        );
        let exe = std::env::current_exe().unwrap();
        let owners = trusted_owners(Some(&exe)).unwrap();
        for uid in [0, dl::effective_uid(), fs::metadata(&exe).unwrap().uid()] {
            assert!(owners.contains(&uid), "{uid} not in {owners:?}");
        }
        assert_eq!(owners.len(), {
            let mut unique = vec![0, dl::effective_uid(), fs::metadata(&exe).unwrap().uid()];
            unique.sort_unstable();
            unique.dedup();
            unique.len()
        });
        assert!(DriverSearch::from_process().trusted_owners.is_some());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn only_the_macos_search_checks_owners() {
        assert_eq!(trusted_owners(None), None);
        assert_eq!(DriverSearch::from_process().trusted_owners, None);
    }

    // --- Vulkan driver: the real check and ncnn, macOS -----------------------------------------

    /// Compile `source` into a dynamic library at `out`; false if there is no C compiler.
    #[cfg(target_os = "macos")]
    fn compile_dylib(source: &str, out: &Path, defines: &[String]) -> bool {
        let dir = out.parent().unwrap();
        let src = dir.join(format!("{}.c", out.file_name().unwrap().to_string_lossy()));
        fs::write(&src, source).unwrap();
        std::process::Command::new("cc")
            .arg("-dynamiclib")
            .arg("-o")
            .arg(out)
            .arg(format!(
                "-Wl,-install_name,@rpath/{}",
                out.file_name().unwrap().to_string_lossy()
            ))
            .args(defines)
            .arg(&src)
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(target_os = "macos")]
    const FAKE_ICD: &str = r"
        void *vk_icdGetInstanceProcAddr(void *instance, const char *name) { return 0; }
        int vk_icdNegotiateLoaderICDInterfaceVersion(unsigned *version) {
            return *version >= 5 ? NEGOTIATE_RESULT : -9;
        }
    ";

    #[cfg(target_os = "macos")]
    #[test]
    fn the_driver_check_loads_drivers_and_rejects_everything_else() {
        let (_tmp, base) = tempdir();
        let good = base.join("good-icd.dylib");
        let refusing = base.join("refusing-icd.dylib");
        let loader = base.join("loader.dylib");
        let plain = base.join("plain.dylib");
        let built = compile_dylib(FAKE_ICD, &good, &["-DNEGOTIATE_RESULT=0".into()])
            && compile_dylib(FAKE_ICD, &refusing, &["-DNEGOTIATE_RESULT=-9".into()])
            && compile_dylib(
                "void *vkGetInstanceProcAddr(void *i, const char *n) { return 0; }",
                &loader,
                &[],
            )
            && compile_dylib("int unrelated(void) { return 1; }", &plain, &[]);
        if !built {
            assert!(
                std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1"),
                "KINOLIFT_REQUIRE_LIVE=1 but no C compiler (cc) is available"
            );
            eprintln!("SKIP: no C compiler (cc)");
            return;
        }
        assert_eq!(check_driver(&good), Ok(()));
        assert_eq!(check_driver(&loader), Ok(()));
        let refused = check_driver(&refusing).unwrap_err();
        assert!(
            refused.contains("interface version 5 (VkResult -9)"),
            "{refused}"
        );
        let unrelated = check_driver(&plain).unwrap_err();
        assert!(unrelated.starts_with("not a Vulkan driver"), "{unrelated}");
        let garbage = base.join("garbage.dylib");
        fs::write(&garbage, b"corrupt").unwrap();
        let broken = check_driver(&garbage).unwrap_err();
        assert!(broken.starts_with("cannot be loaded: "), "{broken}");
        assert!(!broken.contains("dlopen("), "{broken}");
        assert_eq!(
            check_driver(Path::new("good-icd.dylib")),
            Err("not an absolute path".to_string())
        );
    }

    /// A driver that sets itself up on its first call and marks that done before it is, without
    /// a lock, as MoltenVK 1.4.2 reads its settings: a call that comes in meanwhile finds the
    /// set-up half done and fails (`VK_ERROR_INITIALIZATION_FAILED`).
    #[cfg(target_os = "macos")]
    const LAZY_ICD: &str = r"
        #include <unistd.h>
        static int started, ready;
        void *vk_icdGetInstanceProcAddr(void *instance, const char *name) { return 0; }
        int vk_icdNegotiateLoaderICDInterfaceVersion(unsigned *version) {
            if (__atomic_exchange_n(&started, 1, __ATOMIC_SEQ_CST) == 0) {
                usleep(300 * 1000);
                __atomic_store_n(&ready, 1, __ATOMIC_SEQ_CST);
            }
            return __atomic_load_n(&ready, __ATOMIC_SEQ_CST) ? 0 : -3;
        }
    ";

    /// Two threads that start the GPU at once check the same driver at once. The check is the
    /// first call into the driver, so a driver that sets itself up then (MoltenVK does) must
    /// finish that before another thread calls in: checks run one at a time.
    #[cfg(target_os = "macos")]
    #[test]
    fn drivers_are_checked_one_at_a_time() {
        let (_tmp, base) = tempdir();
        let lazy = base.join("lazy-icd.dylib");
        if !compile_dylib(LAZY_ICD, &lazy, &[]) {
            assert!(
                std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1"),
                "KINOLIFT_REQUIRE_LIVE=1 but no C compiler (cc) is available"
            );
            eprintln!("SKIP: no C compiler (cc)");
            return;
        }
        let start = std::sync::Barrier::new(2);
        let verdicts: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let checks: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        check_driver(&lazy)
                    })
                })
                .collect();
            checks
                .into_iter()
                .map(|check| check.join().unwrap())
                .collect()
        });
        assert_eq!(verdicts, [Ok(()), Ok(())]);
    }

    /// A driver check is a first call into a driver like the one a GPU instance being created
    /// makes, so it waits for the lock that instance creation holds: the first call into
    /// MoltenVK finishes before another can start, whichever crate makes it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_driver_check_waits_for_other_first_uses() {
        let (_tmp, base) = tempdir();
        let lazy = base.join("lazy-icd.dylib");
        if !compile_dylib(LAZY_ICD, &lazy, &[]) {
            assert!(
                std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1"),
                "KINOLIFT_REQUIRE_LIVE=1 but no C compiler (cc) is available"
            );
            eprintln!("SKIP: no C compiler (cc)");
            return;
        }
        let held = kinolift_ncnn::vulkan_first_use();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let started = std::time::Instant::now();
                let verdict = check_driver(&lazy);
                done.send((verdict, started.elapsed())).unwrap();
            });
            // The check itself takes the lazy driver's 300 ms set-up and a
            // little more; one that did not wait would be done well before.
            let early = finished.recv_timeout(std::time::Duration::from_secs(2));
            assert!(
                early.is_err(),
                "the check ran while the lock was held: {early:?}"
            );
            drop(held);
            // Other tests in this process may take the lock next and create
            // a GPU instance under it, which takes seconds on a loaded
            // machine: the bound only catches a check that never runs.
            let (verdict, _) = finished
                .recv_timeout(std::time::Duration::from_secs(120))
                .expect("the check ran once the lock was free");
            assert_eq!(verdict, Ok(()));
        });
    }

    #[cfg(all(target_os = "macos", debug_assertions))]
    #[test]
    fn the_development_moltenvk_passes_the_driver_check() {
        let Some(dev) = source_tree().as_deref().and_then(newest_dev_moltenvk) else {
            assert!(
                std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1"),
                "KINOLIFT_REQUIRE_LIVE=1 but MoltenVK is missing (run tools/moltenvk/fetch.sh)"
            );
            eprintln!("SKIP: no development MoltenVK (tools/moltenvk/fetch.sh)");
            return;
        };
        assert_eq!(check_driver(&dev), Ok(()));
    }

    /// Names macOS looks up in the current directory when a library is opened by its bare name:
    /// the ones ncnn's own search (`simplevk.cpp`) opened before Kinolift's patch 0003 (the
    /// system loader, the well-known drivers, then `libmomoten`). The patched search opens
    /// absolute paths only; all of them stay planted, so a search that opens a bare name again
    /// is caught.
    #[cfg(target_os = "macos")]
    const PLANTED_NAMES: [&str; 5] = [
        "libvulkan.dylib",
        "libvulkan.1.dylib",
        "libMoltenVK.dylib",
        "libvulkan_kosmickrisp.dylib",
        "libmomoten.dylib",
    ];

    /// A library that records being loaded: it creates `$KINOLIFT_PLANT_MARKERS/<its name>`.
    #[cfg(target_os = "macos")]
    const PLANTED: &str = r#"
        #include <fcntl.h>
        #include <stdio.h>
        #include <stdlib.h>
        #include <unistd.h>
        __attribute__((constructor)) static void planted(void) {
            const char *dir = getenv("KINOLIFT_PLANT_MARKERS");
            char path[4096];
            int fd;
            if (dir == NULL || snprintf(path, sizeof path, "%s/%s", dir, PLANT_NAME) >= (int)sizeof path)
                return;
            fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0)
                close(fd);
        }
    "#;

    /// For the planted-library tests: the child's scenario, and the executable directory it
    /// pretends to have.
    #[cfg(any(target_os = "macos", windows))]
    const CHILD_SCENARIO: &str = "KINOLIFT_TEST_PLANTED_SCENARIO";
    #[cfg(any(target_os = "macos", windows))]
    const CHILD_EXE_DIR: &str = "KINOLIFT_TEST_PLANTED_EXE_DIR";

    /// Runs the test `child` of this binary in a child process in `cwd`, with the scenario,
    /// `vars`, and `KINOLIFT_VULKAN_DRIVER` set to `driver` (unset if `None`), but without what
    /// a user's shell would not have or what would steer the driver search elsewhere. Returns
    /// everything the child printed.
    #[cfg(any(target_os = "macos", windows))]
    fn run_child(
        child: &str,
        cwd: &Path,
        scenario: &str,
        driver: Option<&OsStr>,
        vars: &[(&str, &Path)],
    ) -> String {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", child, "--nocapture", "--test-threads=1"])
            .current_dir(cwd)
            .env(CHILD_SCENARIO, scenario);
        for (name, value) in vars {
            command.env(name, value);
        }
        for var in [
            DRIVER_ENV,
            "VK_ICD_FILENAMES",
            "VK_DRIVER_FILES",
            "VK_ADD_DRIVER_FILES",
            "NCNN_VULKAN_DRIVER",
            "VULKAN_SDK",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "DYLD_FRAMEWORK_PATH",
            "DYLD_FALLBACK_FRAMEWORK_PATH",
            "DYLD_INSERT_LIBRARIES",
        ] {
            command.env_remove(var);
        }
        if let Some(value) = driver {
            command.env(DRIVER_ENV, value);
        }
        let out = command.output().unwrap();
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{scenario}: the child failed\n{log}");
        assert!(
            log.contains("1 passed"),
            "{scenario}: the child did not run\n{log}"
        );
        log
    }

    /// What the child printed on its `[child] <label>: <value>` line.
    #[cfg(any(target_os = "macos", windows))]
    fn child_says<'a>(log: &'a str, label: &str) -> &'a str {
        let prefix = format!("[child] {label}: ");
        log.lines()
            .find_map(|line| line.strip_prefix(prefix.as_str()))
            .unwrap_or_else(|| panic!("the child printed no {label:?}\n{log}"))
            .trim()
    }

    /// One scenario of `gpu_init_never_loads_a_library_from_the_working_directory`, in a child
    /// process (the working directory and ncnn's Vulkan instance belong to the whole process).
    /// Does nothing when the test suite runs it.
    #[cfg(target_os = "macos")]
    #[test]
    fn planted_library_child() {
        let Ok(scenario) = std::env::var(CHILD_SCENARIO) else {
            return;
        };
        let driver = match scenario.as_str() {
            "bare_name" => VulkanDriver::Path(PathBuf::from("libvulkan.dylib")),
            "ncnn_search" => VulkanDriver::System,
            "default" | "relative_env" | "corrupt_env" => vulkan_driver(),
            "corrupt_bundled" => {
                let search = DriverSearch {
                    platform: Platform::MacOs,
                    exe_dirs: vec![PathBuf::from(std::env::var_os(CHILD_EXE_DIR).unwrap())],
                    ..DriverSearch::default()
                };
                let err = locate(&search, &check_driver).unwrap_err();
                eprintln!("[child] {err}");
                VulkanDriver::Path(search.stand_in(&err))
            }
            "cpu" => no_vulkan_driver(),
            other => panic!("unknown scenario {other}"),
        };
        let result = kinolift_ncnn::GpuInstance::new(&kinolift_ncnn::GpuConfig {
            driver: driver.clone(),
        });
        eprintln!(
            "[child] {scenario}: {driver:?} -> {:?}",
            result.as_ref().map(|_| "a Vulkan instance")
        );
        let vulkan: Vec<String> = dl::loaded_images()
            .iter()
            .filter_map(|image| image.file_name()?.to_str().map(str::to_string))
            .filter(|name| {
                let name = name.to_ascii_lowercase();
                name.contains("vulkan") || name.contains("moltenvk") || name.contains("momoten")
            })
            .collect();
        eprintln!("[child] Vulkan libraries loaded: {}", vulkan.join(","));
    }

    /// The planted-library check: GPU start-up from a directory holding a library under every
    /// bare name ncnn's search used to try must load none of them, ncnn's own search included.
    /// A control run, which hands ncnn one of those names as its driver, shows that they would
    /// be loaded.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_init_never_loads_a_library_from_the_working_directory() {
        let (_tmp, base) = tempdir();
        // The working directory: a folder of downloaded videos, say.
        let cwd = base.join("videos");
        let build = base.join("build");
        for dir in [&cwd, &build] {
            fs::create_dir_all(dir).unwrap();
        }
        let planted = PLANTED_NAMES.iter().all(|name| {
            compile_dylib(
                PLANTED,
                &build.join(name),
                &[format!("-DPLANT_NAME=\"{name}\"")],
            ) && fs::rename(build.join(name), cwd.join(name)).is_ok()
        });
        if !planted {
            assert!(
                std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1"),
                "KINOLIFT_REQUIRE_LIVE=1 but no C compiler (cc) is available"
            );
            eprintln!("SKIP: no C compiler (cc)");
            return;
        }
        // A corrupt driver outside the working directory, and an install whose bundled MoltenVK
        // is corrupt: both make ncnn fall back to its search if they reach it.
        let corrupt = base.join("drivers/libMoltenVK.dylib");
        let app = base.join("app/bin");
        for dir in [corrupt.parent().unwrap(), &app] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(&corrupt, b"corrupt").unwrap();
        fs::write(app.join(MOLTENVK), b"corrupt").unwrap();

        let scenarios: [(&str, Option<&OsStr>, bool); 7] = [
            ("bare_name", None, true),
            ("ncnn_search", None, false),
            ("default", None, false),
            ("relative_env", Some(OsStr::new("libvulkan.dylib")), false),
            ("corrupt_env", Some(corrupt.as_os_str()), false),
            ("corrupt_bundled", None, false),
            ("cpu", None, false),
        ];
        // With a development MoltenVK the default search finds and loads it: then the CPU run
        // must be seen to load nothing at all, not merely nothing planted.
        let dev_driver = source_tree().as_deref().and_then(newest_dev_moltenvk);
        for (scenario, env, control) in scenarios {
            let markers = base.join("markers").join(scenario);
            fs::create_dir_all(&markers).unwrap();
            let log = run_child(
                "catalog::tests::planted_library_child",
                &cwd,
                scenario,
                env,
                &[(CHILD_EXE_DIR, &app), ("KINOLIFT_PLANT_MARKERS", &markers)],
            );
            let mut loaded: Vec<String> = fs::read_dir(&markers)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            loaded.sort();
            if control {
                assert!(
                    loaded.iter().any(|name| name == "libvulkan.dylib"),
                    "the control run, which hands ncnn the bare name libvulkan.dylib, loaded no \
                     planted library, so this test cannot show anything: {loaded:?}\n{log}"
                );
            } else {
                assert!(
                    loaded.is_empty(),
                    "{scenario}: planted libraries were loaded from the working directory: \
                     {loaded:?}\n{log}"
                );
            }
            let vulkan = child_says(&log, "Vulkan libraries loaded");
            if scenario == "cpu" {
                assert_eq!(
                    vulkan, "",
                    "a run on the CPU loaded a Vulkan library\n{log}"
                );
            }
            if scenario == "default" && dev_driver.is_some() {
                assert!(
                    vulkan.contains(MOLTENVK),
                    "the default search did not load the development MoltenVK, so the CPU \
                     run cannot show anything\n{log}"
                );
            }
        }
    }

    // --- Vulkan driver: the real check and ncnn, Windows ---------------------------------------

    #[cfg(windows)]
    fn require_live() -> bool {
        std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1")
    }

    #[cfg(windows)]
    #[test]
    fn the_windows_driver_check_refuses_what_ncnn_cannot_load() {
        let system = win::system_dir().expect("the system directory");
        assert!(system.is_absolute() && system.is_dir(), "{system:?}");
        assert_eq!(system_dirs(), std::slice::from_ref(&system));
        // A library that loads but is no Vulkan driver.
        let kernel32 = system.join("kernel32.dll");
        let refused = check_driver(&kernel32).unwrap_err();
        assert!(refused.starts_with("not a Vulkan driver"), "{refused}");
        assert_eq!(
            check_driver(Path::new("vulkan-1.dll")),
            Err("not an absolute path".to_string())
        );
        // Paths that LoadLibraryW, which ncnn uses, cannot be relied on to take.
        let verbatim = PathBuf::from(format!(r"\\?\{}", kernel32.display()));
        let refused = check_driver(&verbatim).unwrap_err();
        assert!(refused.contains(r"\\?\"), "{refused}");
        let long = system.join("a".repeat(250)).join(WINDOWS_LOADER);
        let refused = check_driver(&long).unwrap_err();
        assert!(refused.contains("longer than 259 characters"), "{refused}");
        // A name that is not valid Unicode cannot reach ncnn, which takes UTF-8.
        let (_tmp, base) = tempdir();
        {
            use std::os::windows::ffi::OsStringExt as _;
            let mut name: Vec<u16> = "driver".encode_utf16().collect();
            name.push(0xD800);
            name.extend(".dll".encode_utf16());
            let unpaired = base.join(OsString::from_wide(&name));
            let refused = check_driver(&unpaired).unwrap_err();
            assert!(refused.contains("not valid Unicode"), "{refused}");
        }
        // Any Unicode name is opened as it is (ncnn uses LoadLibraryW since Kinolift's patch
        // 0003): this one is found, and refused as no library at all.
        let accented = base.join("s\u{fc}r\u{fc}c\u{fc}.dll");
        fs::write(&accented, b"MZ").unwrap();
        let refused = check_driver(&accented).unwrap_err();
        assert!(refused.starts_with("cannot be loaded: "), "{refused}");
        // A file that is no library at all.
        let garbage = base.join("garbage.dll");
        fs::write(&garbage, b"corrupt").unwrap();
        let refused = check_driver(&garbage).unwrap_err();
        assert!(refused.starts_with("cannot be loaded: "), "{refused}");
    }

    #[cfg(windows)]
    #[test]
    fn the_windows_search_finds_a_working_driver() {
        match locate_vulkan_driver() {
            Ok(found) => {
                let path = found.path().expect("a driver file");
                assert_eq!(check_driver(path), Ok(()));
                if std::env::var_os(DRIVER_ENV).is_some_and(|v| !v.is_empty()) {
                    assert_eq!(found.source, DriverSource::Environment);
                }
            }
            Err(e) => {
                assert!(
                    !require_live(),
                    "KINOLIFT_REQUIRE_LIVE=1 but no usable Vulkan driver: {e}"
                );
                eprintln!("SKIP: no usable Vulkan driver: {e}");
            }
        }
    }

    /// Names Windows looks up in the current directory when ncnn falls back to its own search
    /// (`simplevk.cpp`: the system loader, then `momoten`; the well-known driver names are
    /// tried only when the driver store holds them).
    #[cfg(windows)]
    const PLANTED_DLLS: [&str; 2] = ["vulkan-1.dll", "momoten.dll"];

    /// One scenario of `gpu_init_never_loads_a_dll_from_the_working_directory`, in a child
    /// process. Does nothing when the test suite runs it.
    #[cfg(windows)]
    #[test]
    fn planted_dll_child() {
        let Ok(scenario) = std::env::var(CHILD_SCENARIO) else {
            return;
        };
        let driver = match scenario.as_str() {
            "ncnn_search" => VulkanDriver::System,
            "default" | "relative_env" | "corrupt_env" | "env" => vulkan_driver(),
            "corrupt_bundled" => {
                let search = DriverSearch {
                    platform: Platform::Windows,
                    exe_dirs: vec![PathBuf::from(std::env::var_os(CHILD_EXE_DIR).unwrap())],
                    ..DriverSearch::default()
                };
                let err = locate(&search, &check_driver).unwrap_err();
                eprintln!("[child] {err}");
                VulkanDriver::Path(search.stand_in(&err))
            }
            "cpu" => no_vulkan_driver(),
            other => panic!("unknown scenario {other}"),
        };
        let result = kinolift_ncnn::GpuInstance::new(&kinolift_ncnn::GpuConfig {
            driver: driver.clone(),
        });
        eprintln!(
            "[child] {scenario}: {driver:?} -> {:?}",
            result.as_ref().map(|_| "a Vulkan instance")
        );
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        let planted: Vec<&str> = PLANTED_DLLS
            .into_iter()
            .filter(|name| {
                win::loaded_module(name).is_some_and(|file| file.parent() == Some(cwd.as_path()))
            })
            .collect();
        eprintln!("[child] planted libraries loaded: {}", planted.join(","));
        eprintln!("[child] instance: {}", result.is_ok());
    }

    /// The planted-library check on Windows, where `LoadLibraryW` looks for a bare name in the
    /// current directory after the system directories. No C compiler can be relied on here, so
    /// the planted libraries are copies of the driver `KINOLIFT_VULKAN_DRIVER` names (lavapipe
    /// on CI): a real driver stays loaded once ncnn takes it, which is what shows it was taken.
    #[cfg(windows)]
    #[test]
    fn gpu_init_never_loads_a_dll_from_the_working_directory() {
        let Some(driver) = std::env::var_os(DRIVER_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        else {
            assert!(
                !require_live(),
                "KINOLIFT_REQUIRE_LIVE=1 but KINOLIFT_VULKAN_DRIVER names no driver to plant"
            );
            eprintln!("SKIP: KINOLIFT_VULKAN_DRIVER names no driver to plant");
            return;
        };
        if let Err(e) = check_driver(&driver) {
            assert!(
                !require_live(),
                "KINOLIFT_REQUIRE_LIVE=1 but {} cannot be used: {e}",
                driver.display()
            );
            eprintln!("SKIP: {} cannot be used: {e}", driver.display());
            return;
        }
        let (_tmp, base) = tempdir();
        // The working directory: a folder of downloaded videos, say.
        let cwd = base.join("videos");
        let app = base.join("app");
        let drivers = base.join("drivers");
        for dir in [&cwd, &app, &drivers] {
            fs::create_dir_all(dir).unwrap();
        }
        for name in PLANTED_DLLS {
            let planted = cwd.join(name);
            if fs::hard_link(&driver, &planted).is_err() {
                fs::copy(&driver, &planted).unwrap();
            }
        }
        // A corrupt driver outside the working directory, and an install whose bundled loader
        // is corrupt: both make ncnn fall back to its search if they reach it.
        let corrupt = drivers.join(WINDOWS_LOADER);
        fs::write(&corrupt, b"corrupt").unwrap();
        fs::write(app.join(WINDOWS_LOADER), b"corrupt").unwrap();
        // ncnn's own search finds a system loader before the working directory: without one
        // (as on CI), the control run shows the planted library being taken.
        let system_loader = system_dirs()
            .iter()
            .any(|dir| dir.join(WINDOWS_LOADER).is_file());

        let scenarios: [(&str, Option<&OsStr>, bool); 7] = [
            ("ncnn_search", None, !system_loader),
            ("default", None, false),
            ("relative_env", Some(OsStr::new(WINDOWS_LOADER)), false),
            ("corrupt_env", Some(corrupt.as_os_str()), false),
            ("env", Some(driver.as_os_str()), false),
            ("corrupt_bundled", None, false),
            ("cpu", None, false),
        ];
        for (scenario, env, control) in scenarios {
            let log = run_child(
                "catalog::tests::planted_dll_child",
                &cwd,
                scenario,
                env,
                &[(CHILD_EXE_DIR, &app)],
            );
            let planted = child_says(&log, "planted libraries loaded");
            if control {
                assert!(
                    planted.split(',').any(|name| name == "vulkan-1.dll"),
                    "the control run through ncnn's own search loaded no planted library, so \
                     this test cannot show anything: {planted:?}\n{log}"
                );
            } else {
                assert_eq!(
                    planted, "",
                    "{scenario}: planted libraries were loaded from the working directory\n{log}"
                );
            }
            if scenario == "env" && require_live() {
                assert_eq!(
                    child_says(&log, "instance"),
                    "true",
                    "the driver KINOLIFT_VULKAN_DRIVER names was not used\n{log}"
                );
            }
        }
    }

    /// A driver whose path is not plain ASCII is used like any other: ncnn opens it with
    /// `LoadLibraryW` since Kinolift's patch 0003, and the check no longer refuses it. The
    /// driver is a copy of the one `KINOLIFT_VULKAN_DRIVER` names (Mesa's lavapipe on CI) in a
    /// folder whose name no single ANSI code page can spell, and must give the same result as
    /// the original: a Vulkan instance, in a child process (the instance is process-wide).
    #[cfg(windows)]
    #[test]
    fn a_driver_in_a_non_ascii_folder_is_used() {
        let Some(driver) = std::env::var_os(DRIVER_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        else {
            assert!(
                !require_live(),
                "KINOLIFT_REQUIRE_LIVE=1 but KINOLIFT_VULKAN_DRIVER names no driver to copy"
            );
            eprintln!("SKIP: KINOLIFT_VULKAN_DRIVER names no driver to copy");
            return;
        };
        let (_tmp, base) = tempdir();
        let folder = base.join("s\u{fc}r\u{fc}c\u{fc} \u{30c9}\u{30e9}\u{30a4}\u{30d0}");
        let cwd = base.join("videos");
        for dir in [&folder, &cwd] {
            fs::create_dir_all(dir).unwrap();
        }
        let copy = folder.join(driver.file_name().expect("a driver file name"));
        fs::copy(&driver, &copy).unwrap();
        let instance = |path: &Path| {
            let log = run_child(
                "catalog::tests::planted_dll_child",
                &cwd,
                "env",
                Some(path.as_os_str()),
                &[],
            );
            (child_says(&log, "instance") == "true", log)
        };
        let (original, original_log) = instance(&driver);
        let (copied, copied_log) = instance(&copy);
        assert_eq!(
            copied, original,
            "the copy in a non-ASCII folder was not used as the original was\noriginal:\n\
             {original_log}\ncopy:\n{copied_log}"
        );
        if require_live() {
            assert!(
                copied,
                "no Vulkan instance with the copied driver\n{copied_log}"
            );
        }
    }
}
