//! Taking identifying details out of a report before it is shared.
//!
//! `kinolift doctor --redact` replaces the values of hardware identifiers
//! (GPU UUIDs, PCI bus addresses, Windows adapter LUIDs, macOS registry IDs)
//! with `null`, writes the home folder as `~`, and shortens every path to
//! its last name, wherever they appear: `/opt/homebrew/bin/ffmpeg` becomes
//! `…/ffmpeg`, and `~/Videos/models/x2.json` becomes `~/…/x2.json`. Then
//! the hardware check's own rules ([`Redactor`]) write the user name as
//! `<user>` wherever it stands as a word, and the UUIDs and PCI addresses
//! that messages quote as `<uuid>` and `<pci>`. What is left (models of
//! hardware, driver and OS versions, the names of files) is what a bug
//! report needs, and names no user, folder, drive or server.

use kinolift_hw::Redactor;
use serde_json::Value;
use std::path::Path;

/// JSON keys whose values identify one particular machine or device rather
/// than a model of hardware. The hardware report clears its own
/// ([`kinolift_hw::HardwareReport::redacted`]); this list is the second
/// line of defence, for every part of a report.
const IDENTIFIERS: &[&str] = &[
    "uuid",
    "device_uuid",
    "luid",
    "registry_id",
    "bus_id",
    "pci_bus",
    "serial",
    "serial_number",
];

/// What a report to be shared leaves out, for the user running Kinolift.
#[derive(Debug, Clone)]
pub struct Sharing {
    /// The home folder, as [`home_dirs`] gives it.
    homes: Vec<String>,
    /// The hardware check's rules for the user name, UUIDs and PCI
    /// addresses.
    redactor: Redactor,
}

impl Sharing {
    /// For the user running this process.
    pub fn for_current_user() -> Self {
        Self::new(home_dirs(), Redactor::for_current_user())
    }

    /// With the given home folder spellings and hardware-check rules.
    pub fn new(homes: Vec<String>, redactor: Redactor) -> Self {
        Self { homes, redactor }
    }

    /// The hardware check's rules, for its own report.
    pub fn redactor(&self) -> &Redactor {
        &self.redactor
    }

    /// `text` as a report to be shared writes it (see the module
    /// documentation).
    pub fn text(&self, text: &str) -> String {
        // Paths first: a user name inside one goes with its folders.
        self.redactor.text(&shared_text(text, &self.homes))
    }
}

/// The current user's home folder, as the environment gives it and as it
/// resolves on disk (they differ when it is reached through a link, or on
/// Windows through a short 8.3 name such as `C:\Users\RUNNER~1`). Windows
/// resolves to a verbatim path (`\\?\C:\...`); its plain form, which the
/// paths in a report use, is listed too.
pub fn home_dirs() -> Vec<String> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let Some(home) = std::env::var_os(var).filter(|h| !h.is_empty()) else {
        return Vec::new();
    };
    let home = Path::new(&home);
    // A home at the root of a disk would match every path.
    if home.parent().is_none() {
        return Vec::new();
    }
    let mut dirs = vec![home.to_string_lossy().into_owned()];
    if let Ok(resolved) = std::fs::canonicalize(home) {
        for spelling in [kinolift_engine::paths::plain(&resolved), resolved] {
            let spelling = spelling.to_string_lossy().into_owned();
            if !dirs.contains(&spelling) {
                dirs.push(spelling);
            }
        }
    }
    dirs
}

/// Characters that continue a file or folder name.
fn name_char(c: char) -> bool {
    c.is_alphanumeric() || c == '-' || c == '_'
}

/// Whether a path that stops where `rest` begins ends a whole name there.
fn ends_name(rest: &str) -> bool {
    let mut chars = rest.chars();
    match chars.next() {
        None | Some('/' | '\\') => true,
        // `~/me.old` is another folder; `~/me.` ends a sentence.
        Some('.') => !chars.next().is_some_and(name_char),
        Some(c) => !name_char(c),
    }
}

/// Whether a path that starts right after `before` starts a whole name
/// (`/var/me` inside `/private/var/me` does not).
fn starts_name(before: &str) -> bool {
    before
        .chars()
        .next_back()
        .is_none_or(|c| !name_char(c) && c != '.')
}

/// `text` with each of `homes` (as a whole path, in any letter case)
/// written as `~`.
pub fn home_to_tilde(text: &str, homes: &[String]) -> String {
    // Longest first: a home and the path it resolves to can contain each
    // other (`/var/me` and `/private/var/me`).
    let mut homes: Vec<&String> = homes.iter().filter(|h| !h.is_empty()).collect();
    homes.sort_by_key(|h| std::cmp::Reverse(h.len()));
    let mut text = text.to_string();
    for home in homes {
        let needle = home.to_ascii_lowercase();
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_str();
        // ASCII lower-casing keeps every byte offset, so positions found in
        // the lower-cased copy are valid in the original.
        while let Some(at) = rest.to_ascii_lowercase().find(&needle) {
            let end = at + needle.len();
            out.push_str(&rest[..at]);
            if starts_name(&out) && ends_name(&rest[end..]) {
                out.push('~');
            } else {
                out.push_str(&rest[at..end]);
            }
            rest = &rest[end..];
        }
        out.push_str(rest);
        text = out;
    }
    text
}

/// What a shortened path writes for the folders it leaves out.
const ELIDED: char = '…';

/// Whether a path may begin right after `before`: at the start of the
/// text, or after a space, an opening quote or bracket, or `=`; not inside
/// a word, a number such as `1/2`, or a URL.
fn opens_path(before: Option<char>) -> bool {
    before.is_none_or(|c| {
        c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '(' | '[' | '{' | '<' | '=')
    })
}

/// Whether `c` can begin a file or folder name (`/ ` and `//` begin none).
fn begins_name(c: char) -> bool {
    name_char(c) || c == '.'
}

/// Whether `c` separates the names in a path; `windows` for a path that
/// can only be a Windows one, where `\` separates names too.
fn separates(c: char, windows: bool) -> bool {
    c == '/' || (windows && c == '\\')
}

/// Where a path that starts at `at` in `text` has its first name.
struct PathStart {
    /// Byte offset of the first name.
    names: usize,
    /// Whether the path is in the home folder (`~`).
    home: bool,
    /// Whether it is a Windows path.
    windows: bool,
}

/// The path that starts at `at`, if one does: `/a`, `~/a`, `C:\a`,
/// `\\server\a`, or one of the last two after `\\?\`.
fn path_start(text: &str, at: usize) -> Option<PathStart> {
    if !opens_path(text[..at].chars().next_back()) {
        return None;
    }
    let rest = &text[at..];
    let start = |skip: usize, home: bool, windows: bool| {
        rest[skip..]
            .chars()
            .next()
            .is_some_and(begins_name)
            .then_some(PathStart {
                names: at + skip,
                home,
                windows,
            })
    };
    let drive = |s: &str| {
        let b = s.as_bytes();
        b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && matches!(b[2], b'\\' | b'/')
    };
    if let Some(verbatim) = rest
        .strip_prefix(r"\\?\")
        .or_else(|| rest.strip_prefix(r"\\.\"))
    {
        return if verbatim.starts_with(r"~\") {
            start(6, true, true)
        } else if drive(verbatim) {
            start(7, false, true)
        } else if verbatim.starts_with(r"UNC\") {
            start(8, false, true)
        } else {
            None
        };
    }
    if let Some(separator) = rest.strip_prefix('~').and_then(|r| r.chars().next())
        && (separator == '/' || separator == '\\')
    {
        start(2, true, separator == '\\')
    } else if rest.starts_with(r"\\") {
        start(2, false, true)
    } else if drive(rest) {
        start(3, false, true)
    } else if rest.starts_with('/') {
        start(1, false, false)
    } else {
        None
    }
}

/// Where the path whose names begin at `from` ends: at a character no
/// path in a message goes on past (a quote, `,`, `;`, `:`, a line break,
/// a closing bracket it did not open), or before a space that another
/// path follows. Spaces inside it are kept: folders have them.
fn path_end(text: &str, from: usize) -> usize {
    let mut depth = 0_u32;
    for (offset, c) in text[from..].char_indices() {
        let at = from + offset;
        match c {
            '(' => depth += 1,
            ')' if depth > 0 => depth -= 1,
            ')' | ']' | '}' | '>' | '<' | '|' | '"' | '\'' | '`' | ',' | ';' | ':' => return at,
            c if c.is_whitespace() => {
                if matches!(c, '\n' | '\r' | '\t') {
                    return at;
                }
                let next = at + c.len_utf8();
                let word = text[next..].trim_start_matches(' ');
                let word_at = text.len() - word.len();
                if path_start(text, word_at).is_some() {
                    return at;
                }
            }
            _ => {}
        }
    }
    text.len()
}

/// `path` shortened to its last name, or as it is when it has only one.
fn shorten(path: &str, start: &PathStart, names: &str) -> String {
    let windows = start.windows;
    let trimmed = names.trim_end_matches(|c| separates(c, windows));
    let trailing = &names[trimmed.len()..];
    let Some(cut) = trimmed.rfind(|c| separates(c, windows)) else {
        return path.to_string();
    };
    let separator = &trimmed[cut..=cut];
    let last = &trimmed[cut + 1..];
    let home = if start.home {
        format!("~{separator}")
    } else {
        String::new()
    };
    format!("{home}{ELIDED}{separator}{last}{trailing}")
}

/// `text` with every path in it shortened to its last name (see the
/// module documentation), after [`home_to_tilde`].
fn shorten_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < text.len() {
        if let Some(start) = path_start(text, at) {
            let end = path_end(text, start.names);
            out.push_str(&shorten(&text[at..end], &start, &text[start.names..end]));
            at = end;
        } else {
            let c = text[at..].chars().next().unwrap_or_default();
            out.push(c);
            at += c.len_utf8().max(1);
        }
    }
    out
}

/// `text` with the home folder (`homes`) as `~`, and every path shortened
/// to its last name.
fn shared_text(text: &str, homes: &[String]) -> String {
    shorten_paths(&home_to_tilde(text, homes))
}

/// Take the identifiers, the home folder, the folders of every path and
/// the user name out of `value`, as `sharing` says.
pub fn redact(value: &mut Value, sharing: &Sharing) {
    match value {
        Value::String(text) => *text = sharing.text(text),
        Value::Array(items) => {
            for item in items {
                redact(item, sharing);
            }
        }
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                if IDENTIFIERS.contains(&key.as_str()) {
                    *item = Value::Null;
                } else {
                    redact(item, sharing);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_home_folder_becomes_a_tilde_only_as_a_whole_name() {
        let homes = ["/Users/al".to_string()];
        assert_eq!(
            home_to_tilde("/Users/al/bin/ffmpeg", &homes),
            "~/bin/ffmpeg"
        );
        assert_eq!(home_to_tilde("/users/AL/x", &homes), "~/x");
        assert_eq!(
            home_to_tilde("cannot read /Users/al: denied", &homes),
            "cannot read ~: denied"
        );
        assert_eq!(home_to_tilde("in /Users/al.", &homes), "in ~.");
        assert_eq!(home_to_tilde("/Users/alice/x", &homes), "/Users/alice/x");
        assert_eq!(home_to_tilde("/Users/al.old/x", &homes), "/Users/al.old/x");
        let resolved = ["/var/me".to_string(), "/private/var/me".to_string()];
        assert_eq!(home_to_tilde("/private/var/me/m", &resolved), "~/m");
        assert_eq!(home_to_tilde("/var/me/m", &resolved), "~/m");
        assert_eq!(
            home_to_tilde("/mnt/var/me/m", &resolved[..1]),
            "/mnt/var/me/m",
            "another folder that happens to end the same way"
        );
        assert_eq!(home_to_tilde("in '/var/me'", &resolved[..1]), "in '~'");
        let windows = [r"C:\Users\Al".to_string()];
        assert_eq!(
            home_to_tilde(r"\\?\C:\Users\Al\models", &windows),
            r"\\?\~\models"
        );
    }

    /// Sharing for a user whose home folder is `home` and whose name is
    /// `user`.
    fn sharing(home: &str, user: Option<&str>) -> Sharing {
        Sharing::new(
            vec![home.to_string()],
            Redactor::new(Some(Path::new(home)), user),
        )
    }

    #[test]
    fn identifiers_are_cleared_everywhere() {
        let mut report = json!({
            "gpus": [{"name": "GPU", "uuid": "GPU-1234", "luid": {"low": 1, "high": 2},
                      "bus_id": "0000:01:00.0",
                      "vulkan": {"device_uuid": "abcd", "pci_bus": "0000:01:00.0",
                                 "driver_name": "x"}}],
            "apple": {"registry_id": 4_294_968_000_u64},
            "ffmpeg": "/home/al/ffmpeg",
        });
        redact(&mut report, &sharing("/home/al", None));
        assert_eq!(report["gpus"][0]["uuid"], Value::Null);
        assert_eq!(report["gpus"][0]["luid"], Value::Null);
        assert_eq!(report["gpus"][0]["bus_id"], Value::Null);
        assert_eq!(report["gpus"][0]["vulkan"]["device_uuid"], Value::Null);
        assert_eq!(report["gpus"][0]["vulkan"]["pci_bus"], Value::Null);
        assert_eq!(report["gpus"][0]["vulkan"]["driver_name"], "x");
        assert_eq!(report["apple"]["registry_id"], Value::Null);
        assert_eq!(report["ffmpeg"], "~/ffmpeg");
    }

    /// The user name goes wherever it stands as a word, also where a path
    /// keeps it as its last name; so do the identifiers messages quote.
    #[test]
    fn the_user_name_and_quoted_identifiers_are_left_out() {
        let mut report = json!({
            "dirs": ["/data/alice", "/data/alice/models", "/home/alice/models"],
            "message": "GPU-2f1b7c8e-4d3a-4e2b-9c1d-0a1b2c3d4e5f at 0000:65:00.0 failed for alice",
            "name": "malice-x2",
        });
        redact(&mut report, &sharing("/home/alice", Some("alice")));
        assert_eq!(report["dirs"], json!(["…/<user>", "…/models", "~/models"]));
        assert_eq!(report["message"], "GPU-<uuid> at <pci> failed for <user>");
        assert_eq!(report["name"], "malice-x2", "only as a word");
    }

    #[test]
    fn paths_keep_only_their_last_name() {
        for (path, shared) in [
            ("/opt/homebrew/bin/ffmpeg", "…/ffmpeg"),
            ("~/Videos/models/x2.json", "~/…/x2.json"),
            ("~/.local/share/kinolift/models", "~/…/models"),
            ("/opt/models/", "…/models/"),
            (
                r"C:\Program Files (x86)\FFmpeg\bin\ffmpeg.exe",
                r"…\ffmpeg.exe",
            ),
            ("D:/tools/ffmpeg.exe", "…/ffmpeg.exe"),
            (r"\\nas\share\models\x2.json", r"…\x2.json"),
            (r"\\?\C:\Tools\ffmpeg.exe", r"…\ffmpeg.exe"),
            (r"\\?\UNC\nas\share\x2.json", r"…\x2.json"),
            (r"\\?\~\Videos\models", r"~\…\models"),
            ("/Volumes/Backup Disk/models", "…/models"),
        ] {
            assert_eq!(shorten_paths(path), shared, "{path}");
        }
    }

    #[test]
    fn paths_in_messages_are_found_and_the_rest_is_kept() {
        for (text, shared) in [
            (
                "cannot read /Volumes/Backup Disk/m/x2.json: denied",
                "cannot read …/x2.json: denied",
            ),
            ("searched /a/b, /c/d and /e", "searched …/b, …/d and /e"),
            ("renamed /a/b/c to /d/e/f", "renamed …/c to …/f"),
            ("(see /opt/x/ffmpeg)", "(see …/ffmpeg)"),
            ("'/opt/x/ffmpeg' failed", "'…/ffmpeg' failed"),
            ("KINOLIFT_MODELS=/srv/models/x", "KINOLIFT_MODELS=…/x"),
            ("in /opt/x/ffmpeg.\nNext", "in …/ffmpeg.\nNext"),
        ] {
            assert_eq!(shorten_paths(text), shared, "{text}");
        }
    }

    #[test]
    fn what_is_not_a_path_is_left_alone() {
        for text in [
            "https://github.com/x/y",
            "file:///x/y",
            "1/30",
            "N/A",
            "and/or",
            "a / b",
            "MB/s",
            "/s",
            "~/models",
            r"\\?\~\models",
            "~",
            "cannot read ~: denied",
            "8.1",
            "",
            "ünïcödé /",
        ] {
            assert_eq!(shorten_paths(text), text);
        }
    }

    /// The home folder goes first, so what is in it says so.
    #[test]
    fn a_redacted_path_in_the_home_folder_says_so() {
        let mut report = json!({
            "dirs": ["/home/al/my models", "/home/al/a/b/models", "/srv/models"],
        });
        redact(&mut report, &sharing("/home/al", None));
        assert_eq!(
            report["dirs"],
            json!(["~/my models", "~/…/models", "…/models"])
        );
    }
}
