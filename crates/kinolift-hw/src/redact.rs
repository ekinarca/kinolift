//! A shareable form of the [`HardwareReport`], for bug reports and
//! `kinolift doctor --json --redact`.
//!
//! [`HardwareReport::redacted`] keeps everything a recommendation or a
//! support question needs (GPU models, PCI vendor, device and subsystem
//! ids, drivers, memory, capabilities) and removes what identifies one
//! machine or one person:
//!
//! - hardware identifiers: GPU and Vulkan device UUIDs (NVIDIA's are
//!   burned into the GPU), PCI bus addresses, Windows adapter LUIDs and
//!   `IORegistry` entry ids;
//! - the home directory in paths and messages, which becomes `~`, and the
//!   user name wherever it stands as a word (a path outside the home
//!   directory, a host name), which becomes `<user>`;
//! - UUIDs and PCI addresses that messages quote (an `nvidia-smi` line, a
//!   sysfs path), which become `<uuid>` and `<pci>`.
//!
//! Other paths stay: which Vulkan library was loaded, and from where, is
//! what a support question about the fast tier needs. GPU names are kept
//! as the driver reports them.
//!
//! The result says `redacted: true`, so a reader can tell a removed
//! identifier from one the probe never found, and it yields the same
//! recommendation as the original. [`Redactor`] is public so that callers
//! can pass their own paths and messages (tool locations, model folders)
//! through the same rules.

use crate::report::{HardwareReport, VulkanDevice};
use std::path::{Path, PathBuf};

/// Rewrites text so that it names neither the user nor a piece of hardware.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Redactor {
    /// Spellings of the home directory, longest first.
    homes: Vec<String>,
    /// Names of the user, removed wherever they stand as a word.
    users: Vec<String>,
    ignore_case: bool,
}

/// User names shorter than this are only removed as part of the home
/// directory: as words they would match too much.
const MIN_USER_LEN: usize = 3;

impl Redactor {
    /// For the user running this process: the home directory from `HOME`
    /// (`USERPROFILE` on Windows) and the user names in `USER`, `LOGNAME`
    /// and `SUDO_USER` (`USERNAME`). The home directory is also matched with
    /// symbolic links resolved.
    pub fn for_current_user() -> Self {
        let (home_var, user_vars): (&str, &[&str]) = if cfg!(windows) {
            ("USERPROFILE", &["USERNAME"])
        } else {
            ("HOME", &["USER", "LOGNAME", "SUDO_USER"])
        };
        let home = std::env::var_os(home_var).map(PathBuf::from);
        let mut r = Self::new(home.as_deref(), None);
        for var in user_vars {
            if let Ok(user) = std::env::var(var) {
                r.add_user(&user);
            }
        }
        if let Some(real) = home.and_then(|h| std::fs::canonicalize(h).ok()) {
            // Windows returns a verbatim path (`\\?\C:\...`); messages
            // carry the plain form. It differs from the variable when that
            // names the folder through a link or a short 8.3 name
            // (`C:\Users\RUNNER~1`).
            r.add_home(&plain_windows(&real.to_string_lossy()));
        }
        r
    }

    /// For a given home directory and user name, either of which may be
    /// unknown. The last component of the home directory counts as a user
    /// name too. User names shorter than three characters are only removed
    /// as part of the home directory. Windows paths (`C:\Users\...`) match
    /// regardless of case and with either separator.
    pub fn new(home: Option<&Path>, user: Option<&str>) -> Self {
        let mut r = Self::default();
        if let Some(home) = home {
            r.add_home(&home.to_string_lossy());
        }
        if let Some(user) = user {
            r.add_user(user);
        }
        r
    }

    fn add_home(&mut self, home: &str) {
        let home = home.trim_end_matches(['/', '\\']);
        if home.len() <= 1 {
            return;
        }
        if is_windows_path(home) {
            self.ignore_case = true;
            self.push_home(home.replace('\\', "/"));
        }
        self.push_home(home.to_owned());
        if let Some(last) = home.rsplit(['/', '\\']).next() {
            self.add_user(last);
        }
    }

    fn push_home(&mut self, home: String) {
        if !self.homes.contains(&home) {
            self.homes.push(home);
            // A longer spelling first, so that a shorter one never leaves
            // the rest of it behind.
            self.homes.sort_by_key(|h| std::cmp::Reverse(h.len()));
        }
    }

    fn add_user(&mut self, user: &str) {
        let user = user.trim();
        if user.chars().count() >= MIN_USER_LEN && !self.users.iter().any(|u| u == user) {
            self.users.push(user.to_owned());
        }
    }

    /// `text` with the home directory, the user name, UUIDs and PCI
    /// addresses replaced.
    pub fn text(&self, text: &str) -> String {
        let ignore_case = self.ignore_case || cfg!(windows);
        let mut s = text.to_owned();
        for home in &self.homes {
            s = replace_word(&s, home, "~", ignore_case, is_name_char);
        }
        for user in &self.users {
            s = replace_word(&s, user, "<user>", ignore_case, char::is_alphanumeric);
        }
        scrub_identifiers(&s)
    }

    /// A path, redacted like [`Self::text`].
    pub fn path(&self, path: &Path) -> String {
        self.text(&path.to_string_lossy())
    }
}

impl HardwareReport {
    /// A copy that is safe to share; see the [`crate::redact`] module. Paths
    /// are redacted for the user running this process.
    #[must_use]
    pub fn redacted(&self) -> Self {
        self.redacted_with(&Redactor::for_current_user())
    }

    /// [`Self::redacted`] with the given [`Redactor`].
    #[must_use]
    pub fn redacted_with(&self, r: &Redactor) -> Self {
        let mut out = self.clone();
        for g in &mut out.gpus {
            g.uuid = None;
            g.luid = None;
            g.bus_id = None;
            if let Some(a) = g.apple.as_mut() {
                a.registry_id = None;
            }
            for v in g.vulkan.iter_mut().chain(&mut g.vulkan_alternates) {
                redact_vulkan(v, r);
            }
        }
        out.os.kernel = out.os.kernel.as_deref().map(|k| r.text(k));
        for w in &mut out.warnings {
            w.message = r.text(&w.message);
        }
        if let Some(l) = out.vulkan_library.as_mut() {
            l.path = r.text(&l.path);
        }
        out.redacted = true;
        out
    }
}

fn redact_vulkan(v: &mut VulkanDevice, r: &Redactor) {
    v.device_uuid = None;
    v.luid = None;
    v.pci_bus = None;
    v.driver_name = v.driver_name.as_deref().map(|s| r.text(s));
    v.driver_info = v.driver_info.as_deref().map(|s| r.text(s));
}

fn is_windows_path(p: &str) -> bool {
    let b = p.as_bytes();
    p.contains('\\') || (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':')
}

/// Part of a file name: a home directory followed by one of these is a
/// different directory.
fn is_name_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '.' | '_' | '-')
}

/// `text` with every occurrence of `word` that `part_of_word` characters do
/// not extend replaced by `with`. Placeholders (`<user>`) are left alone, so
/// redacting twice changes nothing.
fn replace_word(
    text: &str,
    word: &str,
    with: &str,
    ignore_case: bool,
    part_of_word: fn(char) -> bool,
) -> String {
    let fold = |s: &str| {
        if ignore_case {
            s.to_ascii_lowercase()
        } else {
            s.to_owned()
        }
    };
    // ASCII case folding keeps byte offsets, so matches in `hay` are
    // matches in `text`.
    let hay = fold(text);
    let needle = fold(word);
    if needle.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut from = 0;
    while let Some(found) = hay[from..].find(&needle) {
        let start = from + found;
        let end = start + needle.len();
        let before = text[..start].chars().next_back();
        let after = text[end..].chars().next();
        let bounded = !before.is_some_and(part_of_word) && !after.is_some_and(part_of_word);
        let placeholder = before == Some('<') && after == Some('>');
        if bounded && !placeholder {
            out.push_str(&text[copied..start]);
            out.push_str(with);
            copied = end;
            from = end;
        } else {
            from = start + needle.chars().next().map_or(1, char::len_utf8);
        }
    }
    out.push_str(&text[copied..]);
    out
}

fn hex_run(b: &[u8], i: usize, max: usize) -> usize {
    b.get(i..)
        .unwrap_or_default()
        .iter()
        .take(max)
        .take_while(|c| c.is_ascii_hexdigit())
        .count()
}

/// The length of a UUID (`8-4-4-4-12` hex digits) at `i`.
pub(crate) fn uuid_at(b: &[u8], i: usize) -> Option<usize> {
    let mut at = i;
    for (n, len) in [8, 4, 4, 4, 12].into_iter().enumerate() {
        if n > 0 {
            if b.get(at) != Some(&b'-') {
                return None;
            }
            at += 1;
        }
        if hex_run(b, at, len + 1) != len {
            return None;
        }
        at += len;
    }
    Some(at - i)
}

/// The length of a PCI address at `i`: `[domain:]bus:device.function`, the
/// domain 4 to 8 hex digits (`nvidia-smi` prints 8).
fn pci_at(b: &[u8], i: usize) -> Option<usize> {
    let tail = |at: usize| -> Option<usize> {
        // bus:device.function
        (hex_run(b, at, 3) == 2
            && b.get(at + 2) == Some(&b':')
            && hex_run(b, at + 3, 3) == 2
            && b.get(at + 5) == Some(&b'.')
            && hex_run(b, at + 6, 2) == 1)
            .then_some(at + 7 - i)
    };
    let domain = hex_run(b, i, 9);
    if (4..=8).contains(&domain) && b.get(i + domain) == Some(&b':') {
        return tail(i + domain + 1);
    }
    tail(i)
}

/// `s` with UUIDs and PCI addresses replaced by `<uuid>` and `<pci>`.
fn scrub_identifiers(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let (mut i, mut copied) = (0, 0);
    while i < b.len() {
        let starts_token = i == 0 || !b[i - 1].is_ascii_alphanumeric();
        if starts_token {
            let ends_token = |n: usize| b.get(i + n).is_none_or(|c| !c.is_ascii_alphanumeric());
            let found = uuid_at(b, i)
                .filter(|n| ends_token(*n))
                .map(|n| (n, "<uuid>"))
                .or_else(|| {
                    pci_at(b, i)
                        .filter(|n| ends_token(*n))
                        .map(|n| (n, "<pci>"))
                });
            if let Some((n, with)) = found {
                // Both patterns are ASCII, so `i` and `i + n` are character
                // boundaries.
                out.push_str(&s[copied..i]);
                out.push_str(with);
                i += n;
                copied = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[copied..]);
    out
}

/// `path` without the verbatim prefix of a Windows drive or network path
/// (`\\?\C:\dir` → `C:\dir`, `\\?\UNC\server\share` → `\\server\share`),
/// the form messages carry; other paths as they are.
fn plain_windows(path: &str) -> String {
    if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{unc}");
    }
    match path.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => rest.to_string(),
        _ => path.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_windows_paths_are_matched_in_their_plain_form() {
        assert_eq!(
            plain_windows(r"\\?\C:\Users\runneradmin"),
            r"C:\Users\runneradmin"
        );
        assert_eq!(
            plain_windows(r"\\?\UNC\server\home\me"),
            r"\\server\home\me"
        );
        assert_eq!(plain_windows(r"C:\Users\jdoe"), r"C:\Users\jdoe");
        assert_eq!(plain_windows("/home/jdoe"), "/home/jdoe");
        assert_eq!(
            plain_windows(r"\\?\Volume{0b1c2d3e}\me"),
            r"\\?\Volume{0b1c2d3e}\me"
        );
    }

    #[test]
    fn home_and_user_are_replaced() {
        let r = Redactor::new(Some(Path::new("/Users/alice/")), None);
        assert_eq!(
            r.text("explicit Vulkan loader /Users/alice/kl/libMoltenVK.dylib could not be loaded"),
            "explicit Vulkan loader ~/kl/libMoltenVK.dylib could not be loaded"
        );
        // A longer name is another directory; the user name in it still goes.
        assert_eq!(r.text("/Users/alice2/x"), "/Users/alice2/x");
        assert_eq!(r.text("/Users/alice.old/x"), "/Users/<user>.old/x");
        // The user name as a word, outside the home directory.
        assert_eq!(
            r.text("/System/Volumes/Data/Users/alice/x on alice-mbp.local, malice"),
            "/System/Volumes/Data/Users/<user>/x on <user>-mbp.local, malice"
        );
        // Both the login name and the home directory's last component.
        let r = Redactor::new(Some(Path::new("/home/bob")), Some("robert"));
        assert_eq!(
            r.text("/home/bob/a /mnt/robert/b /srv/bob/c"),
            "~/a /mnt/<user>/b /srv/<user>/c"
        );
        // Short user names are only removed with the home directory.
        let r = Redactor::new(Some(Path::new("/home/al")), None);
        assert_eq!(r.text("/home/al/x al"), "~/x al");
        // Windows paths ignore case and take either separator.
        let r = Redactor::new(Some(Path::new("C:\\Users\\Alice")), None);
        assert_eq!(
            r.text("LoadLibrary c:\\users\\alice\\AppData\\vk.dll: 126"),
            "LoadLibrary ~\\AppData\\vk.dll: 126"
        );
        assert_eq!(r.text("C:/Users/Alice/vk.dll"), "~/vk.dll");
        // No home known: nothing but identifiers changes.
        assert_eq!(Redactor::new(None, None).text("/home/x"), "/home/x");
    }

    #[test]
    fn redacting_twice_changes_nothing() {
        // Even for a user whose name is one of the placeholders.
        let r = Redactor::new(Some(Path::new("/home/user")), Some("uuid"));
        let once =
            r.text("/home/user/x user uuid GPU-a3f1c2d4-1b2c-4d5e-8f90-123456789abc 01:00.0");
        assert_eq!(once, "~/x <user> <user> GPU-<uuid> <pci>");
        assert_eq!(r.text(&once), once);
    }

    #[test]
    fn identifiers_in_messages_are_replaced() {
        let r = Redactor::default();
        assert_eq!(
            r.text("unparsed nvidia-smi line: \"0, GPU-a3f1c2d4-1b2c-4d5e-8f90-123456789abc, 00000000:01:00.0\""),
            "unparsed nvidia-smi line: \"0, GPU-<uuid>, <pci>\""
        );
        assert_eq!(
            r.text("/sys/bus/pci/devices/0000:03:00.0/mem_info_vram_total: denied"),
            "/sys/bus/pci/devices/<pci>/mem_info_vram_total: denied"
        );
        assert_eq!(r.text("bus 01:00.1 and 8086E20B"), "bus <pci> and 8086E20B");
        // Not identifiers: versions, ids, longer hex runs.
        for keep in [
            "580.95.05",
            "10de:2684",
            "a3f1c2d4-1b2c-4d5e-8f90-123456789abcd",
            "Vulkan 1.3.278",
        ] {
            assert_eq!(r.text(keep), keep);
        }
        // Non-ASCII text around a match survives.
        assert_eq!(r.text("é 01:00.0 ü"), "é <pci> ü");
    }
}
