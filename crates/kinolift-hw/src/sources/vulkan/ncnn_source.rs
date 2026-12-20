//! The probe's copy of ncnn's rules, checked against the ncnn source the
//! build uses: the Vulkan library search (`load_vulkan_driver` in
//! `src/simplevk.cpp`) and the device rules of `create_gpu_instance`
//! (`src/gpu.cpp`). When ncnn changes one of them, a test fails and says
//! what to review.
//!
//! The source is `third_party/ncnn/<NCNN_TAG>/src`, which
//! `tools/ncnn/build.sh` and `build.ps1` keep, with Kinolift's patches
//! applied, after building ncnn. Without
//! it the tests that need it pass with a note, unless
//! `KINOLIFT_REQUIRE_NCNN_SOURCE` is set. The checks of Kinolift's own files
//! run everywhere.
//!
//! The source is read as the compiler reads it for each target: comments
//! removed, `#if` and its kin followed with the target's predefined macros,
//! and layout ignored.

use super::{ICD_INTERFACE_VERSION, NCNN_MAX_GPU_COUNT, SearchNames};
use std::path::Path;

/// Set (to anything but nothing) to fail when the ncnn source is missing.
const REQUIRE_SOURCE: &str = "KINOLIFT_REQUIRE_NCNN_SOURCE";

/// A file of this repository, with Unix line ends.
fn repo_file(rel: &str) -> Option<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    std::fs::read_to_string(path)
        .ok()
        .map(|t| t.replace("\r\n", "\n"))
}

/// A file Kinolift keeps in the repository.
fn kinolift_file(rel: &str) -> String {
    repo_file(rel).unwrap_or_else(|| panic!("cannot read {rel}"))
}

/// `NCNN_TAG` in kinolift-ncnn-sys's build script: the ncnn release the
/// build uses.
fn ncnn_tag() -> String {
    kinolift_file("crates/kinolift-ncnn-sys/build.rs")
        .lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("const NCNN_TAG: &str = \"")?
                .strip_suffix("\";")
                .map(str::to_owned)
        })
        .expect("crates/kinolift-ncnn-sys/build.rs defines NCNN_TAG")
}

/// `src/<name>` of the ncnn source the build uses, or None when it is not
/// here.
fn ncnn_source(name: &str) -> Option<String> {
    let rel = format!("third_party/ncnn/{}/src/src/{name}", ncnn_tag());
    let text = repo_file(&rel);
    if text.is_none() {
        let required = std::env::var_os(REQUIRE_SOURCE).is_some_and(|v| !v.is_empty());
        assert!(!required, "cannot read {rel}, and {REQUIRE_SOURCE} is set");
        eprintln!("skipped: cannot read {rel} (tools/ncnn/build.sh fetches it)");
    }
    text
}

/// A target ncnn is built for: its predefined macros, and the names the
/// probe searches on it.
struct Target {
    triple: &'static str,
    macros: &'static [&'static str],
    names: SearchNames,
}

/// The ncnn options Kinolift's build turns on (see `build_uses_simplevk`).
const OPTIONS: [&str; 2] = ["NCNN_VULKAN", "NCNN_SIMPLEVK"];

const TARGETS: [Target; 7] = [
    Target {
        triple: "x86_64-unknown-linux-gnu",
        macros: &["__linux__", "__unix__", "__x86_64__", "__LP64__"],
        names: SearchNames::LINUX,
    },
    Target {
        triple: "aarch64-unknown-linux-gnu",
        macros: &["__linux__", "__unix__", "__aarch64__", "__LP64__"],
        names: SearchNames::LINUX,
    },
    Target {
        triple: "aarch64-apple-darwin",
        macros: &[
            "__APPLE__",
            "__MACH__",
            "__aarch64__",
            "__arm64__",
            "__LP64__",
        ],
        names: SearchNames::APPLE,
    },
    Target {
        triple: "x86_64-apple-darwin",
        macros: &["__APPLE__", "__MACH__", "__x86_64__", "__LP64__"],
        names: SearchNames::APPLE,
    },
    Target {
        triple: "x86_64-pc-windows-msvc",
        macros: &["_WIN32", "_WIN64", "_M_X64", "_M_AMD64"],
        names: SearchNames::WINDOWS,
    },
    Target {
        triple: "aarch64-pc-windows-msvc",
        macros: &["_WIN32", "_WIN64", "_M_ARM64"],
        names: SearchNames::WINDOWS,
    },
    Target {
        triple: "i686-pc-windows-msvc",
        macros: &["_WIN32", "_M_IX86"],
        names: SearchNames::WINDOWS,
    },
];

impl Target {
    fn defines(&self, name: &str) -> bool {
        OPTIONS.contains(&name) || self.macros.contains(&name)
    }
}

// ------------------------------------------------------------ reading C

/// `source` without comments (line breaks kept), as the compiler sees it
/// before preprocessing.
fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => {
                out.push(c);
                while let Some(d) = chars.next() {
                    out.push(d);
                    if d == '\\' {
                        out.extend(chars.next());
                    } else if d == c || d == '\n' {
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'/') => while chars.next_if(|d| *d != '\n').is_some() {},
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                out.push(' ');
                let mut star = false;
                for d in chars.by_ref() {
                    if d == '\n' {
                        out.push('\n');
                    }
                    if star && d == '/' {
                        break;
                    }
                    star = d == '*';
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// The code of `source` that `target` compiles: comments removed, `#if`,
/// `#ifdef`, `#ifndef`, `#elif`, `#else` and `#endif` followed, other
/// directives dropped.
fn preprocess(source: &str, target: &Target) -> String {
    struct Group {
        active: bool,
        taken: bool,
        outer: bool,
    }
    let source = strip_comments(&source.replace("\\\n", ""));
    let mut groups: Vec<Group> = Vec::new();
    let mut out = String::new();
    for line in source.lines() {
        let active = groups.last().is_none_or(|g| g.active);
        let Some(directive) = line.trim_start().strip_prefix('#') else {
            if active {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        };
        let directive = directive.trim();
        let word_end = directive
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(directive.len());
        let (word, rest) = directive.split_at(word_end);
        let rest = rest.trim();
        match word {
            "if" | "ifdef" | "ifndef" => {
                // A skipped group's conditions are not evaluated, as in C.
                let on = active
                    && match word {
                        "if" => eval(rest, target),
                        "ifdef" => target.defines(rest),
                        _ => !target.defines(rest),
                    };
                groups.push(Group {
                    active: on,
                    taken: on,
                    outer: active,
                });
            }
            "elif" => {
                let g = groups.last_mut().expect("#elif without #if");
                let on = g.outer && !g.taken && eval(rest, target);
                g.active = on;
                g.taken |= on;
            }
            "else" => {
                let g = groups.last_mut().expect("#else without #if");
                g.active = g.outer && !g.taken;
                g.taken = true;
            }
            "endif" => {
                groups.pop().expect("#endif without #if");
            }
            _ => {}
        }
    }
    assert!(groups.is_empty(), "#if without #endif");
    out
}

/// The value of an `#if` condition on `target`: macro names are 1 when
/// defined and 0 otherwise. Only `defined`, integers, macro names, `!`,
/// comparisons, `&&`, `||` and parentheses are read; anything else fails
/// the test rather than being guessed.
fn eval(expr: &str, target: &Target) -> bool {
    let tokens = c_tokens(expr);
    let mut p = Condition {
        tokens: &tokens,
        at: 0,
        target,
        expr,
    };
    let value = p.or();
    assert_eq!(p.at, tokens.len(), "cannot read `#if {expr}`");
    value != 0
}

fn c_tokens(expr: &str) -> Vec<String> {
    const PAIRS: [&str; 6] = ["&&", "||", "==", "!=", "<=", ">="];
    let b = expr.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let len = if c.is_ascii_whitespace() {
            i += 1;
            continue;
        } else if c.is_ascii_alphanumeric() || c == b'_' {
            b[i..]
                .iter()
                .take_while(|c| c.is_ascii_alphanumeric() || **c == b'_')
                .count()
        } else if PAIRS.iter().any(|p| b[i..].starts_with(p.as_bytes())) {
            2
        } else if b"()!<>".contains(&c) {
            1
        } else {
            panic!("cannot read `#if {expr}`");
        };
        out.push(expr[i..i + len].to_owned());
        i += len;
    }
    out
}

struct Condition<'a> {
    tokens: &'a [String],
    at: usize,
    target: &'a Target,
    expr: &'a str,
}

impl<'a> Condition<'a> {
    fn peek(&self) -> Option<&'a str> {
        let tokens: &'a [String] = self.tokens;
        tokens.get(self.at).map(String::as_str)
    }

    fn take(&mut self) -> &'a str {
        let t = self
            .peek()
            .unwrap_or_else(|| panic!("cannot read `#if {}`", self.expr));
        self.at += 1;
        t
    }

    fn expect(&mut self, token: &str) {
        let expr = self.expr;
        assert_eq!(self.take(), token, "cannot read `#if {expr}`");
    }

    fn or(&mut self) -> i64 {
        let mut v = self.and();
        while self.peek() == Some("||") {
            self.at += 1;
            let r = self.and();
            v = i64::from(v != 0 || r != 0);
        }
        v
    }

    fn and(&mut self) -> i64 {
        let mut v = self.equality();
        while self.peek() == Some("&&") {
            self.at += 1;
            let r = self.equality();
            v = i64::from(v != 0 && r != 0);
        }
        v
    }

    fn equality(&mut self) -> i64 {
        let mut v = self.relation();
        while let Some(op @ ("==" | "!=")) = self.peek() {
            self.at += 1;
            let r = self.relation();
            v = i64::from((v == r) == (op == "=="));
        }
        v
    }

    fn relation(&mut self) -> i64 {
        let mut v = self.unary();
        while let Some(op @ ("<" | ">" | "<=" | ">=")) = self.peek() {
            self.at += 1;
            let r = self.unary();
            v = i64::from(match op {
                "<" => v < r,
                ">" => v > r,
                "<=" => v <= r,
                _ => v >= r,
            });
        }
        v
    }

    fn unary(&mut self) -> i64 {
        if self.peek() == Some("!") {
            self.at += 1;
            return i64::from(self.unary() == 0);
        }
        self.primary()
    }

    fn primary(&mut self) -> i64 {
        let expr = self.expr;
        let t = self.take();
        if t == "(" {
            let v = self.or();
            self.expect(")");
            return v;
        }
        if t == "defined" {
            let paren = self.peek() == Some("(");
            if paren {
                self.at += 1;
            }
            let name = self.take();
            if paren {
                self.expect(")");
            }
            return i64::from(self.target.defines(name));
        }
        if t.starts_with(|c: char| c.is_ascii_digit()) {
            return t
                .trim_end_matches(['L', 'l', 'U', 'u'])
                .parse()
                .unwrap_or_else(|_| panic!("cannot read `#if {expr}`"));
        }
        assert!(
            t.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_'),
            "cannot read `#if {expr}`"
        );
        i64::from(self.target.defines(t))
    }
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// `code` with whitespace dropped, except one space between two word
/// characters, and literals kept as they are: the same code whatever its
/// layout, so that fragments can be found in it.
fn squash(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let (mut space, mut last) = (false, None);
    let mut chars = code.chars();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            space = true;
            continue;
        }
        if space && last.is_some_and(is_word) && is_word(c) {
            out.push(' ');
        }
        space = false;
        out.push(c);
        last = Some(c);
        if c == '"' || c == '\'' {
            while let Some(d) = chars.next() {
                out.push(d);
                if d == '\\' {
                    out.extend(chars.next());
                } else if d == c {
                    break;
                }
            }
            last = Some(c);
        }
    }
    out
}

/// The index of the bracket that closes the `{` or `(` at `open` in
/// squashed `code`, literals skipped.
fn closing(code: &str, open: usize) -> usize {
    let b = code.as_bytes();
    let (inc, dec) = match b[open] {
        b'{' => (b'{', b'}'),
        b'(' => (b'(', b')'),
        other => panic!("no bracket at {open}: {}", char::from(other)),
    };
    let mut depth = 0usize;
    let mut i = open;
    while i < b.len() {
        match b[i] {
            q @ (b'"' | b'\'') => {
                i += 1;
                while i < b.len() && b[i] != q {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
            c if c == inc => depth += 1,
            c if c == dec => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
        i += 1;
    }
    panic!("unbalanced brackets in the ncnn source")
}

/// The block, braces included, that follows `head` in squashed `code`.
fn block<'a>(code: &'a str, head: &str, what: &str) -> &'a str {
    let head = squash(head) + "{";
    let start = code
        .find(&head)
        .unwrap_or_else(|| panic!("{what}: `{head}` is gone from the ncnn source"))
        + head.len()
        - 1;
    &code[start..=closing(code, start)]
}

/// The body of the function defined as `signature` in squashed `code`.
fn function<'a>(code: &'a str, signature: &str) -> &'a str {
    block(code, signature, "a function the probe mirrors")
}

/// The C string literal that starts at `code[at..]`, unescaped, and the
/// index just past it.
fn literal_at(code: &str, at: usize) -> (String, usize) {
    let mut chars = code[at..].char_indices();
    assert_eq!(chars.next(), Some((0, '"')), "no string literal at {at}");
    let mut out = String::new();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return (out, at + i + 1),
            '\\' => match chars.next() {
                Some((_, 'n')) => out.push('\n'),
                Some((_, 't')) => out.push('\t'),
                Some((_, e @ ('\\' | '"' | '\''))) => out.push(e),
                other => panic!("escape {other:?} in a name"),
            },
            _ => out.push(c),
        }
    }
    panic!("unterminated string literal")
}

/// Every string literal in squashed `code`, in order.
fn literals(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(q) = code[i..].find('"') {
        let (literal, end) = literal_at(code, i + q);
        out.push(literal);
        i = end;
    }
    out
}

/// The string literal that follows `head` in squashed `code`.
fn literal_after(code: &str, head: &str, what: &str) -> String {
    let head = squash(head);
    let at = code
        .find(&head)
        .unwrap_or_else(|| panic!("{what}: `{head}` is gone from the ncnn source"));
    literal_at(code, at + head.len()).0
}

/// Checks that `fragments` occur in squashed `code` in this order.
fn in_order(code: &str, fragments: &[String], what: &str) {
    let mut at = 0;
    for f in fragments {
        let f = squash(f);
        let found = code[at..].find(&f).unwrap_or_else(|| {
            panic!("{what}: `{f}` is not where the probe expects it in the ncnn source")
        });
        at += found + f.len();
    }
}

/// How often the word `word` occurs in squashed `code`, outside literals.
fn count_word(code: &str, word: &str) -> usize {
    let code = blank_literals(code);
    code.match_indices(word)
        .filter(|(i, _)| {
            let before = code[..*i].chars().next_back();
            let after = code[i + word.len()..].chars().next();
            !before.is_some_and(is_word) && !after.is_some_and(is_word)
        })
        .count()
}

/// `code` with the contents of its literals removed.
fn blank_literals(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let mut chars = code.chars();
    while let Some(c) = chars.next() {
        out.push(c);
        if c == '"' || c == '\'' {
            while let Some(d) = chars.next() {
                if d == '\\' {
                    chars.next();
                } else if d == c {
                    out.push(c);
                    break;
                }
            }
        }
    }
    out
}

/// Squashed `code` without the statements of loops and switches, in which
/// `break` and `continue` do not leave the enclosing loop.
fn without_inner_loops(code: &str) -> String {
    let code = blank_literals(code);
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    while i < code.len() {
        let starts_word = !code[..i].chars().next_back().is_some_and(is_word);
        let keyword = ["for(", "while(", "switch(", "do{"]
            .into_iter()
            .find(|k| starts_word && code[i..].starts_with(k));
        let Some(keyword) = keyword else {
            let c = code[i..].chars().next().expect("in bounds");
            out.push(c);
            i += c.len_utf8();
            continue;
        };
        let mut j = i + keyword.len() - 1;
        if code.as_bytes()[j] == b'(' {
            j = closing(&code, j) + 1;
        }
        j = if code.as_bytes().get(j) == Some(&b'{') {
            closing(&code, j) + 1
        } else {
            j + code[j..].find(';').map_or(code.len() - j, |k| k + 1)
        };
        i = j;
    }
    out
}

// ----------------------------------------------------- simplevk.cpp

/// The names `load_vulkan_driver` searches on `target`, read from the
/// source, checked to be used the way the probe uses them, and compared
/// with the probe's.
fn names_in_source(simplevk: &str, shim: &str, target: &Target) {
    let code = squash(&preprocess(simplevk, target));
    let what = format!("ncnn's library search on {}", target.triple);
    let (system, open_fallback) = loader_names(&code, target, &what);
    let (well_known, last_resort) = search_steps(&code, target, &what);
    let well_known = if target.defines("_WIN32") {
        windows_well_known_never_load(&code, &well_known, &what);
        Vec::new()
    } else {
        well_known
    };
    if target.defines("__APPLE__") {
        apple_search_ends_at_the_shim(&code, shim, target, &what);
    }
    // Patch 0003: on Apple the loader and the well-known drivers are tried
    // only where a file exists (`loader_names` and `search_steps` check
    // how); elsewhere ncnn checks nothing before it opens a library.
    let present_only = target.defines("__APPLE__");
    if !present_only {
        assert_eq!(
            count_word(&code, "access"),
            0,
            "{what}: ncnn now checks that a library exists before it opens one; \
             review SearchNames::present_only"
        );
    }

    // `SearchNames` holds `&'static str`s: compare through owned strings.
    let owned = |names: &[&str]| names.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    let n = target.names;
    let probe = (
        owned(n.system),
        n.open_fallback.map(str::to_owned),
        owned(n.well_known),
        n.last_resort.map(str::to_owned),
        n.present_only,
    );
    assert_eq!(
        (system, open_fallback, well_known, last_resort, present_only),
        probe,
        "{what}: the source's names (left) differ from the probe's (right); \
         update SearchNames and the module docs"
    );
}

/// The function that opens one library on `target`.
fn loader_function(target: &Target) -> &'static str {
    if target.defines("_WIN32") {
        "load_vulkan_windows"
    } else {
        "load_vulkan_linux"
    }
}

/// The libraries that `target`'s loader opens when it is given none, in
/// order, and the one it opens next when the system loader fails to open;
/// and a check that it uses an ICD as the probe does.
fn loader_names(code: &str, target: &Target, what: &str) -> (Vec<String>, Option<String>) {
    let load = loader_function(target);
    let loader = function(code, &format!("static int {load}(const char* driver_path)"));
    let after_none = "const char* libpath = driver_path ? driver_path : ";
    let (system, open_fallback) = if target.defines("_WIN32") {
        let loads: usize = [
            "LoadLibrary",
            "LoadLibraryA",
            "LoadLibraryW",
            "LoadLibraryEx",
            "LoadLibraryExA",
            "LoadLibraryExW",
        ]
        .into_iter()
        .map(|call| count_word(loader, call))
        .sum();
        assert_eq!(
            loads, 1,
            "{what}: load_vulkan_windows opens another library when one fails; \
             add it to SearchNames::WINDOWS.open_fallback"
        );
        // Patch 0003: the path is UTF-8, opened by its UTF-16 name as the
        // probe opens it, never in the ANSI code page.
        assert_eq!(
            count_word(loader, "LoadLibraryW"),
            1,
            "{what}: load_vulkan_windows no longer opens libraries with LoadLibraryW; \
             a driver path outside the ANSI code page would not load as the probe loads it"
        );
        (vec![literal_after(loader, after_none, what)], None)
    } else if target.defines("__APPLE__") {
        // Patch 0003: without a driver, the loader at absolute paths only,
        // each tried if it exists; a named library is opened once.
        in_order(
            loader,
            &[
                "if (!driver_path) { const char* system_loader_path[] = {".into(),
                "for (int i = 0; i < system_loader_path_count; i++) { \
                 if (access(system_loader_path[i], F_OK) == 0 && \
                 load_vulkan_linux(system_loader_path[i]) == 0) return 0; } return -1; }"
                    .into(),
                "const char* libpath = driver_path; void* libvulkan = dlopen(libpath, ".into(),
            ],
            what,
        );
        assert_eq!(
            count_word(loader, "dlopen"),
            1,
            "{what}: load_vulkan_linux opens another library when one fails; \
             set SearchNames::APPLE.open_fallback"
        );
        let paths = block(loader, "const char* system_loader_path[] =", what);
        (literals(paths), None)
    } else {
        // Patch 0003: libvulkan.so.1 only after the system loader itself
        // fails to open, not after a named library.
        in_order(
            loader,
            &[
                after_none.into(),
                "void* libvulkan = dlopen(libpath, ".into(),
            ],
            what,
        );
        assert_eq!(
            count_word(loader, "dlopen"),
            2,
            "{what}: load_vulkan_linux opens more libraries than the probe's open fallback"
        );
        let system = literal_after(loader, after_none, what);
        let fallback = literal_after(
            loader,
            "if (!libvulkan && !driver_path) { libvulkan = dlopen(",
            what,
        );
        (vec![system], Some(fallback))
    };
    // vk_icdGetInstanceProcAddr first, negotiated at the version the probe
    // asks for; else vkGetInstanceProcAddr.
    in_order(
        loader,
        &[
            "\"vk_icdGetInstanceProcAddr\"".into(),
            "\"vk_icdNegotiateLoaderICDInterfaceVersion\"".into(),
            format!("uint32_t supported_version = {ICD_INTERFACE_VERSION};"),
            "\"vkGetInstanceProcAddr\"".into(),
        ],
        what,
    );
    (system, open_fallback)
}

/// The steps of `load_vulkan_driver` on `target`, checked to be the
/// probe's (`search_plan`), with the well-known list and the last resort's
/// name (none on Apple).
fn search_steps(code: &str, target: &Target, what: &str) -> (Vec<String>, Option<String>) {
    let load = loader_function(target);
    let search = function(code, "int load_vulkan_driver(const char* driver_path)");
    let mut steps: Vec<String> = [
        // Patch 0003: an empty name is none, and a caller's driver is the
        // only one tried.
        "if (driver_path != 0 && driver_path[0] == '\\0') driver_path = 0;",
        "const bool driver_path_from_caller = driver_path != 0;",
        "if (driver_path == 0) {",
        "driver_path_from_icd_env = get_driver_path_from_icd_env();",
        "if (!driver_path_from_icd_env.empty()) { driver_path = driver_path_from_icd_env.c_str(); }",
        "else { driver_path_from_ncnn_env = get_driver_path_from_ncnn_env();",
        "if (!driver_path_from_ncnn_env.empty()) { driver_path = driver_path_from_ncnn_env.c_str(); }",
    ]
    .map(str::to_owned)
    .to_vec();
    steps.extend([
        format!("ret = {load}(driver_path);"),
        "if (driver_path_from_caller) { return ret; }".into(),
        format!("if (driver_path != 0 && ret != 0) {{ ret = {load}(0); }}"),
        "if (ret != 0) { const char* well_known_path[] = {".into(),
        "for (int i = 0; i < well_known_path_count; i++) {".into(),
    ]);
    if target.defines("_WIN32") {
        steps.push(
            "std::string dllpath = search_file(\"%SystemRoot%\\\\System32\\\\DriverStore\\\\FileRepository\", \
             well_known_path[i]); if (dllpath.empty()) continue;"
                .into(),
        );
    }
    if target.defines("__APPLE__") {
        // Patch 0003: absolute paths, each tried if it exists.
        steps.push("if (access(well_known_path[i], F_OK) != 0) continue;".into());
    }
    steps.extend([
        format!("ret = {load}(well_known_path[i]); if (ret == 0) break;"),
        "} }".into(),
    ]);
    let last = format!("if (ret != 0) {{ ret = {load}(");
    let loads = if target.defines("__APPLE__") {
        // Patch 0003: no momoten, which dyld would look for in the current
        // directory.
        steps.push("if (ret != 0) { ret = load_vulkan_apple_moltenvk(); }".into());
        3
    } else {
        steps.push(last.clone());
        4
    };
    steps.push("return ret; }".into());
    in_order(search, &steps, &format!("{what} (review search_plan)"));
    assert_eq!(
        count_word(search, load),
        loads,
        "{what}: load_vulkan_driver loads in more places than the probe's steps; \
         review search_plan"
    );
    let well_known = literals(block(search, "const char* well_known_path[] =", what));
    let last_resort = (!target.defines("__APPLE__")).then(|| literal_after(search, &last, what));
    (well_known, last_resort)
}

/// ncnn's Windows well-known step loads nothing: it opens a driver only
/// after `FindFirstFileA` finds it under a `%SystemRoot%` path that nothing
/// expands.
fn windows_well_known_never_load(code: &str, names: &[String], what: &str) {
    assert!(!names.is_empty(), "{what}: the well-known list is empty");
    let search_file = function(
        code,
        "static std::string search_file(const std::string& dirpath, const std::string& needle)",
    );
    let stale = format!(
        "{what}: ncnn may now find drivers in the DriverStore; if so, restore \
         SearchNames::WINDOWS.well_known ({names:?}) and the module docs"
    );
    in_order(
        search_file,
        &["HANDLE handle = FindFirstFileA((dirpath + \"\\\\*\").c_str(), &file);".into()],
        &stale,
    );
    for expands in [
        "ExpandEnvironmentStrings",
        "ExpandEnvironmentStringsA",
        "ExpandEnvironmentStringsW",
        "GetSystemDirectory",
        "GetSystemDirectoryA",
        "GetWindowsDirectory",
        "GetWindowsDirectoryA",
        "SHGetKnownFolderPath",
    ] {
        assert_eq!(count_word(code, expands), 0, "{stale}");
    }
    assert!(!code.contains("getenv(\"SystemRoot\")"), "{stale}");
}

/// On Apple, ncnn's sixth step takes the static `vkGetInstanceProcAddr`
/// before `momoten`, and Kinolift's shim defines one (weak), so the search
/// ends there.
fn apple_search_ends_at_the_shim(code: &str, shim: &str, target: &Target, what: &str) {
    let stale = format!("{what}: ncnn may now reach momoten; set SearchNames::APPLE.last_resort");
    let moltenvk = function(code, "static int load_vulkan_apple_moltenvk()");
    let null_check = block(moltenvk, "if (::vkGetInstanceProcAddr == NULL)", &stale);
    assert_eq!(count_word(null_check, "return"), 1, "{stale}");
    assert_eq!(count_word(moltenvk, "return"), 2, "{stale}");
    assert!(moltenvk.ends_with("return 0;}"), "{stale}");
    let shim = squash(&preprocess(shim, target));
    in_order(
        &shim,
        &[
            "extern \"C\" __attribute__((weak)) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL \
           vkGetInstanceProcAddr(VkInstance instance, const char* name) {"
                .into(),
        ],
        &format!("{stale} (kl_shim.cpp no longer defines vkGetInstanceProcAddr)"),
    );
}

fn check_search(simplevk: &str, shim: &str) {
    for target in &TARGETS {
        names_in_source(simplevk, shim, target);
    }
}

fn check_environment(simplevk: &str) {
    let code = squash(&preprocess(simplevk, &TARGETS[0]));
    let what = "ncnn's driver from the environment (review search_plan and icd_env_driver)";
    // One manifest, VK_ICD_FILENAMES before VK_DRIVER_FILES, never split.
    let icd_env = function(&code, "static std::string get_driver_path_from_icd_env()");
    in_order(
        icd_env,
        &[
            "const char* icd_path = getenv(\"VK_ICD_FILENAMES\"); if (!icd_path) {".into(),
            "icd_path = getenv(\"VK_DRIVER_FILES\");".into(),
            "return get_driver_path_from_icd(icd_path); }".into(),
        ],
        what,
    );
    assert_eq!(count_word(icd_env, "getenv"), 2, "{what}");
    let ncnn_env = function(&code, "static std::string get_driver_path_from_ncnn_env()");
    in_order(ncnn_env, &["getenv(\"NCNN_VULKAN_DRIVER\")".into()], what);
    // The manifest, read as manifest_library_path and
    // resolve_manifest_library read it.
    let manifest = function(
        &code,
        "static std::string get_driver_path_from_icd(const char* icd_path)",
    );
    in_order(
        manifest,
        &[
            "char line[256];",
            "char* s = fgets(line, 256, fp);",
            "int nscan = sscanf(line, \" \\\"library_path\\\" : \\\"%255[^\\\"]\\\"\", path);",
            "if (nscan == 1) {",
            "if (path[0] == '.' || (path[0] != '/' && !strchr(path, ':') && (strchr(path, '/') || strchr(path, '\\\\')))) {",
            "size_t dirpos = icd_dir.find_last_of(\"/\\\\\");",
            "icd_dir = icd_dir.substr(0, dirpos + 1);",
            "icd_dir = \"./\";",
            "driver_path = icd_dir + path;",
            "driver_path = path;",
            "break;",
        ]
        .map(str::to_owned),
        "ncnn's ICD manifest parser (review manifest_library_path and resolve_manifest_library)",
    );
}

fn check_open_flags(simplevk: &str) {
    for target in TARGETS.iter().filter(|t| !t.defines("_WIN32")) {
        let code = squash(&preprocess(simplevk, target));
        let mut opens = 0;
        for (at, _) in code.match_indices("dlopen(") {
            let open = at + "dlopen".len();
            let args = &code[open + 1..closing(&code, open)];
            let flags = args.rsplit(',').next().unwrap_or_default();
            let mut flags: Vec<_> = flags.split('|').collect();
            flags.sort_unstable();
            assert_eq!(
                flags,
                ["RTLD_LOCAL", "RTLD_NOW"],
                "ncnn opens `{args}` on {}; open_os must use the same flags",
                target.triple
            );
            opens += 1;
        }
        // One on Apple (patch 0003 drops the retry there), two elsewhere.
        assert!(opens >= 1, "no dlopen on {}", target.triple);
    }
}

fn check_devices(gpu: &str) {
    let gpu = strip_comments(gpu);
    let max = gpu
        .lines()
        .find_map(|l| {
            let mut words = l.split_whitespace();
            (words.next() == Some("#define") && words.next() == Some("NCNN_MAX_GPU_COUNT"))
                .then(|| words.next())
                .flatten()
        })
        .expect("gpu.cpp defines NCNN_MAX_GPU_COUNT");
    assert_eq!(
        max.parse::<usize>().ok(),
        Some(NCNN_MAX_GPU_COUNT),
        "ncnn's device limit changed; update NCNN_MAX_GPU_COUNT"
    );

    let code = squash(&gpu);
    let create = function(&code, "int create_gpu_instance(const char* driver_path)");
    let what = "ncnn's device enumeration (review describe_all)";
    // From the device count on, no conditional compilation can change the
    // rules below.
    let from_count = &create[create
        .find(&squash("uint32_t physicalDeviceCount = 0;"))
        .unwrap_or_else(|| panic!("{what}: the device count is gone"))..];
    assert!(
        !from_count.contains('#'),
        "{what}: #if inside the device loop"
    );
    // More devices than the limit: the second call is short and returns
    // VK_INCOMPLETE, and ncnn fails to start.
    in_order(
        from_count,
        &[
            "if (physicalDeviceCount > NCNN_MAX_GPU_COUNT) physicalDeviceCount = NCNN_MAX_GPU_COUNT;".into(),
            "std::vector<VkPhysicalDevice> physicalDevices(physicalDeviceCount);".into(),
            "ret = vkEnumeratePhysicalDevices(g_instance, &physicalDeviceCount, physicalDevices.data());".into(),
        ],
        what,
    );
    let short = block(
        from_count,
        "physicalDevices.data()); if (ret != VK_SUCCESS)",
        what,
    );
    assert!(short.ends_with("return-1;}"), "{what}: {short}");

    // Every device is listed, in order, unless one fails to list its
    // extensions, which stops ncnn.
    let devices = block(
        from_count,
        "int gpu_info_index = 0; for (uint32_t i = 0; i < physicalDeviceCount; i++)",
        what,
    );
    let own = without_inner_loops(devices);
    for word in ["continue", "break", "goto"] {
        assert_eq!(
            count_word(&own, word),
            0,
            "{what}: `{word}` in the device loop"
        );
    }
    assert_eq!(
        count_word(&own, "return"),
        1,
        "{what}: a new exit from the device loop"
    );
    in_order(
        &own,
        &["int rqde = gpu_info.d->query_extensions(); if (rqde != 0) { return -1; }".into()],
        what,
    );
    assert!(
        own.ends_with("gpu_info_index++;}"),
        "{what}: the device index"
    );
    in_order(from_count, &["g_gpu_count = gpu_info_index;".into()], what);

    let extensions = function(&code, "int GpuInfoPrivate::query_extensions()");
    in_order(
        extensions,
        &[
            "VkResult ret = vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &deviceExtensionPropertyCount, NULL); if (ret != VK_SUCCESS) {",
            "return -1; }",
            "ret = vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &deviceExtensionPropertyCount, deviceExtensionProperties.data()); if (ret != VK_SUCCESS) {",
            "return -1; }",
        ]
        .map(str::to_owned),
        "ncnn's device extension query (review describe_all)",
    );
}

fn shim() -> String {
    kinolift_file("crates/kinolift-ncnn-sys/shim/kl_shim.cpp")
}

/// The probe follows ncnn as Kinolift's patch 0003 leaves it, and the build
/// refuses an ncnn without it (`kl_shim.cpp`): the source the checks read
/// must carry it too.
fn check_patched(gpu_h: &str) {
    assert!(
        gpu_h.lines().any(|l| l.split_whitespace().eq([
            "#define",
            "KINOLIFT_NCNN_PATCH_0003",
            "1"
        ])),
        "the ncnn source does not carry Kinolift's patch 0003 (tools/ncnn/patches), which the \
         probe's search follows: rebuild ncnn with tools/ncnn/build.sh, which fetches and \
         patches it"
    );
}

#[test]
fn search_names_match_simplevk() {
    if let Some(simplevk) = ncnn_source("simplevk.cpp") {
        check_patched(&ncnn_source("gpu.h").expect("gpu.h next to simplevk.cpp"));
        check_search(&simplevk, &shim());
    }
}

#[test]
fn driver_from_environment_matches_simplevk() {
    if let Some(simplevk) = ncnn_source("simplevk.cpp") {
        check_environment(&simplevk);
    }
}

#[test]
fn unix_libraries_open_as_the_probe_opens_them() {
    if let Some(simplevk) = ncnn_source("simplevk.cpp") {
        check_open_flags(&simplevk);
    }
}

#[test]
fn device_rules_match_gpu_cpp() {
    if let Some(gpu) = ncnn_source("gpu.cpp") {
        check_devices(&gpu);
    }
}

/// A source, a change to make in it (`from` becomes `to`), and the check
/// that must notice it.
type Change<'a> = (&'a str, &'a str, &'a str, &'a dyn Fn(&str));

/// Changes to `simplevk.cpp`'s library search, each a `from` and the `to`
/// it becomes, of the kind a new ncnn release (or a patch series without
/// Kinolift's patch 0003) could bring; [`check_search`] must notice each.
const SEARCH_CHANGES: [(&str, &str); 15] = [
    ("\"libVK_IMG.so\"", "\"libVK_IMG.so\", \"libvulkan_lvp.so\""),
    ("\"libmomoten.so\"", "\"libmomoten2.so\""),
    ("dllpath.empty()", "dllpath.empty() && 0"),
    ("FindFirstFileA((dirpath", "FindFirstFileA((expand(dirpath)"),
    ("ret = load_vulkan_apple_moltenvk();", "ret = -1;"),
    ("supported_version = 5", "supported_version = 6"),
    // Patch 0003 undone, one rule at a time.
    ("if (driver_path_from_caller)", "if (0)"),
    ("if (driver_path != 0 && driver_path[0] == '\\0')", "if (0)"),
    ("if (!libvulkan && !driver_path)", "if (!libvulkan)"),
    (
        "\"/opt/homebrew/lib/libMoltenVK.dylib\"",
        "\"libMoltenVK.dylib\"",
    ),
    (
        "\"/usr/local/lib/libvulkan.1.dylib\",",
        "\"/usr/local/lib/libvulkan.1.dylib\", \"libvulkan.dylib\",",
    ),
    (
        "libvulkan = LoadLibraryW(&wlibpath[0]);",
        "libvulkan = LoadLibraryW(&wlibpath[0]); if (!libvulkan) libvulkan = LoadLibraryA(libpath);",
    ),
    (
        "libvulkan = LoadLibraryW(&wlibpath[0]);",
        "libvulkan = LoadLibraryA(libpath);",
    ),
    ("if (access(well_known_path[i], F_OK) != 0)", "if (0)"),
    ("if (access(system_loader_path[i], F_OK) == 0 && ", "if ("),
];

/// Each check fails when ncnn changes what it checks: the source with one
/// change of the kind a new ncnn release could bring, and the check that
/// must notice it.
#[test]
fn checks_catch_changes_in_ncnn() {
    let (Some(simplevk), Some(gpu)) = (ncnn_source("simplevk.cpp"), ncnn_source("gpu.cpp")) else {
        return;
    };
    let shim = shim();
    let search = |s: &str| check_search(s, &shim);
    let others: [Change<'_>; 5] = [
        (
            &simplevk,
            "RTLD_LOCAL | RTLD_NOW",
            "RTLD_LOCAL | RTLD_LAZY",
            &check_open_flags,
        ),
        (
            &simplevk,
            "\"VK_ICD_FILENAMES\"",
            "\"VK_ICD_FILES\"",
            &check_environment,
        ),
        (
            &gpu,
            "#define NCNN_MAX_GPU_COUNT 32",
            "#define NCNN_MAX_GPU_COUNT 64",
            &check_devices,
        ),
        (
            &gpu,
            "gpu_info.d->query_properties();",
            "gpu_info.d->query_properties(); if (!gpu_info.d->physicalDevice) continue;",
            &check_devices,
        ),
        (
            &gpu,
            "if (physicalDeviceCount > NCNN_MAX_GPU_COUNT)",
            "if (0)",
            &check_devices,
        ),
    ];
    let searches = SEARCH_CHANGES
        .iter()
        .map(|&(from, to)| -> Change<'_> { (&simplevk, from, to, &search) });
    for (source, from, to, check) in searches.chain(others) {
        let changed = source.replacen(from, to, 1);
        assert_ne!(
            &changed, source,
            "`{from}` is gone from the ncnn source: update this case"
        );
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&changed)));
        assert!(caught.is_err(), "the checks miss `{from}` becoming `{to}`");
    }
}

/// The search above is simplevk's: the build must keep ncnn's own loader
/// (`NCNN_SIMPLEVK`), not link a system one.
#[test]
fn build_uses_simplevk() {
    for (script, quote) in [("tools/ncnn/build.sh", ""), ("tools/ncnn/build.ps1", "'")] {
        let text = kinolift_file(script);
        for option in OPTIONS {
            let flag = format!("{quote}-D{option}=ON{quote}");
            assert!(
                text.contains(&flag),
                "{script} no longer passes {flag}: the probe's search assumes it"
            );
        }
    }
}

/// The reader itself, on what ncnn's sources hold.
#[test]
fn reads_c_as_a_compiler_does() {
    let linux = &TARGETS[0];
    let windows = &TARGETS[4];
    let source = "\
#if NCNN_VULKAN && defined(__linux__) // comment
a /* b
#if 0 */ c
#elif defined _WIN32
d
#else
e
#endif
#if __ANDROID_API__ >= 26
f
#endif
#ifdef _M_X64
g
#endif
s = \"// not a comment\";
";
    assert_eq!(
        preprocess(source, linux),
        "a  \n c\ns = \"// not a comment\";\n"
    );
    assert_eq!(
        preprocess(source, windows),
        "d\ng\ns = \"// not a comment\";\n"
    );
    assert_eq!(
        squash("static  int f( const char* p )\n{ return - 1 ; }"),
        "static int f(const char*p){return-1;}"
    );
    assert_eq!(
        literals(&squash("x(\"a\\\\b\", \"c\\\"d\")")),
        ["a\\b", "c\"d"]
    );
    assert_eq!(
        without_inner_loops("{a;for(i;j;k){break;}while(x)continue;b;}"),
        "{a;b;}"
    );
    assert_eq!(count_word("return x; returns; \"return\"", "return"), 1);
}
