//! Numbers for people.

/// `1:02:03.4`, `2:03.4` or `3.4 s`.
pub fn duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "?".into();
    }
    // Finite and non-negative, so the conversion only drops the fraction.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite and non-negative, so the cast only drops the fraction"
    )]
    let all_tenths = (seconds * 10.0).floor() as u64;
    let (whole, tenths) = (all_tenths / 10, all_tenths % 10);
    let (h, m, s) = (whole / 3600, (whole / 60) % 60, whole % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else if m > 0 {
        format!("{m}:{s:02}.{tenths}")
    } else {
        format!("{s}.{tenths} s")
    }
}

/// `1.2 GB`, `340 MB`, `12 kB` (decimal units, as file managers show).
pub fn size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    #[allow(
        clippy::cast_precision_loss,
        reason = "shown to three significant figures; any byte count below 9 PB is exact in f64"
    )]
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit < UNITS.len() - 1 {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else if value < 10.0 {
        format!("{value:.1} {}", UNITS[unit])
    } else {
        format!("{value:.0} {}", UNITS[unit])
    }
}

/// `256 GB`, `8 GB`, `1.5 GB` for memory, which comes in binary units
/// (shown with the familiar names, as operating systems do).
pub fn memory(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    #[allow(
        clippy::cast_precision_loss,
        reason = "shown to one decimal; any byte count below 9 PB is exact in f64"
    )]
    let gib = bytes as f64 / GIB;
    if gib >= 10.0 || (gib - gib.round()).abs() < 0.05 {
        format!("{gib:.0} GB")
    } else if gib >= 1.0 {
        format!("{gib:.1} GB")
    } else {
        format!("{:.0} MB", gib * 1024.0)
    }
}

/// `29.97`, `25`, `23.976`.
pub fn rate(fps: f64) -> String {
    let rounded = (fps * 1000.0).round() / 1000.0;
    let text = format!("{rounded:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// `54,000`: digits grouped in threes.
pub fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `1 frame`, `60 frames`, `1,200 frames`.
pub fn plural(n: u64, one: &str, many: &str) -> String {
    format!("{} {}", count(n), if n == 1 { one } else { many })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(duration(3.42), "3.4 s");
        assert_eq!(duration(123.4), "2:03.4");
        assert_eq!(duration(3723.0), "1:02:03");
        assert_eq!(size(999), "999 B");
        assert_eq!(size(1_234_567), "1.2 MB");
        assert_eq!(size(45_000_000_000), "45 GB");
        assert_eq!(memory(256 << 30), "256 GB");
        assert_eq!(memory(8 << 30), "8 GB");
        assert_eq!(memory(3 << 29), "1.5 GB");
        assert_eq!(memory(512 << 20), "512 MB");
        assert_eq!(rate(30000.0 / 1001.0), "29.97");
        assert_eq!(rate(25.0), "25");
        assert_eq!(rate(24000.0 / 1001.0), "23.976");
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(54_000), "54,000");
        assert_eq!(count(1_234_567), "1,234,567");
        assert_eq!(plural(1, "frame", "frames"), "1 frame");
        assert_eq!(plural(1200, "frame", "frames"), "1,200 frames");
    }
}
