//! Apple Silicon chip names.
//!
//! Metal reports `"Apple M3 Ultra"`; `MTLArchitecture.name` (macOS 14+)
//! reports `"applegpu_g15d"`, where the `gNN` number is the GPU generation
//! (g13 = M1, g14 = M2, g15 = M3, g16 = M4, g17 = M5) followed by a die
//! letter, which is not interpreted here.

use crate::report::AppleVariant;

/// Chip parsed from a Metal device name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppleChip {
    /// Name without the `"Apple "` prefix (`"M3 Ultra"`).
    pub chip: String,
    /// M-series generation.
    pub generation: Option<u32>,
    /// Variant.
    pub variant: AppleVariant,
}

/// Parse `"Apple M3 Ultra"`, `"Apple M1"`, `"Apple M4 Pro"`.
/// Returns `None` for anything that is not an `Apple M…` name (Intel and
/// AMD GPUs in Intel Macs, A-series iPads).
pub fn parse_chip(name: &str) -> Option<AppleChip> {
    let rest = name.trim().strip_prefix("Apple ")?.trim();
    let mut words = rest.split_whitespace();
    let model = words.next()?;
    let digits = model.strip_prefix('M')?;
    let generation = digits.parse::<u32>().ok();
    generation?;
    let variant = match words.next() {
        None => AppleVariant::Base,
        Some("Pro") => AppleVariant::Pro,
        Some("Max") => AppleVariant::Max,
        Some("Ultra") => AppleVariant::Ultra,
        Some(_) => AppleVariant::Other,
    };
    Some(AppleChip {
        chip: rest.to_owned(),
        generation,
        variant,
    })
}

/// GPU generation from a Metal architecture name: `"applegpu_g15d"` → 3
/// (M3). Generation N of the M series is `g(12 + N)`.
pub fn generation_from_architecture(arch: &str) -> Option<u32> {
    let rest = arch.trim().strip_prefix("applegpu_g")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let g: u32 = digits.parse().ok()?;
    g.checked_sub(12).filter(|n| *n >= 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chips() {
        let c = parse_chip("Apple M3 Ultra").unwrap();
        assert_eq!(c.chip, "M3 Ultra");
        assert_eq!(c.generation, Some(3));
        assert_eq!(c.variant, AppleVariant::Ultra);
        assert_eq!(parse_chip("Apple M1").unwrap().variant, AppleVariant::Base);
        assert_eq!(
            parse_chip("Apple M4 Pro").unwrap().variant,
            AppleVariant::Pro
        );
        assert!(parse_chip("AMD Radeon Pro 5500M").is_none());
        assert!(parse_chip("Intel(R) UHD Graphics 630").is_none());
        assert!(parse_chip("Apple Mx").is_none());
    }

    #[test]
    fn architectures() {
        assert_eq!(generation_from_architecture("applegpu_g15d"), Some(3));
        assert_eq!(generation_from_architecture("applegpu_g13g"), Some(1));
        assert_eq!(generation_from_architecture("applegpu_g17s"), Some(5));
        assert_eq!(generation_from_architecture("gfx1100"), None);
    }
}
