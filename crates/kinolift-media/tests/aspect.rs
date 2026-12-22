//! Broadcast recordings that switch between a 4:3 programme and a 16:9
//! film change their pixel aspect ratio part-way through. One output can
//! only have one, so such a source is refused before rendering, with where
//! it changes, instead of half of it being squeezed.

mod common;

use kinolift_media::decode::{check_constant_aspect, scan_aspect_changes};
use kinolift_media::{MediaError, Rational, probe};

#[test]
fn an_aspect_ratio_change_is_refused_with_where_it_happens() {
    let tools = common::tools();
    let dir = tempfile::tempdir().unwrap();
    let mut codecs: Vec<(&str, &[&str])> = vec![(
        "mpeg2",
        &["-c:v", "mpeg2video", "-g", "12", "-q:v", "4"][..],
    )];
    if tools.has_encoder("libx264") {
        codecs.push((
            "h264",
            &["-c:v", "libx264", "-g", "25", "-preset", "ultrafast"][..],
        ));
    }
    for (label, codec_args) in codecs {
        let narrow = common::sar_part(dir.path(), &format!("{label}-a.ts"), codec_args, "16/15");
        let wide = common::sar_part(dir.path(), &format!("{label}-b.ts"), codec_args, "64/45");
        let src = common::concat_ts(
            dir.path(),
            &format!("{label}.ts"),
            &[narrow.clone(), wide, narrow.clone()],
        );
        let card = probe(tools, &src).unwrap();

        let changes = scan_aspect_changes(tools, &card, None).unwrap();
        let ratios: Vec<(Rational, Rational)> = changes.iter().map(|c| (c.from, c.to)).collect();
        let (pal43, pal169) = (Rational::new(16, 15), Rational::new(64, 45));
        assert_eq!(ratios, [(pal43, pal169), (pal169, pal43)], "{label}");

        let err = check_constant_aspect(tools, &card, None).unwrap_err();
        assert_eq!(err.code(), "stream_format_changes", "{label}: {err}");
        let MediaError::StreamFormatChanges { at_s, detail } = &err else {
            unreachable!()
        };
        assert!((at_s - 2.0).abs() < 0.05, "{label}: at {at_s} s");
        assert!(
            detail.contains("16:15 to 64:45") && detail.contains("once more"),
            "{label}: {detail}"
        );
        // The advice of every change of the picture's shape.
        assert!(
            err.hint()
                .is_some_and(|h| h.contains("where the picture changes")),
            "{label}: {:?}",
            err.hint()
        );

        // The same video without the change passes.
        let card = probe(tools, &narrow).unwrap();
        check_constant_aspect(tools, &card, None).unwrap();
    }
}
