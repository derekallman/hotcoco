//! Mask and box geometry: RLE strings and counts, polygon rasterization
//! (`fr_poly`), box conversions, and oriented-box corners.
//!
//! Untrusted counts, dims, and coordinates must produce a clean `Err` or a
//! bounded result — never a debug panic, an integer overflow, or
//! plausible-looking garbage. Where a test's doc comment names a reference
//! implementation, its expected value came from that reference, not from
//! hotcoco.

#![allow(clippy::unwrap_used)]

use hotcoco::mask;
use hotcoco::types::Rle;

use crate::support::MALFORMED_COUNTS;

/// A LEB-style run with endless continuation bits used to grow the shift past
/// 63 and overflow `<<` (debug panic, masked shift in release).
#[test]
fn rle_from_string_unbounded_continuation_errors() {
    assert!(mask::rle_from_string(MALFORMED_COUNTS, 10, 10).is_err());
}

/// A decoded count above u32::MAX was truncated by `as u32` *before* the
/// total-vs-h*w validation, so 2^33 wrapped to 0 and "passed".
#[test]
fn rle_from_string_count_above_u32_max_errors() {
    // Groups (5 bits each, LSB first): six zero groups with continuation,
    // then value 8 => x = 8 << 30 = 2^33.
    let s = "PPPPPP8";
    let res = mask::rle_from_string(s, 10, 10);
    let err = res.unwrap_err().to_string();
    assert!(err.contains("u32::MAX"), "unexpected error: {err}");
}

/// A run list is held to the bound a compressed string is, with the same
/// message. The runs are summed in `u64`: `u32::MAX + 2` wraps to 1 in `u32`
/// and would pass. Runs that stop short pass, as `decode` reads the rest as
/// background.
#[test]
fn check_counts_bounds_a_run_list_like_a_string() {
    let runs = Rle {
        h: 2,
        w: 2,
        counts: vec![0, 100],
    };
    let as_string = mask::rle_from_string(&mask::rle_to_string(&runs), 2, 2);
    let as_list = mask::check_counts(&runs.counts, 2, 2);
    let message = as_list.unwrap_err().to_string();
    assert_eq!(message, as_string.unwrap_err().to_string());
    assert_eq!(message, "invalid RLE: total counts 100 exceed h*w=4");
    let wrapping = mask::check_counts(&[u32::MAX, 2], 2, 2).unwrap_err();
    assert_eq!(
        wrapping.to_string(),
        "invalid RLE: total counts 4294967297 exceed h*w=4"
    );
    for short_or_exact in [&[][..], &[0, 2], &[1, 2], &[0, 4], &[4]] {
        assert!(mask::check_counts(short_or_exact, 2, 2).is_ok());
    }
}

/// Still accepts everything a valid encoder produces.
#[test]
fn rle_string_roundtrip_still_works() {
    let rle = Rle {
        h: 100,
        w: 100,
        counts: vec![10, 20, 30, 40, 50, 60, 9790],
    };
    let s = mask::rle_to_string(&rle);
    let back = mask::rle_from_string(&s, 100, 100).unwrap();
    assert_eq!(back.counts, rle.counts);
}

// ── Zero-length runs ─────────────────────────────────────────────────────────

/// `to_bbox` computed `cc + c - 1` on a zero-length foreground run — an
/// underflow. Zero-length odd runs are legal in decoded RLE strings.
#[test]
fn to_bbox_zero_length_foreground_run() {
    let rle = Rle {
        h: 5,
        w: 5,
        counts: vec![5, 0, 20],
    };
    assert_eq!(mask::to_bbox(&rle), [0.0, 0.0, 0.0, 0.0]);

    // Zero run between real runs: bbox is that of the real foreground only.
    let rle2 = Rle {
        h: 5,
        w: 5,
        counts: vec![5, 0, 1, 3, 16],
    };
    // Foreground pixels: flat index 6..9 → column 1, rows 1..4.
    assert_eq!(mask::to_bbox(&rle2), [1.0, 1.0, 1.0, 3.0]);
}

// ── Dimension overflow (h * w computed in u32 with JSON-supplied dims) ───────

#[test]
fn huge_dims_error_instead_of_overflowing() {
    let h = 100_000;
    let w = 100_000; // h*w = 1e10 > u32::MAX
    assert!(mask::fr_poly(&[1.0, 1.0, 5.0, 1.0, 3.0, 4.0], h, w).is_err());
    assert!(mask::fr_polys(&[vec![1.0, 1.0, 5.0, 1.0, 3.0, 4.0]], h, w).is_err());
    assert!(mask::fr_bbox(&[1.0, 1.0, 2.0, 2.0], h, w).is_err());
    assert!(mask::encode(&[0u8; 16], h, w).is_err());
    let r = Rle {
        h,
        w,
        counts: vec![0],
    };
    assert!(mask::merge(&[r.clone(), r], false).is_err());
}

// ── Polygon coordinates far outside the image ────────────────────────────────

/// ±1e9 coordinates overflowed the rasterizer's i32 edge walk and reserved
/// multi-GB boundary buffers. They now clamp; the mask stays inside the image.
#[test]
fn fr_poly_extreme_coords_no_panic() {
    let poly = vec![1e9, 1e9, -1e9, 5.0, 3.0, -1e9];
    let rle = mask::fr_poly(&poly, 100, 100).unwrap();
    assert!(mask::area(&rle) <= 100 * 100);

    // Non-finite coordinates must not panic either.
    let weird = vec![f64::NAN, 2.0, f64::INFINITY, 5.0, 3.0, f64::NEG_INFINITY];
    let rle2 = mask::fr_poly(&weird, 100, 100).unwrap();
    assert!(mask::area(&rle2) <= 100 * 100);

    // A normal polygon still rasterizes identically to the reference value.
    let tri = vec![2.0, 2.0, 7.0, 2.0, 4.0, 7.0];
    let rle3 = mask::fr_poly(&tri, 10, 10).unwrap();
    assert_eq!(mask::area(&rle3), 12);
}

#[test]
fn fr_bbox_non_finite_coords_no_panic() {
    let rle = mask::fr_bbox(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0], 10, 10).unwrap();
    assert_eq!(mask::area(&rle), 0);
}

// ── encode / merge validation ────────────────────────────────────────────────

/// `encode` used to `assert_eq!` on the length — a panic on untrusted input
/// where the sibling `rle_from_string` returns `Err`.
#[test]
fn encode_length_mismatch_errors() {
    assert!(mask::encode(&[0u8; 5], 3, 4).is_err());
    assert!(mask::encode(&[0u8; 12], 3, 4).is_ok());
}

/// `merge` accepted RLEs with differing dims and stamped the first mask's dims
/// on the result.
#[test]
fn merge_mismatched_dims_errors() {
    let a = Rle {
        h: 3,
        w: 4,
        counts: vec![12],
    };
    let b = Rle {
        h: 4,
        w: 3,
        counts: vec![12],
    };
    let err = mask::merge(&[a.clone(), b], false).unwrap_err().to_string();
    assert!(err.contains("dimensions"), "unexpected error: {err}");
    assert!(mask::merge(&[a.clone(), a], false).is_ok());
}

// ── Rle::new is a real validated constructor now ─────────────────────────────

#[test]
fn rle_new_validates_in_release_builds_too() {
    assert!(Rle::new(3, 4, vec![6, 6]).is_ok());
    assert!(Rle::new(3, 4, vec![6, 7]).is_err());
}

// ── corners_to_obb length check ──────────────────────────────────────────────

#[test]
fn corners_to_obb_length_checked() {
    use hotcoco::geometry::corners_to_obb;
    assert!(corners_to_obb(&[0.0; 7]).is_err());
    assert!(corners_to_obb(&[0.0; 9]).is_err());
    let obb = corners_to_obb(&[0.0, 0.0, 4.0, 0.0, 4.0, 3.0, 0.0, 3.0]).unwrap();
    assert!((obb[2] - 4.0).abs() < 1e-9);
    assert!((obb[3] - 3.0).abs() < 1e-9);
}

// ── Polygons that extend far outside the image ──────────────────────────────

/// `fr_poly` used to clamp every upsampled vertex to one image-extent beyond
/// the image, which bends the edges of a polygon reaching further out than
/// that: `[0,0,300,100,0,100]` on 100×100 came out at area 7530 against the
/// reference's 8350. Expected strings are `pycocotools.mask.frPyObjects`
/// output (pycocotools 2.0.x). Every edge here has a slope whose reduced
/// denominator is odd, so no interpolated coordinate lands on `.5` and the
/// arm64-vs-x86 FMA difference in `interp` cannot change a pixel.
#[test]
fn fr_poly_far_out_of_image_matches_pycocotools() {
    let cases: [(&[f64], u32, u32, u64, &str); 5] = [
        (
            &[0.0, 0.0, 300.0, 100.0, 0.0, 100.0],
            100,
            100,
            8350,
            "0X61kL00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00001O00",
        ),
        (
            &[-500.0, -20.0, 50.0, 40.0, 600.0, 90.0, 20.0, 130.0],
            100,
            100,
            6026,
            "S1Q2S10000000000000001O00000000000000001O00000000000000001O00000000000000001O0000000000000000001O0000000000000000001O000000000000000000001O000000000000000000001O000000000000000000001O00000000000000000000",
        ),
        (
            &[0.0, -200.0, 60.0, 90.0, -100.0, 90.0],
            80,
            60,
            3973,
            "0`V31okL4L5K5K5K5K5K4L5K5K5K5K5K4L5K5K5Kb2",
        ),
        (
            &[20.0, -400.0, 80.0, 70.0, -30.0, 70.0],
            100,
            100,
            5289,
            "0V2n000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003M8H8H8H8H7I8H8H8H^l1",
        ),
        (
            &[5.0, 5.0, 95.0, -295.0, 95.0, 95.0],
            100,
            100,
            4452,
            "g?2o24O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1O1c?",
        ),
    ];
    for (poly, h, w, area, counts) in cases {
        let rle = mask::fr_poly(poly, h, w).unwrap();
        assert_eq!(mask::area(&rle), area, "area of {poly:?} on {h}x{w}");
        assert_eq!(
            mask::rle_to_string(&rle),
            counts,
            "counts of {poly:?} on {h}x{w}"
        );
    }
}

/// The cost bound survives without bending edges: a polygon whose boundary
/// walk would run to billions of points (1000 vertices alternating ±1e9)
/// returns promptly and stays in the image.
#[test]
fn fr_poly_absurd_many_vertex_polygon_stays_bounded() {
    let poly: Vec<f64> = (0..2000)
        .map(|i| if (i / 2 + i % 2) % 2 == 0 { 1e9 } else { -1e9 })
        .collect();
    let rle = mask::fr_poly(&poly, 100, 100).unwrap();
    assert!(mask::area(&rle) <= 100 * 100);
    assert_eq!(rle.counts.iter().map(|&c| c as u64).sum::<u64>(), 100 * 100);
}

/// A vertex at `x = 1e6` on a 640×480 image is a five-million-point edge in
/// maskApi.c. Walking it all cost ~80 MB and ~30 ms per call; the walk now
/// skips what cannot reach the image, so it is bounded by the image size.
/// Twenty calls must take a small fraction of what one full walk did. The
/// area is `pycocotools.mask.frPyObjects` output; `tests/test_mask_parity.py`
/// checks the counts on the same polygon.
#[test]
fn fr_poly_far_vertex_is_bounded_by_the_image() {
    let poly = [10.0, 10.0, 1e6, 200.0, 300.0, 400.0];
    let started = std::time::Instant::now();
    for _ in 0..20 {
        let rle = mask::fr_poly(&poly, 480, 640).unwrap();
        assert_eq!(mask::area(&rle), 189_125);
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(100),
        "20 calls took {elapsed:?}: the walk is not bounded by the image"
    );
}
