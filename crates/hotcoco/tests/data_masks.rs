//! The gate for [`Masks`]: a batch is checked once when it is made, and what
//! it then gives back as runs, pixels, areas, and boxes is what the `mask`
//! codecs give for each mask on its own.

use std::borrow::Cow;

use hotcoco::data::masks::Masks;
use hotcoco::error::{Error, Result};
use hotcoco::mask;
use hotcoco::types::{Rle, Segmentation};

/// The message of the `InvalidInput` that `result` must be.
fn invalid_input<T>(result: Result<T>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        Err(other) => panic!("expected InvalidInput, got {other:?}"),
        Ok(_) => panic!("expected InvalidInput, got Ok"),
    }
}

/// `n` row-major `h × w` masks back to back, about a third foreground, the
/// same bytes for the same `seed`.
fn random_rows(n: usize, h: u32, w: u32, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n * h as usize * w as usize)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            u8::from(state % 3 == 0)
        })
        .collect()
}

/// One row-major `h × w` mask rewritten column-major, as `mask::encode` takes it.
fn column_major(rows: &[u8], h: u32, w: u32) -> Vec<u8> {
    let (h, w) = (h as usize, w as usize);
    let mut columns = vec![0u8; h * w];
    for y in 0..h {
        for x in 0..w {
            columns[x * h + y] = rows[y * w + x];
        }
    }
    columns
}

const SHAPES: &[(u32, u32)] = &[
    (1, 1),
    (1, 7),
    (7, 1),
    (3, 5),
    (5, 3),
    (8, 8),
    (9, 17),
    (33, 20),
];

#[test]
fn rows_round_trip_through_a_batch() -> Result<()> {
    for &(h, w) in SHAPES {
        let hw = h as usize * w as usize;
        for n in [0, 1, 4] {
            let mut stack = random_rows(n, h, w, u64::from(h * 100 + w));
            if n == 4 {
                // An all-background and an all-foreground mask among the others.
                stack[hw..2 * hw].fill(0);
                stack[2 * hw..3 * hw].fill(1);
            }
            let masks = Masks::from_rows(&stack, n, h, w)?;
            assert_eq!(masks.len(), n);
            assert_eq!(masks.is_empty(), n == 0);
            let (rows, got_h, got_w) = masks.to_rows()?;
            assert_eq!(rows, stack, "{n} masks of {h}×{w}");
            let size = if n == 0 { (0, 0) } else { (h, w) };
            assert_eq!((got_h, got_w), size);
            assert_eq!(masks.common_size(), (n > 0).then_some((h, w)));
            if n == 4 {
                assert_eq!(masks.areas()?[1..3], [0, hw as u64]);
                assert_eq!(masks.boxes_xywh()?[1], [0.0; 4]);
                assert_eq!(
                    masks.boxes_xywh()?[2],
                    [0.0, 0.0, f64::from(w), f64::from(h)]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn an_empty_batch_is_empty_everywhere() -> Result<()> {
    for masks in [Masks::new(), Masks::default(), Masks::from_rles(vec![])?] {
        assert!(masks.is_empty());
        assert_eq!(masks.size(0), None);
        assert_eq!(masks.common_size(), None);
        assert_eq!(masks.to_rows()?, (vec![], 0, 0));
        assert_eq!(masks.to_rles()?, Vec::<Rle>::new());
        assert_eq!(masks.areas()?, Vec::<u64>::new());
        assert_eq!(masks.boxes_xywh()?, Vec::<[f64; 4]>::new());
        assert!(masks.to_segmentations().is_empty());
        assert_eq!(masks, Masks::new());
    }
    Ok(())
}

#[test]
fn masks_of_no_pixels_are_still_masks() -> Result<()> {
    for (h, w) in [(0, 5), (5, 0), (0, 0)] {
        let masks = Masks::from_rows(&[], 3, h, w)?;
        assert_eq!(masks.len(), 3);
        assert_eq!(masks.common_size(), Some((h, w)));
        assert_eq!(masks.to_rows()?, (vec![], h, w));
        assert_eq!(masks.areas()?, [0, 0, 0]);
        assert_eq!(masks.boxes_xywh()?, [[0.0; 4]; 3]);
        for rle in masks.to_rles()? {
            Rle::new(h, w, rle.counts)?;
        }
    }
    Ok(())
}

#[test]
fn rows_encode_to_what_encode_gives_the_column_major_mask() -> Result<()> {
    for &(h, w) in SHAPES {
        let hw = h as usize * w as usize;
        let n = 3;
        let stack = random_rows(n, h, w, u64::from(h * 7 + w));
        let masks = Masks::from_rows(&stack, n, h, w)?;
        let rles = masks.to_rles()?;
        for (i, rows) in stack.chunks_exact(hw).enumerate() {
            let want = mask::encode(&column_major(rows, h, w), h, w)?;
            assert_eq!(rles[i], want, "mask {i} of {h}×{w}");
            assert_eq!(masks.rle(i)?.as_ref(), &want);
            assert_eq!(masks.size(i), Some((h, w)));
        }
    }
    Ok(())
}

#[test]
fn any_nonzero_byte_is_foreground() -> Result<()> {
    let ones = [0, 1, 1, 0, 0, 1];
    let spelled = [0, 255, 2, 0, 0, 128];
    assert_eq!(
        Masks::from_rows(&spelled, 1, 2, 3)?,
        Masks::from_rows(&ones, 1, 2, 3)?
    );
    assert_eq!(Masks::from_rows(&spelled, 1, 2, 3)?.to_rows()?.0, ones);
    Ok(())
}

#[test]
fn short_runs_are_padded_with_background() -> Result<()> {
    // Every row is a 2×3 mask: runs that stop short, and the same mask in full.
    let cases: [(&[u32], &[u32]); 6] = [
        (&[], &[6]),
        (&[1], &[6]),
        (&[1, 2], &[1, 2, 3]),
        (&[1, 2, 1], &[1, 2, 3]),
        (&[0, 4], &[0, 4, 2]),
        (&[1, 2, 3], &[1, 2, 3]),
    ];
    for (short, full) in cases {
        let rle = |counts: &[u32]| Rle {
            h: 2,
            w: 3,
            counts: counts.to_vec(),
        };
        let padded = Masks::from_rles(vec![rle(short)])?;
        let whole = Masks::from_rles(vec![rle(full)])?;
        assert_eq!(padded, whole, "{short:?}");
        let stored = padded.rle(0)?;
        assert_eq!(stored.counts, full, "{short:?}");
        assert!(matches!(stored, Cow::Borrowed(_)));
        // What `Rle::new` demands, and the pixels the short runs decode to.
        Rle::new(2, 3, stored.counts.clone())?;
        assert_eq!(padded.to_rows()?.0, mask::decode_rows(&rle(short)));

        // The same rule through a COCO file's two spellings.
        let from_file = Masks::from_segmentations([
            (
                Segmentation::UncompressedRle {
                    size: [2, 3],
                    counts: short.to_vec(),
                },
                2,
                3,
            ),
            (
                Segmentation::CompressedRle {
                    size: [2, 3],
                    counts: mask::rle_to_string(&rle(short)),
                },
                2,
                3,
            ),
        ])?;
        assert_eq!(from_file, Masks::concat(&[&whole, &whole]), "{short:?}");
    }
    Ok(())
}

#[test]
fn runs_past_the_mask_are_an_error_naming_the_mask() {
    let fits = Rle {
        h: 2,
        w: 3,
        counts: vec![6],
    };
    let overruns = Rle {
        h: 2,
        w: 3,
        counts: vec![1, 2, 4],
    };
    let message = invalid_input(Masks::from_rles(vec![
        fits.clone(),
        fits.clone(),
        overruns.clone(),
    ]));
    assert!(message.starts_with("mask 2: "), "{message}");
    assert!(message.contains("exceed h*w=6"), "{message}");

    let message = invalid_input(Masks::from_segmentations([
        (Segmentation::Polygon(vec![]), 2, 3),
        (
            Segmentation::UncompressedRle {
                size: [2, 3],
                counts: overruns.counts.clone(),
            },
            2,
            3,
        ),
    ]));
    assert!(message.starts_with("mask 1: "), "{message}");

    let message = invalid_input(Masks::from_segmentations([(
        Segmentation::CompressedRle {
            size: [2, 3],
            counts: mask::rle_to_string(&overruns),
        },
        2,
        3,
    )]));
    assert!(message.starts_with("mask 0: "), "{message}");
    assert!(message.contains("exceed h*w=6"), "{message}");
}

#[test]
fn a_buffer_of_the_wrong_length_is_an_error() {
    for (len, n, h, w) in [
        (5, 1, 2, 3),
        (7, 1, 2, 3),
        (6, 2, 2, 3),
        (6, 0, 2, 3),
        (1, 3, 0, 4),
    ] {
        let message = invalid_input(Masks::from_rows(&vec![0; len], n, h, w));
        assert!(message.contains(&format!("{len} bytes")), "{message}");
    }
    // `n * h * w` past `usize` is a length no buffer has, not an overflow.
    invalid_input(Masks::from_rows(&[0; 6], usize::MAX, 2, 3));
}

#[test]
fn a_mask_too_large_for_run_counts_is_an_error() {
    let (h, w) = (70_000, 70_000);
    let message = invalid_input(Masks::from_rows(&[], 0, h, w));
    assert!(message.contains("exceed u32::MAX"), "{message}");
    for segmentation in [
        Segmentation::Polygon(vec![vec![0.0, 0.0, 4.0, 0.0, 4.0, 4.0]]),
        Segmentation::Rect([0.0, 0.0, 4.0, 4.0]),
        Segmentation::UncompressedRle {
            size: [h, w],
            counts: vec![1],
        },
    ] {
        let message = invalid_input(Masks::from_segmentations([
            (Segmentation::Rect([0.0; 4]), 4, 4),
            (segmentation, h, w),
        ]));
        assert!(message.starts_with("mask 1: "), "{message}");
        assert!(message.contains("exceed u32::MAX"), "{message}");
    }
    let message = invalid_input(Masks::from_rles(vec![Rle {
        h,
        w,
        counts: vec![1],
    }]));
    assert!(message.starts_with("mask 0: "), "{message}");
}

#[test]
fn masks_of_different_sizes_share_a_batch_but_not_an_array() -> Result<()> {
    let small = random_rows(2, 3, 5, 1);
    let large = random_rows(1, 6, 4, 2);
    let masks = Masks::concat(&[
        &Masks::from_rows(&small, 2, 3, 5)?,
        &Masks::from_rows(&large, 1, 6, 4)?,
    ]);
    assert_eq!(masks.len(), 3);
    assert_eq!(masks.common_size(), None);
    assert_eq!(masks.size(1), Some((3, 5)));
    assert_eq!(masks.size(2), Some((6, 4)));
    assert_eq!(masks.size(3), None);

    let message = invalid_input(masks.to_rows());
    assert!(
        message.starts_with("mask 2 is 6×4, but mask 0 is 3×5"),
        "{message}"
    );

    let rles = masks.to_rles()?;
    assert_eq!(rles[2], mask::encode(&column_major(&large, 6, 4), 6, 4)?);
    assert_eq!(
        masks.areas()?,
        rles.iter().map(mask::area).collect::<Vec<_>>()
    );
    assert_eq!(
        masks.boxes_xywh()?,
        rles.iter().map(mask::to_bbox).collect::<Vec<_>>()
    );
    let area = |rows: &[u8]| rows.iter().map(|&p| u64::from(p)).sum::<u64>();
    assert_eq!(
        masks.areas()?,
        [area(&small[..15]), area(&small[15..]), area(&large)]
    );
    Ok(())
}

#[test]
fn boxes_are_tight_around_the_foreground() -> Result<()> {
    // 4×6, foreground at rows 1..3 and columns 2..5.
    #[rustfmt::skip]
    let rows = [
        0, 0, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 0,
        0, 0, 1, 0, 1, 0,
        0, 0, 0, 0, 0, 0,
    ];
    let masks = Masks::from_rows(&rows, 1, 4, 6)?;
    assert_eq!(masks.boxes_xywh()?, [[2.0, 1.0, 3.0, 2.0]]);
    assert_eq!(masks.areas()?, [5]);
    Ok(())
}

#[test]
fn polygons_and_boxes_keep_their_source_and_rasterize_as_the_codec_does() -> Result<()> {
    let (h, w) = (20, 30);
    let polygons = vec![
        vec![2.0, 3.0, 12.5, 4.0, 10.0, 15.25, 3.0, 12.0],
        vec![18.0, 2.0, 27.5, 2.0, 27.5, 9.0, 18.0, 9.0],
    ];
    let bbox = [4.5, 2.25, 10.0, 7.5];
    let stored = mask::encode(&column_major(&random_rows(1, h, w, 9), h, w), h, w)?;
    let segmentations = [
        Segmentation::Polygon(polygons.clone()),
        Segmentation::Rect(bbox),
        Segmentation::CompressedRle {
            size: [h, w],
            counts: mask::rle_to_string(&stored),
        },
        Segmentation::UncompressedRle {
            size: [h, w],
            counts: stored.counts.clone(),
        },
        Segmentation::Polygon(vec![]),
    ];
    let masks = Masks::from_segmentations(segmentations.iter().map(|s| (s.clone(), h, w)))?;
    assert_eq!(masks.len(), 5);
    assert_eq!(masks.common_size(), Some((h, w)));

    // The source form comes back: polygons as polygons, a box as a box, and
    // either spelling of an RLE as the compressed one.
    let back = masks.to_segmentations();
    assert!(matches!(&back[0], Segmentation::Polygon(p) if *p == polygons));
    assert!(matches!(&back[1], Segmentation::Rect(b) if *b == bbox));
    for rle in &back[2..4] {
        assert!(matches!(
            rle,
            Segmentation::CompressedRle { size, counts }
                if *size == [h, w] && *counts == mask::rle_to_string(&stored)
        ));
    }
    assert!(matches!(&back[4], Segmentation::Polygon(p) if p.is_empty()));
    // And reads back as a batch that stores the same forms.
    assert_eq!(
        Masks::from_segmentations(back.into_iter().map(|s| (s, h, w)))?,
        masks
    );

    let rles = masks.to_rles()?;
    for (i, segmentation) in segmentations.iter().enumerate() {
        let want = segmentation.to_rle(h, w)?;
        assert_eq!(rles[i], want, "mask {i}");
        assert_eq!(masks.rle(i)?.as_ref(), &want, "mask {i}");
        Rle::new(h, w, rles[i].counts.clone())?;
    }
    assert!(mask::area(&rles[0]) > 0 && mask::area(&rles[1]) > 0);
    assert!(matches!(masks.rle(0)?, Cow::Owned(_)));
    assert!(matches!(masks.rle(1)?, Cow::Owned(_)));
    assert!(matches!(masks.rle(2)?, Cow::Borrowed(_)));
    assert_eq!(
        masks.areas()?,
        rles.iter().map(mask::area).collect::<Vec<_>>()
    );
    assert_eq!(
        masks.boxes_xywh()?,
        rles.iter().map(mask::to_bbox).collect::<Vec<_>>()
    );
    assert_eq!(masks.to_rows()?.0, mask::decode_stack_rows(&rles)?);

    // A polygon is the mask it rasterizes to, though the batch holds the
    // source.
    assert_eq!(
        masks.select(&[0])?,
        Masks::from_rles(vec![rles[0].clone()])?
    );
    Ok(())
}

#[test]
fn an_rle_of_another_size_than_the_one_given_is_an_error() {
    let rle = Rle {
        h: 2,
        w: 3,
        counts: vec![1, 2, 3],
    };
    let spellings = [
        Segmentation::CompressedRle {
            size: [2, 3],
            counts: mask::rle_to_string(&rle),
        },
        Segmentation::UncompressedRle {
            size: [2, 3],
            counts: rle.counts.clone(),
        },
    ];
    for segmentation in spellings {
        // The transposed size holds as many pixels, so only the size can tell.
        for (h, w) in [(3, 2), (2, 4), (6, 1)] {
            let message = invalid_input(Masks::from_segmentations([
                (Segmentation::Rect([0.0, 0.0, 1.0, 1.0]), 2, 3),
                (segmentation.clone(), h, w),
            ]));
            assert_eq!(
                message,
                format!("mask 1: the RLE's size is 2×3, but the mask's is {h}×{w}")
            );
        }
    }
}

#[test]
fn select_picks_masks_in_the_order_asked() -> Result<()> {
    let (h, w) = (5, 4);
    let stack = random_rows(4, h, w, 3);
    let masks = Masks::from_rows(&stack, 4, h, w)?;
    let rles = masks.to_rles()?;

    let picked = masks.select(&[3, 0, 3])?;
    assert_eq!(
        picked.to_rles()?,
        [rles[3].clone(), rles[0].clone(), rles[3].clone()]
    );
    assert_eq!(masks.select(&[0, 1, 2, 3])?, masks);
    assert!(masks.select(&[])?.is_empty());

    let message = invalid_input(masks.select(&[1, 4]));
    assert_eq!(message, "mask index 4 is out of range for 4 masks");
    let message = invalid_input(masks.rle(4));
    assert_eq!(message, "mask index 4 is out of range for 4 masks");
    Ok(())
}

#[test]
fn concat_joins_batches_in_order() -> Result<()> {
    let (h, w) = (5, 4);
    let stack = random_rows(5, h, w, 4);
    let hw = (h * w) as usize;
    let whole = Masks::from_rows(&stack, 5, h, w)?;
    let head = Masks::from_rows(&stack[..2 * hw], 2, h, w)?;
    let tail = Masks::from_rows(&stack[2 * hw..], 3, h, w)?;
    assert_eq!(Masks::concat(&[&head, &Masks::new(), &tail]), whole);
    assert_eq!(Masks::concat(&[&whole]), whole);
    assert!(Masks::concat(&[]).is_empty());
    assert_eq!(
        Masks::concat(&[&tail, &head]),
        whole.select(&[2, 3, 4, 0, 1])?
    );
    Ok(())
}

/// Past the fan-out threshold of 1024 masks, `to_rles`, `areas`, and
/// `boxes_xywh` take their parallel branch, which must give what the
/// sequential one does, mask for mask and in order. The pixels here are far
/// too few to reach the parallel arm of the encoder or the decoder;
/// `from_rows_past_the_encoder_threshold_agrees_with_one_mask_at_a_time` and
/// `decode_stack_rows_is_decode_rows_of_each_mask` cover those.
#[test]
fn a_large_batch_agrees_with_its_masks_one_at_a_time() -> Result<()> {
    let (h, w) = (12, 10);
    let n = 3000;
    let segmentations: Vec<Segmentation> = (0..n)
        .map(|i| {
            let x = f64::from(i % 5);
            let side = 2.0 + f64::from(i % 4);
            match i % 3 {
                0 => Segmentation::Rect([x, 1.0, side, side]),
                1 => Segmentation::Polygon(vec![vec![x, 1.0, x + side, 2.0, x + 1.0, 3.0 + side]]),
                _ => Segmentation::UncompressedRle {
                    size: [h, w],
                    counts: vec![i % 100, 7],
                },
            }
        })
        .collect();
    let masks = Masks::from_segmentations(segmentations.iter().map(|s| (s.clone(), h, w)))?;
    let rles = masks.to_rles()?;
    let areas = masks.areas()?;
    let boxes = masks.boxes_xywh()?;
    let (rows, ..) = masks.to_rows()?;
    let hw = (h * w) as usize;
    assert!(areas.iter().any(|&a| a > 0));
    for (i, segmentation) in segmentations.iter().enumerate() {
        let want = segmentation.to_rle(h, w)?;
        assert_eq!(mask::decode(&rles[i]), mask::decode(&want), "mask {i}");
        assert_eq!(areas[i], mask::area(&want), "mask {i}");
        assert_eq!(boxes[i], mask::to_bbox(&want), "mask {i}");
        assert_eq!(
            rows[i * hw..(i + 1) * hw],
            mask::decode_rows(&want),
            "mask {i}"
        );
    }
    // Pixels in, the same pixels out. At 360,000 bytes this is the sequential
    // side of the encoder.
    assert_eq!(
        Masks::from_rows(&rows, n as usize, h, w)?.to_rows()?.0,
        rows
    );
    Ok(())
}

#[test]
fn decode_stack_rows_is_decode_rows_of_each_mask() -> Result<()> {
    assert_eq!(mask::decode_stack_rows(&[])?, Vec::<u8>::new());
    // The last shape is over 1 MiB of pixels, so it decodes in parallel.
    for (n, h, w) in [
        (1, 1, 1),
        (3, 1, 7),
        (3, 7, 1),
        (4, 9, 17),
        (2, 0, 5),
        (2, 5, 0),
        (70, 128, 130),
    ] {
        let stack = random_rows(n, h, w, 11);
        let hw = h as usize * w as usize;
        let rles: Vec<Rle> = (0..n)
            .map(|i| mask::encode(&column_major(&stack[i * hw..(i + 1) * hw], h, w), h, w))
            .collect::<Result<_>>()?;
        let rows = mask::decode_stack_rows(&rles)?;
        let each: Vec<u8> = rles.iter().flat_map(mask::decode_rows).collect();
        assert_eq!(rows, each, "{n} masks of {h}×{w}");
        assert_eq!(rows, stack, "{n} masks of {h}×{w}");
    }
    // Runs that stop short leave background behind them, in every mask.
    let short = Rle {
        h: 2,
        w: 3,
        counts: vec![1, 2],
    };
    let full = Rle {
        h: 2,
        w: 3,
        counts: vec![0, 6],
    };
    assert_eq!(
        mask::decode_stack_rows(&[full.clone(), short.clone(), full, short])?,
        [
            1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0
        ]
    );
    Ok(())
}

#[test]
fn decode_stack_rows_refuses_masks_of_different_sizes() {
    let rle = |h, w| Rle {
        h,
        w,
        counts: vec![h * w],
    };
    // The transposed size holds as many pixels, so only the size can tell.
    let message = invalid_input(mask::decode_stack_rows(&[rle(2, 3), rle(2, 3), rle(3, 2)]));
    assert_eq!(
        message,
        "RLE 2 is 3×2, but RLE 0 is 2×3; masks in one stack must be the same size"
    );
    assert_eq!(
        message,
        invalid_input(mask::decode_stack(&[rle(2, 3), rle(2, 3), rle(3, 2)]))
    );
}

#[test]
fn a_non_finite_polygon_or_box_value_is_an_error_naming_the_mask() {
    let fine = || (Segmentation::Rect([0.0, 0.0, 2.0, 2.0]), 8, 8);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in 0..4 {
            let mut bbox = [1.0, 1.0, 3.0, 3.0];
            bbox[at] = bad;
            let message = invalid_input(Masks::from_segmentations([
                fine(),
                (Segmentation::Rect(bbox), 8, 8),
            ]));
            assert!(message.starts_with("mask 1: "), "{message}");
            assert!(message.contains("not finite"), "{message}");
        }
        for at in 0..6 {
            let mut polygon = vec![1.0, 1.0, 5.0, 1.0, 5.0, 5.0];
            polygon[at] = bad;
            // The bad value in the second polygon of the third mask.
            let polygons = vec![vec![0.0, 0.0, 2.0, 0.0, 2.0, 2.0], polygon];
            let message = invalid_input(Masks::from_segmentations([
                fine(),
                fine(),
                (Segmentation::Polygon(polygons), 8, 8),
            ]));
            assert!(message.starts_with("mask 2: polygon 1 "), "{message}");
            assert!(message.contains("not finite"), "{message}");
        }
    }
}

/// A polygon list with an odd number of values, or fewer than three points,
/// is taken as it is: the rasterizer reads it, as pycocotools does.
#[test]
fn odd_length_and_short_polygons_are_accepted() -> Result<()> {
    let (h, w) = (10, 12);
    let shapes = [
        vec![vec![1.0, 1.0, 6.0, 1.0, 6.0, 6.0, 3.0]],
        vec![vec![2.0, 2.0, 7.0, 5.0]],
        vec![vec![4.0, 4.0]],
        vec![vec![4.0]],
        vec![vec![]],
        vec![vec![1.0, 1.0, 6.0, 1.0, 6.0, 6.0], vec![3.0, 3.0]],
    ];
    for polygons in shapes {
        let segmentation = Segmentation::Polygon(polygons.clone());
        let masks = Masks::from_segmentations([(segmentation.clone(), h, w)])?;
        assert_eq!(masks.to_rles()?, [segmentation.to_rle(h, w)?]);
        assert!(matches!(
            &masks.to_segmentations()[0],
            Segmentation::Polygon(p) if *p == polygons
        ));
    }
    Ok(())
}

/// `==` compares the masks: how many, what size, and which pixels.
#[test]
fn equality_compares_the_pixels_not_the_form_they_arrived_in() -> Result<()> {
    let rle = |counts: &[u32]| Rle {
        h: 2,
        w: 3,
        counts: counts.to_vec(),
    };
    // The same pixels as two run lists.
    let plain = Masks::from_rles(vec![rle(&[1, 2, 3])])?;
    let split = Masks::from_rles(vec![rle(&[1, 0, 0, 2, 3])])?;
    assert_eq!(plain, split);
    // Other pixels, another size, another count.
    assert_ne!(plain, Masks::from_rles(vec![rle(&[1, 3, 2])])?);
    let turned = Rle {
        h: 3,
        w: 2,
        counts: vec![1, 2, 3],
    };
    assert_ne!(plain, Masks::from_rles(vec![turned])?);
    assert_ne!(plain, Masks::concat(&[&plain, &plain]));
    assert_ne!(plain, Masks::new());

    // The same pixels as a box, as polygons, and as runs.
    let (h, w) = (6, 6);
    let boxed = Masks::from_segmentations([(Segmentation::Rect([1.0, 1.0, 3.0, 3.0]), h, w)])?;
    let corners = vec![vec![1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 1.0]];
    let drawn = Masks::from_segmentations([(Segmentation::Polygon(corners), h, w)])?;
    let runs = Masks::from_rles(boxed.to_rles()?)?;
    assert_eq!(boxed.to_rows()?, drawn.to_rows()?);
    assert_eq!(boxed, drawn);
    assert_eq!(drawn, boxed);
    assert_eq!(boxed, runs);
    assert_eq!(runs, drawn);
    // The same source on another canvas is another mask, and so are other
    // pixels in any form.
    let wider = Masks::from_segmentations([(Segmentation::Rect([1.0, 1.0, 3.0, 3.0]), h, 7)])?;
    assert_ne!(boxed, wider);
    let smaller = Masks::from_segmentations([(Segmentation::Rect([1.0, 1.0, 2.0, 3.0]), h, w)])?;
    assert_ne!(boxed, smaller);
    assert_ne!(smaller, drawn);
    assert_ne!(smaller, runs);
    Ok(())
}

/// Every run list of one mask is stored as the one `from_rows` gives its
/// pixels.
#[test]
fn an_rle_is_stored_as_its_canonical_runs_however_it_is_spelled() -> Result<()> {
    let (h, w) = (2, 3);
    // (runs as given, runs as stored)
    let cases: [(&[u32], &[u32]); 12] = [
        (&[6], &[6]),
        (&[6, 0, 0], &[6]),
        (&[0, 0, 6], &[6]),
        (&[6, 0], &[6]),
        (&[1, 2, 3, 0], &[1, 2, 3]),
        (&[1, 0, 0, 2, 3], &[1, 2, 3]),
        (&[0, 0, 0, 6], &[0, 6]),
        (&[2, 0, 1, 3], &[3, 3]),
        (&[1, 0], &[6]),
        (&[0, 2, 0], &[0, 2, 4]),
        (&[0, 2, 0, 4], &[0, 6]),
        (&[1, 2, 0, 0, 0, 1], &[1, 3, 2]),
    ];
    for (given, stored) in cases {
        let rle = Rle {
            h,
            w,
            counts: given.to_vec(),
        };
        let from_pixels = Masks::from_rows(&mask::decode_rows(&rle), 1, h, w)?;
        assert_eq!(from_pixels.rle(0)?.counts, stored, "{given:?}");
        let spellings = [
            Masks::from_rles(vec![rle.clone()])?,
            Masks::from_segmentations([(
                Segmentation::UncompressedRle {
                    size: [h, w],
                    counts: given.to_vec(),
                },
                h,
                w,
            )])?,
            Masks::from_segmentations([(
                Segmentation::CompressedRle {
                    size: [h, w],
                    counts: mask::rle_to_string(&rle),
                },
                h,
                w,
            )])?,
        ];
        for masks in spellings {
            assert_eq!(masks.rle(0)?.counts, stored, "{given:?}");
            assert_eq!(masks, from_pixels, "{given:?}");
            Rle::new(h, w, masks.rle(0)?.counts.clone())?;
            assert_eq!(masks.to_rows()?.0, mask::decode_rows(&rle), "{given:?}");
            assert_eq!(masks.areas()?, [mask::area(&rle)], "{given:?}");
            assert_eq!(masks.boxes_xywh()?, [mask::to_bbox(&rle)], "{given:?}");
        }
    }
    Ok(())
}

#[test]
fn an_rle_of_no_pixels_is_one_batch_however_it_is_spelled() -> Result<()> {
    for (h, w) in [(0, 0), (0, 5), (5, 0)] {
        let from_pixels = Masks::from_rows(&[], 1, h, w)?;
        let rle = |counts: &[u32]| Rle {
            h,
            w,
            counts: counts.to_vec(),
        };
        let file = |segmentation| Masks::from_segmentations([(segmentation, h, w)]);
        let spellings = [
            Masks::from_rles(vec![rle(&[])])?,
            Masks::from_rles(vec![rle(&[0])])?,
            file(Segmentation::UncompressedRle {
                size: [h, w],
                counts: vec![],
            })?,
            file(Segmentation::UncompressedRle {
                size: [h, w],
                counts: vec![0],
            })?,
            file(Segmentation::CompressedRle {
                size: [h, w],
                counts: mask::rle_to_string(&rle(&[])),
            })?,
            file(Segmentation::CompressedRle {
                size: [h, w],
                counts: mask::rle_to_string(&rle(&[0])),
            })?,
        ];
        for (at, masks) in spellings.iter().enumerate() {
            assert_eq!(masks, &from_pixels, "spelling {at} of {h}×{w}");
            assert_eq!(masks.size(0), Some((h, w)));
            assert_eq!(masks.to_rows()?, (vec![], h, w));
            assert_eq!(masks.areas()?, [0]);
            assert_eq!(masks.boxes_xywh()?, [[0.0; 4]]);
            Rle::new(h, w, masks.rle(0)?.counts.clone())?;
            // And it is written back as something that reads as the same batch.
            let back = masks.to_segmentations().into_iter().map(|s| (s, h, w));
            assert_eq!(&Masks::from_segmentations(back)?, masks);
        }
        // A polygon and a box on no pixels rasterize to nothing.
        let drawn = Masks::from_segmentations([
            (
                Segmentation::Polygon(vec![vec![0.0, 0.0, 2.0, 0.0, 2.0, 2.0]]),
                h,
                w,
            ),
            (Segmentation::Rect([0.0, 0.0, 2.0, 2.0]), h, w),
        ])?;
        assert_eq!(drawn.areas()?, [0, 0]);
        assert_eq!(drawn.to_rows()?, (vec![], h, w));
        // One pixel is one too many.
        let message = invalid_input(Masks::from_rles(vec![rle(&[1])]));
        assert!(message.starts_with("mask 0: "), "{message}");
    }
    Ok(())
}

/// Polygons, a box, runs, and pixels, each `h × w`, as four batches of one.
fn one_of_each_form(h: u32, w: u32) -> Result<[Masks; 4]> {
    let file = |segmentation| Masks::from_segmentations([(segmentation, h, w)]);
    Ok([
        file(Segmentation::Polygon(vec![vec![
            1.0, 1.0, 7.5, 2.0, 6.0, 8.25, 2.0, 6.0,
        ]]))?,
        file(Segmentation::Rect([2.5, 1.25, 4.0, 5.5]))?,
        Masks::from_rles(vec![Rle {
            h,
            w,
            counts: vec![5, 9, 3, 4],
        }])?,
        Masks::from_rows(&random_rows(1, h, w, 21), 1, h, w)?,
    ])
}

#[test]
fn concat_joins_parts_in_different_storage_forms() -> Result<()> {
    let (h, w) = (10, 9);
    let [polygons, boxed, runs, pixels] = one_of_each_form(h, w)?;
    let parts = [&polygons, &boxed, &runs, &pixels];
    let joined = Masks::concat(&parts);
    assert_eq!(joined.len(), 4);
    assert_eq!(joined.common_size(), Some((h, w)));
    for (i, part) in parts.iter().enumerate() {
        // Each part keeps its form and its pixels.
        assert_eq!(&joined.select(&[i])?, *part, "part {i}");
        assert_eq!(joined.rle(i)?, part.rle(0)?, "part {i}");
    }
    assert!(matches!(joined.rle(0)?, Cow::Owned(_)));
    assert!(matches!(joined.rle(1)?, Cow::Owned(_)));
    assert!(matches!(joined.rle(2)?, Cow::Borrowed(_)));
    assert!(matches!(joined.rle(3)?, Cow::Borrowed(_)));
    let back = joined.to_segmentations();
    assert!(matches!(back[0], Segmentation::Polygon(_)));
    assert!(matches!(back[1], Segmentation::Rect(_)));
    assert!(matches!(back[2], Segmentation::CompressedRle { .. }));
    assert!(matches!(back[3], Segmentation::CompressedRle { .. }));

    let each: Vec<u8> = parts
        .iter()
        .map(|part| part.to_rows().map(|(rows, ..)| rows))
        .collect::<Result<Vec<_>>>()?
        .concat();
    assert_eq!(joined.to_rows()?, (each, h, w));
    let areas: Vec<u64> = parts
        .iter()
        .map(|part| part.areas().map(|areas| areas[0]))
        .collect::<Result<_>>()?;
    assert_eq!(joined.areas()?, areas);
    assert!(areas.iter().all(|&area| area > 0));
    Ok(())
}

#[test]
fn select_repeats_a_mask_asked_for_more_than_once() -> Result<()> {
    let (h, w) = (10, 9);
    let [polygons, boxed, runs, pixels] = one_of_each_form(h, w)?;
    let masks = Masks::concat(&[&polygons, &boxed, &runs, &pixels]);
    let rles = masks.to_rles()?;
    let indices = [1, 1, 0, 3, 1, 0, 2, 2];
    let picked = masks.select(&indices)?;
    assert_eq!(picked.len(), indices.len());
    let want: Vec<Rle> = indices.iter().map(|&i| rles[i].clone()).collect();
    assert_eq!(picked.to_rles()?, want);
    assert_eq!(
        picked.areas()?,
        want.iter().map(mask::area).collect::<Vec<_>>()
    );
    assert_eq!(picked.to_rows()?.0, mask::decode_stack_rows(&want)?);
    // A repeated mask keeps its form each time, and the source is unchanged.
    let back = picked.to_segmentations();
    for at in [0, 1, 4] {
        assert!(matches!(back[at], Segmentation::Rect(_)));
    }
    for at in [2, 5] {
        assert!(matches!(back[at], Segmentation::Polygon(_)));
    }
    assert_eq!(picked.select(&[0])?, picked.select(&[4])?);
    assert_eq!(masks.len(), 4);
    Ok(())
}

/// `mask::encode_each` fans out once `n * h * w / 1024` reaches 1024, which
/// is about 1 MiB of pixels. This batch is past that, so `from_rows` takes
/// the encoder's parallel arm, and each mask must still be what it encodes to
/// alone, which is far below the threshold.
#[test]
fn from_rows_past_the_encoder_threshold_agrees_with_one_mask_at_a_time() -> Result<()> {
    let (n, h, w) = (70, 128, 130);
    let hw = h as usize * w as usize;
    // The encoder's own arithmetic: bytes over bytes-per-work against the
    // crate's minimum parallel work, both 1024.
    assert!(
        n * hw / 1024 >= 1024,
        "the batch must be past the threshold"
    );
    assert!(hw / 1024 < 1024, "one mask must be below the threshold");

    let stack = random_rows(n, h, w, 31);
    let masks = Masks::from_rows(&stack, n, h, w)?;
    assert_eq!(masks.len(), n);
    for (i, rows) in stack.chunks_exact(hw).enumerate() {
        let alone = Masks::from_rows(rows, 1, h, w)?;
        assert_eq!(masks.rle(i)?, alone.rle(0)?, "mask {i}");
        assert_eq!(masks.select(&[i])?, alone, "mask {i}");
        let want = mask::encode(&column_major(rows, h, w), h, w)?;
        assert_eq!(masks.rle(i)?.as_ref(), &want, "mask {i}");
    }
    assert_eq!(masks.to_rows()?, (stack, h, w));
    Ok(())
}

#[test]
fn sizes_lists_the_size_of_each_mask_in_order() -> Result<()> {
    assert_eq!(Masks::new().sizes(), []);
    let masks = Masks::concat(&[
        &Masks::from_rows(&random_rows(2, 3, 5, 1), 2, 3, 5)?,
        &Masks::from_segmentations([
            (Segmentation::Rect([0.0, 0.0, 2.0, 2.0]), 6, 4),
            (Segmentation::Polygon(vec![]), 7, 9),
        ])?,
        &Masks::from_rles(vec![Rle {
            h: 0,
            w: 2,
            counts: vec![],
        }])?,
    ]);
    assert_eq!(masks.sizes(), [(3, 5), (3, 5), (6, 4), (7, 9), (0, 2)]);
    for (i, size) in masks.sizes().into_iter().enumerate() {
        assert_eq!(masks.size(i), Some(size));
    }
    assert_eq!(masks.select(&[4, 2, 2])?.sizes(), [(0, 2), (6, 4), (6, 4)]);
    Ok(())
}

#[test]
fn a_batch_serializes_in_the_form_each_mask_was_given() -> Result<()> {
    let (h, w) = (10, 9);
    let [polygons, boxed, runs, pixels] = one_of_each_form(h, w)?;
    let small = Masks::from_rles(vec![Rle {
        h: 3,
        w: 2,
        counts: vec![0, 2, 0, 0, 4],
    }])?;
    let batch = Masks::concat(&[&polygons, &boxed, &runs, &pixels, &small]);
    let text = serde_json::to_string(&batch).expect("masks serialize");
    let back: Masks = serde_json::from_str(&text).expect("masks deserialize");
    assert_eq!(back, batch);
    // Polygons are still polygons and the box is still a box.
    let forms = back.to_segmentations();
    assert!(matches!(forms[0], Segmentation::Polygon(_)));
    assert!(matches!(forms[1], Segmentation::Rect(_)));
    assert_eq!(back.rle(4)?.counts, [0, 2, 4]);
    assert_eq!(back.sizes(), batch.sizes());
    assert_eq!(back.areas()?, batch.areas()?);
    let empty: Masks = serde_json::from_str("[]").expect("no masks");
    assert!(empty.is_empty());

    // What is read is checked as a constructor checks it.
    let past = r#"[{"Rle": {"h": 2, "w": 2, "counts": "5"}}]"#;
    let error = serde_json::from_str::<Masks>(past).expect_err("runs past the canvas");
    assert!(error.to_string().contains("mask 0"), "{error}");
    Ok(())
}
