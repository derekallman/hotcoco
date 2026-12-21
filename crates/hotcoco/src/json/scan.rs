//! A direct scanner for annotation records of the common shape.
//!
//! serde reads any record a COCO file may hold. Nearly every record of a large
//! file is one of a few plain shapes, and for those the generality costs about
//! as much as reading the bytes: a field dispatched through a visitor, a map
//! kept open for unknown keys, a string copied byte by byte at each `\`.
//!
//! [`annotation`] reads only what it is sure of. **It never reports an error
//! and never guesses**: a key it does not know, a `null`, an integer spelled
//! as a float, an escape other than `\\`, a repeated key, a byte out of place,
//! or a record the buffer cuts off all give `None`, and the caller hands that
//! record to serde, which reads it or words the error. So serde stays the one
//! definition of what a record means, and this has one duty: where it answers,
//! the answer is serde's. The tests hold it to that.

use std::cell::RefCell;

use super::skip_ws;
use crate::types::{Annotation, PolygonText, Segmentation};

thread_local! {
    /// Numbers of the list being read, copied out at exact size.
    static NUMBERS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    /// Run lengths of the RLE being read, copied out at exact size.
    static RUNS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    /// A string being unescaped, copied out at exact size.
    static TEXT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The polygons of a [`PolygonText`]'s text, which [`skim_polygons`] passed.
pub(crate) fn polygons_of_text(text: &[u8]) -> Vec<Vec<f64>> {
    let mut s = Scanner {
        bytes: text,
        pos: 1,
    };
    s.polygon_list()
        .expect("a PolygonText holds a polygon list skim_polygons passed")
}

/// The most bytes of text a number of a polygon list may average for the
/// list to wait as text: half as much again as the 8 bytes it takes read. A
/// compact file's coordinates take about 7 and `json.dump`'s default about 9;
/// an indented file's take 20 or more, and would hold the dataset's memory in
/// whitespace.
const TEXT_BYTES_A_NUMBER: usize = 12;

/// The end of a non-empty polygon list from `i`, just past its opening `[`,
/// when every number in it is one [`Scanner::number`] reads by its exact
/// path: at most 15 digits, so below 2⁵³, and no exponent. `None` for any
/// other list, valid or not.
fn skim_polygons(bytes: &[u8], mut i: usize) -> Option<usize> {
    loop {
        i = skip_ws(bytes, i);
        if *bytes.get(i)? != b'[' {
            return None;
        }
        i += 1;
        loop {
            i = skim_number(bytes, skip_ws(bytes, i))?;
            // A comma right after a number is the common spelling.
            if bytes.get(i) == Some(&b',') {
                i += 1;
                continue;
            }
            i = skip_ws(bytes, i);
            match *bytes.get(i)? {
                b',' => i += 1,
                b']' => break,
                _ => return None,
            }
        }
        i = skip_ws(bytes, i + 1);
        match *bytes.get(i)? {
            b',' => i += 1,
            b']' => return Some(i + 1),
            _ => return None,
        }
    }
}

/// The end of a number at `i` of at most 15 digits and no exponent.
#[inline]
fn skim_number(bytes: &[u8], mut i: usize) -> Option<usize> {
    let digits = |bytes: &[u8], mut i: usize| {
        let start = i;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        (i, i - start)
    };
    i += usize::from(*bytes.get(i)? == b'-');
    let first = *bytes.get(i)?;
    let (end, int_digits) = digits(bytes, i);
    if int_digits == 0 || (int_digits > 1 && first == b'0') {
        return None;
    }
    i = end;
    let mut frac_digits = 0;
    if bytes.get(i) == Some(&b'.') {
        (i, frac_digits) = digits(bytes, i + 1);
        if frac_digits == 0 {
            return None;
        }
    }
    if int_digits + frac_digits > 15 || matches!(bytes.get(i), Some(b'e' | b'E')) {
        return None;
    }
    Some(i)
}

/// The annotation record whose `{` is at `pos`, and the offset just past its
/// `}`; `None` when the record is not one this scanner reads.
pub(super) fn annotation(bytes: &[u8], pos: usize) -> Option<(Annotation, usize)> {
    let mut s = Scanner { bytes, pos };
    let mut ann = Annotation::default();
    // One bit per field, so a repeated key, which serde refuses, is seen.
    let mut seen = 0u16;
    let mut first_time = |bit: u16| {
        let new = seen & (1 << bit) == 0;
        seen |= 1 << bit;
        new.then_some(())
    };
    s.eat(b'{')?;
    loop {
        match s.key()? {
            b"image_id" => {
                first_time(0)?;
                ann.image_id = s.uint()?;
            }
            b"category_id" => {
                first_time(1)?;
                ann.category_id = s.uint()?;
            }
            b"id" => {
                first_time(2)?;
                ann.id = s.uint()?;
            }
            b"score" => {
                first_time(3)?;
                ann.score = Some(s.number()?);
            }
            b"bbox" => {
                first_time(4)?;
                ann.bbox = Some(s.four()?);
            }
            b"area" => {
                first_time(5)?;
                ann.area = Some(s.number()?);
            }
            b"iscrowd" => {
                first_time(6)?;
                ann.iscrowd = s.uint()? != 0;
            }
            b"num_keypoints" => {
                first_time(7)?;
                ann.num_keypoints = Some(s.uint()?.try_into().ok()?);
            }
            b"keypoints" => {
                first_time(8)?;
                ann.keypoints = Some(s.numbers()?);
            }
            b"segmentation" => {
                first_time(9)?;
                ann.segmentation = Some(s.segmentation()?);
            }
            _ => return None,
        }
        if s.more(b'}')? {
            continue;
        }
        // The two fields a record must have.
        return (seen & 0b11 == 0b11).then_some((ann, s.pos));
    }
}

struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Step past `want`, and the whitespace before it.
    #[inline]
    fn eat(&mut self, want: u8) -> Option<()> {
        self.pos = skip_ws(self.bytes, self.pos);
        (self.peek()? == want).then(|| self.pos += 1)
    }

    /// After an element: `true` past a `,`, `false` past `close`.
    #[inline]
    fn more(&mut self, close: u8) -> Option<bool> {
        self.pos = skip_ws(self.bytes, self.pos);
        let b = self.peek()?;
        self.pos += 1;
        match b {
            b',' => Some(true),
            b if b == close => Some(false),
            _ => None,
        }
    }

    /// An object key and its `:`, leaving `pos` at the value.
    #[inline]
    fn key(&mut self) -> Option<&'a [u8]> {
        self.eat(b'"')?;
        let start = self.pos;
        // Every key read here is short, so a byte loop beats a search.
        while self.peek()? != b'"' {
            self.pos += 1;
        }
        let key = &self.bytes[start..self.pos];
        self.pos += 1;
        self.eat(b':')?;
        self.pos = skip_ws(self.bytes, self.pos);
        Some(key)
    }

    /// A run of digits appended to `value`, and how many there were. Past 19 in
    /// all, the most that always fit, the value has wrapped.
    #[inline]
    fn digits(&mut self, mut value: u64) -> (u64, usize) {
        let start = self.pos;
        while let Some(d) = self
            .peek()
            .map(|b| b.wrapping_sub(b'0'))
            .filter(|&d| d < 10)
        {
            value = value.wrapping_mul(10).wrapping_add(u64::from(d));
            self.pos += 1;
        }
        (value, self.pos - start)
    }

    /// A non-negative integer written as one.
    #[inline]
    fn uint(&mut self) -> Option<u64> {
        let start = self.pos;
        let (value, n) = self.digits(0);
        let plain = n == 1 || (n > 1 && n < 20 && self.bytes[start] != b'0');
        (plain && !matches!(self.peek()?, b'.' | b'e' | b'E')).then_some(value)
    }

    /// A number as the nearest `f64`.
    #[inline]
    fn number(&mut self) -> Option<f64> {
        let start = self.pos;
        let negative = self.peek()? == b'-';
        self.pos += usize::from(negative);
        let int_start = self.pos;
        let (mut value, int_digits) = self.digits(0);
        if int_digits == 0 || (int_digits > 1 && self.bytes[int_start] == b'0') {
            return None;
        }
        let mut frac_digits = 0;
        if self.peek()? == b'.' {
            self.pos += 1;
            (value, frac_digits) = self.digits(value);
            if frac_digits == 0 {
                return None;
            }
        }
        // Powers of ten an `f64` holds exactly. A significand below 2⁵³ over
        // one of them is a single rounding, so the quotient is the nearest
        // `f64` to the decimal.
        const POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let exponent = matches!(self.peek()?, b'e' | b'E');
        // Below 20 digits the significand did not wrap.
        if !exponent && int_digits + frac_digits < 20 && value < 1 << 53 {
            let v = value as f64 / POW10[frac_digits];
            return Some(if negative { -v } else { v });
        }
        if exponent {
            self.pos += 1;
            if matches!(self.peek()?, b'+' | b'-') {
                self.pos += 1;
            }
            if self.digits(0).1 == 0 {
                return None;
            }
            self.peek()?;
        }
        // Correctly rounded too. An overflow is an error in serde's reading.
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        text.parse().ok().filter(|v: &f64| v.is_finite())
    }

    /// `[x, y, w, h]`.
    #[inline]
    fn four(&mut self) -> Option<[f64; 4]> {
        let mut out = [0.0; 4];
        self.eat(b'[')?;
        for (i, v) in out.iter_mut().enumerate() {
            self.pos = skip_ws(self.bytes, self.pos);
            *v = self.number()?;
            if self.more(b']')? != (i < 3) {
                return None;
            }
        }
        Some(out)
    }

    /// Whether the list just opened closes at once, stepping past its `]`.
    fn empty(&mut self) -> Option<bool> {
        self.pos = skip_ws(self.bytes, self.pos);
        let empty = self.peek()? == b']';
        self.pos += usize::from(empty);
        Some(empty)
    }

    /// A list of numbers, in a vector of exactly its length.
    fn numbers(&mut self) -> Option<Vec<f64>> {
        self.eat(b'[')?;
        if self.empty()? {
            return Some(Vec::new());
        }
        NUMBERS.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.clear();
            loop {
                self.pos = skip_ws(self.bytes, self.pos);
                buf.push(self.number()?);
                if !self.more(b']')? {
                    return Some(buf.to_vec());
                }
            }
        })
    }

    /// An uncompressed RLE's run lengths, each a `u32` written as an
    /// integer, in a vector of exactly their count.
    fn runs(&mut self) -> Option<Vec<u32>> {
        self.eat(b'[')?;
        if self.empty()? {
            return Some(Vec::new());
        }
        RUNS.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.clear();
            loop {
                self.pos = skip_ws(self.bytes, self.pos);
                buf.push(u32::try_from(self.uint()?).ok()?);
                if !self.more(b']')? {
                    return Some(buf.to_vec());
                }
            }
        })
    }

    /// The polygons of a list whose opening `[` is read and that is not
    /// empty.
    fn polygon_list(&mut self) -> Option<Vec<Vec<f64>>> {
        // Nearly every segmentation is one polygon.
        let mut polygons = Vec::with_capacity(1);
        loop {
            polygons.push(self.numbers()?);
            if !self.more(b']')? {
                polygons.shrink_to_fit();
                return Some(polygons);
            }
        }
    }

    /// A polygon list, or an RLE object of exactly `size` and a compressed
    /// `counts`.
    fn segmentation(&mut self) -> Option<Segmentation> {
        if self.peek()? == b'[' {
            let open = self.pos;
            self.pos += 1;
            if self.empty()? {
                return Some(Segmentation::Polygon(Vec::new()));
            }
            // The numbers wait for their first use when every one of them
            // is in the form `polygon_list` reads without a failure, and
            // the text is not much larger than they are; anything else is
            // read now, so an error stays a load error.
            // A list that starts on a line of its own is an indented file's,
            // whose text is never small enough: it is not skimmed first.
            let indented = self.pos - open > 2;
            let end = (!indented).then(|| skim_polygons(self.bytes, self.pos));
            if let Some(end) = end.flatten() {
                let text = &self.bytes[open..end];
                // A comma follows every number but each polygon's last.
                let numbers = memchr::memchr_iter(b',', text).count() + 1;
                if text.len() <= TEXT_BYTES_A_NUMBER * numbers {
                    self.pos = end;
                    return Some(Segmentation::PolygonText(PolygonText::new(text.into())));
                }
            }
            return self.polygon_list().map(Segmentation::Polygon);
        }
        self.eat(b'{')?;
        let (mut size, mut counts) = (None, None);
        loop {
            match self.key()? {
                b"size" if size.is_none() => {
                    self.eat(b'[')?;
                    self.pos = skip_ws(self.bytes, self.pos);
                    let h = u32::try_from(self.uint()?).ok()?;
                    self.eat(b',')?;
                    self.pos = skip_ws(self.bytes, self.pos);
                    let w = u32::try_from(self.uint()?).ok()?;
                    self.eat(b']')?;
                    size = Some([h, w]);
                }
                b"counts" if counts.is_none() => {
                    counts = Some(if self.peek()? == b'[' {
                        Err(self.runs()?)
                    } else {
                        Ok(self.string()?)
                    });
                }
                _ => return None,
            }
            if !self.more(b'}')? {
                let size = size?;
                return Some(match counts? {
                    Ok(counts) => Segmentation::CompressedRle { size, counts },
                    Err(counts) => Segmentation::UncompressedRle { size, counts },
                });
            }
        }
    }

    /// A string of printable ASCII whose only escapes are `\\`, which is what
    /// an RLE's `counts` is: its alphabet, `0` to `o`, includes the backslash.
    fn string(&mut self) -> Option<String> {
        self.eat(b'"')?;
        let text = self.bytes.get(self.pos..)?;
        // The closing quote is the first one after an even run of backslashes.
        let mut end = 0;
        loop {
            end += memchr::memchr(b'"', &text[end..])?;
            let run = text[..end]
                .iter()
                .rev()
                .take_while(|&&b| b == b'\\')
                .count();
            if run % 2 == 0 {
                break;
            }
            end += 1;
        }
        self.pos += end + 1;
        let mut rest = &text[..end];
        // One pass with no early exit, which the compiler vectorizes.
        let odd = |b: u8| u8::from(b.wrapping_sub(0x20) > 0x5e);
        if rest.iter().fold(0, |any, &b| any | odd(b)) != 0 {
            return None;
        }
        let Some(mut at) = memchr::memchr(b'\\', rest) else {
            return String::from_utf8(rest.to_vec()).ok();
        };
        TEXT.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.clear();
            loop {
                if rest.get(at + 1) != Some(&b'\\') {
                    return None;
                }
                buf.extend_from_slice(&rest[..=at]);
                rest = &rest[at + 2..];
                match memchr::memchr(b'\\', rest) {
                    Some(next) => at = next,
                    None => break,
                }
            }
            buf.extend_from_slice(rest);
            String::from_utf8(buf.to_vec()).ok()
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// What serde makes of the record, `None` for an error. Debug text tells
    /// every `f64` apart, `-0.0` from `0.0` included.
    fn serde(text: &str) -> Option<String> {
        serde_json::from_str::<Annotation>(text)
            .ok()
            .map(|a| format!("{a:?}"))
    }

    fn scan(text: &str) -> Option<String> {
        // A byte after the record, as there always is in an array.
        let padded = format!("{text},");
        annotation(padded.as_bytes(), 0).map(|(mut a, end)| {
            assert_eq!(end, text.len(), "{text}");
            // A deferred polygon list is held to the numbers serde reads.
            a.segmentation = a.segmentation.map(Segmentation::parsed);
            format!("{a:?}")
        })
    }

    /// Records the scanner must read itself: a fallback on one of these is
    /// the speed lost, with no wrong answer to show for it.
    #[test]
    fn the_common_shapes_are_scanned() {
        for text in [
            r#"{"image_id": 1, "category_id": 2, "bbox": [1.5, 2, 3.25, 4], "score": 0.5}"#,
            r#"{"image_id":1,"category_id":2,"segmentation":{"size":[4,5],"counts":"06\\4o"},"score":1e-05}"#,
            r#"{"segmentation": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], []], "area": 12.5, "iscrowd": 0, "image_id": 9, "bbox": [0, 0, 1, 1], "category_id": 1, "id": 12}"#,
            r#"{"image_id": 1, "category_id": 1, "keypoints": [1.5, 2.5, 2], "num_keypoints": 1, "score": 0.30000000000000004}"#,
            "{\n\t\"image_id\" : 7 ,\r\n \"category_id\" : 0 , \"segmentation\" : [ ] , \"keypoints\" : [ ] }",
        ] {
            assert!(scan(text).is_some(), "not scanned: {text}");
            assert_eq!(scan(text), serde(text), "{text}");
        }
    }

    /// A polygon list waits as text only when each of its numbers is one the
    /// exact path reads; the rest are read at load, as before.
    #[test]
    fn only_numbers_the_exact_path_reads_wait() {
        let seg = |value: &str| {
            let text = format!(r#"{{"image_id": 1, "category_id": 2, "segmentation": {value}}},"#);
            annotation(text.as_bytes(), 0).and_then(|(a, _)| a.segmentation)
        };
        for value in [
            "[[1,2,3,4,5,6]]",
            "[[-0.5, 2.25],[3,4]]",
            "[[123456789012345,1]]",
            "[ [1, 2,\n\t3, 4, 5, 6 ] ]",
        ] {
            let Some(Segmentation::PolygonText(text)) = seg(value) else {
                panic!("not deferred: {value}");
            };
            // The text is the list as the file spelled it, from its `[`.
            assert_eq!(text.as_str(), value);
            let read: Vec<Vec<f64>> = serde_json::from_str(text.as_str()).unwrap();
            assert_eq!(read, text.polygons());
        }
        // The last two are an indented file's spelling: more whitespace than
        // numbers, which as text would take several times their memory.
        for value in [
            "[[1e2,3]]",
            "[[1234567890123456,1]]",
            "[[0.1234567890123456]]",
            "[[]]",
            "[\n [10.25, 20.5, 30.75, 40.5, 50.25, 60.5]\n]",
            "[ [\n        1.5,\n        2,\n        3,\n        4\n    ]\n]",
        ] {
            assert!(
                matches!(seg(value), Some(Segmentation::Polygon(_))),
                "deferred: {value}"
            );
        }
    }

    /// One value, in every field, in every spelling: whatever the scanner
    /// reads, serde reads the same, and what serde refuses it leaves alone.
    #[test]
    fn every_scanned_value_is_what_serde_reads() {
        let values = [
            "0",
            "-0",
            "-0.0",
            "00",
            "01",
            "1",
            "-1",
            "1.0",
            "1.",
            ".5",
            "+1",
            "1e3",
            "1E+3",
            "1e",
            "1e-",
            "1e400",
            "-1e400",
            "1e-400",
            "0.1",
            "0.30000000000000004",
            "218.28000000000003",
            "9007199254740991",
            "9007199254740992",
            "9007199254740993",
            "9007199254740993.0",
            "18446744073709551615",
            "18446744073709551616",
            "99999999999999999999999",
            "0.00000000000000000000000000001",
            "123456789012345678.9",
            "1234567890123456789012.5",
            "5e-324",
            "2.2250738585072011e-308",
            "1.7976931348623157e308",
            "4294967295",
            "4294967296",
            "NaN",
            "Infinity",
            "-",
            "null",
            "true",
            "false",
            "\"1\"",
            "\"\"",
            "{}",
            "[]",
            "[[]]",
            "[[], []]",
            "[null]",
            "[[null]]",
            "[1]",
            "[1,2]",
            "[1,2,3]",
            "[1,2,3,4]",
            "[1,2,3,4,5]",
            "[ 1 , 2.5 , 3e0 , -4 ]",
            "[1,2,3,4,]",
            "[,1]",
            "[1 2]",
            "[[1,2,3,4,5,6]]",
            "[[1,2],[3]]",
            "[[1,2] [3]]",
            "[[1,2],3]",
            "[[1,,2]]",
            "[[-]]",
            "[[-1.5,2]]",
            "[[1.]]",
            "[[.5]]",
            "[[01]]",
            "[[1e2,3]]",
            "[[123456789012345,1]]",
            "[[1234567890123456,1]]",
            "[[0.123456789012345678]]",
            "[[1,2],]",
            "[[1,2]",
            "[[]]",
            "[[1],[]]",
            "[ [ 1 , 2 ] , [ 3 , 4 ] ]",
            "[[1,2]]]",
            r#"{"size":[2,3],"counts":"06"}"#,
            r#"{"counts":"06","size":[2,3]}"#,
            r#"{ "size" : [ 2 , 3 ] , "counts" : "a\\\\b\\" }"#,
            r#"{"size":[2,3],"counts":"a\\"}"#,
            r#"{"size":[2,3],"counts":"a\"b"}"#,
            r#"{"size":[2,3],"counts":"a\/b"}"#,
            r#"{"size":[2,3],"counts":"\u0030"}"#,
            r#"{"size":[2,3],"counts":"é"}"#,
            "{\"size\":[2,3],\"counts\":\"a\tb\"}",
            "{\"size\":[2,3],\"counts\":\"a\u{7f}b\"}",
            r#"{"size":[2,3],"counts":[1,2,3]}"#,
            r#"{"size":[2,3],"counts":[]}"#,
            r#"{"counts":[ 0 , 6 ],"size":[2,3]}"#,
            r#"{"size":[2,3],"counts":[1,-2]}"#,
            r#"{"size":[2,3],"counts":[-0]}"#,
            r#"{"size":[2,3],"counts":[1.0]}"#,
            r#"{"size":[2,3],"counts":[1e2]}"#,
            r#"{"size":[2,3],"counts":[01]}"#,
            r#"{"size":[2,3],"counts":[4294967295]}"#,
            r#"{"size":[2,3],"counts":[4294967296]}"#,
            r#"{"size":[2,3],"counts":[1,]}"#,
            r#"{"size":[2,3],"counts":["1"]}"#,
            r#"{"size":[2.0,3],"counts":"06"}"#,
            r#"{"size":[2],"counts":"06"}"#,
            r#"{"size":[2,3,4],"counts":"06"}"#,
            r#"{"size":[2,4294967296],"counts":"06"}"#,
            r#"{"size":[2,3]}"#,
            r#"{"counts":"06"}"#,
            r#"{"h":2,"w":3,"counts":"06"}"#,
            r#"{"size":[2,3],"counts":"06","x":1}"#,
            r#"{"size":[2,3],"size":[2,3],"counts":"06"}"#,
            r#"{"size":[2,3],"counts":""}"#,
        ];
        let fields = [
            "id",
            "image_id",
            "category_id",
            "bbox",
            "area",
            "segmentation",
            "iscrowd",
            "keypoints",
            "num_keypoints",
            "obb",
            "score",
            "is_group_of",
            "caption",
            "sc\\u006fre",
        ];
        let (mut scanned, mut refused) = (0, 0);
        for field in fields {
            for value in values {
                let mut records = vec![
                    format!(r#"{{"{field}": {value}, "image_id": 1, "category_id": 2}}"#),
                    format!(r#"{{"image_id":1,"category_id":2,"{field}":{value}}}"#),
                    format!(
                        r#"{{"{field}": {value}, "{field}": {value}, "image_id": 1, "category_id": 2}}"#
                    ),
                    format!(r#"{{"image_id": 1, "category_id": 2, "{field}": {value},}}"#),
                ];
                if field == "image_id" || field == "category_id" {
                    let other = if field == "image_id" {
                        "category_id"
                    } else {
                        "image_id"
                    };
                    records.push(format!(r#"{{"{field}": {value}, "{other}": 2}}"#));
                    records.push(format!(r#"{{"{field}": {value}}}"#));
                }
                for text in records {
                    match scan(&text) {
                        Some(read) => {
                            scanned += 1;
                            assert_eq!(Some(read), serde(&text), "{text}");
                        }
                        None => refused += 1,
                    }
                }
            }
        }
        // Both sides exercised, or the loop proves nothing.
        assert!(scanned > 150 && refused > 1000, "{scanned} {refused}");
    }

    /// Decimals as files hold them — shortest round-trip, fixed places, and
    /// `float32` widened — read to the same bits as serde's.
    #[test]
    fn numbers_are_the_nearest_f64() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..200_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let x = (state >> 11) as f64 / (1u64 << 53) as f64 * 1000.0 - 200.0;
            for text in [
                format!("{x}"),
                format!("{x:.2}"),
                format!("{x:.17}"),
                format!("{:e}", x * 1e-7),
                format!("{}", f64::from(x as f32)),
            ] {
                let padded = format!("{text} ");
                let mut s = Scanner {
                    bytes: padded.as_bytes(),
                    pos: 0,
                };
                let want: f64 = serde_json::from_str(&text).unwrap();
                assert_eq!(s.number().unwrap().to_bits(), want.to_bits(), "{text}");
                assert_eq!(s.pos, text.len());
            }
        }
    }

    /// A record cut off at any byte is not read: the next block completes it.
    #[test]
    fn a_record_cut_off_is_left_for_the_next_block() {
        let text = r#"{"image_id": 12, "category_id": 2, "bbox": [1.5, 2, 3, 40], "score": 0.25, "segmentation": {"size": [4, 5], "counts": "06\\4"}}"#;
        for end in 0..text.len() {
            assert!(annotation(&text.as_bytes()[..end], 0).is_none(), "{end}");
        }
        assert!(annotation(text.as_bytes(), 0).is_some());
    }
}
