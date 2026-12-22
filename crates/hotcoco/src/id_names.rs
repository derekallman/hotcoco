//! Ids that are text.
//!
//! Every id in the crate is a `u64`, from the loader to the matcher. An id
//! written as text gets one from its text alone, so a ground truth and its
//! predictions, read apart or in two processes, agree on it without meeting.
//! [`IdNames`] holds the texts, to give an id back as it was written.
//!
//! The formats read their ids with [`text_id`], which takes text only inside
//! [`reading`]: a `COCO` read outside it refuses a text id, as it always has.

use std::cell::RefCell;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::convert::ConvertError;
use crate::error::{Error, Result};

/// The bit every text id has. A number that is an id is almost always below
/// it, and always for a column Python can read back as `int64`.
const TEXT: u64 = 1 << 63;

type Texts = FxHashMap<u64, Box<str>>;

/// The texts of ids that were written as text.
///
/// Where the data model gives an id, it is a `u64`, and [`text`](Self::text)
/// says what was written for it: `None` for an id that is a number. The
/// number of a text is a hash of it, the same everywhere, so ids of different
/// datasets compare as their texts do.
///
/// Cloning one is cheap: the texts are shared.
///
/// ```
/// use hotcoco::data::IdNames;
///
/// let mut names = IdNames::new();
/// let id = names.add("n01440764_10026")?;
/// assert_eq!(names.text(id), Some("n01440764_10026"));
/// assert_eq!(names.text(139), None);
/// # Ok::<(), hotcoco::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct IdNames {
    texts: Option<Arc<Texts>>,
}

/// The id of `text`: 63 bits of a hash, and the bit every text id has.
///
/// FNV-1a with the finalizer of MurmurHash3, whose results are fixed. A
/// pickle holds ids beside their texts, so this never changes.
fn id_of(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in text.as_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash = (hash ^ (hash >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash = (hash ^ (hash >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (hash ^ (hash >> 33)) | TEXT
}

/// Two texts with one id: a chance of one in a million for four million ids.
fn clash(a: &str, b: &str) -> Error {
    Error::InvalidInput(format!(
        "the ids {a:?} and {b:?} cannot be told apart: hotcoco gives both the same number. \
         Change one of them"
    ))
}

/// Add `text` to `texts`, and give its id.
fn insert(texts: &mut Texts, text: &str) -> Result<u64> {
    let id = id_of(text);
    match texts.get(&id) {
        Some(known) if **known != *text => Err(clash(known, text)),
        Some(_) => Ok(id),
        None => {
            texts.insert(id, text.into());
            Ok(id)
        }
    }
}

/// Move the texts of `from` into `into`.
fn append(into: &mut Texts, from: Texts) -> Result<()> {
    if into.is_empty() {
        *into = from;
        return Ok(());
    }
    for (id, text) in from {
        match into.get(&id) {
            Some(known) if *known != text => return Err(clash(known, &text)),
            Some(_) => {}
            None => {
                into.insert(id, text);
            }
        }
    }
    Ok(())
}

impl IdNames {
    /// No texts: every id is a number.
    pub fn new() -> Self {
        Self::default()
    }

    fn of(texts: Texts) -> Self {
        IdNames {
            texts: (!texts.is_empty()).then(|| Arc::new(texts)),
        }
    }

    /// The id of `text`, whether or not it was added anywhere.
    pub fn id_of(text: &str) -> u64 {
        id_of(text)
    }

    /// Adds `text`, and gives its id.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` in the unlikely case that another text added
    /// here has the same id.
    pub fn add(&mut self, text: &str) -> Result<u64> {
        insert(Arc::make_mut(self.texts.get_or_insert_default()), text)
    }

    /// Whether every id is a number.
    pub fn is_empty(&self) -> bool {
        self.texts.is_none()
    }

    /// The text `id` was written as, `None` for an id that is a number.
    pub fn text(&self, id: u64) -> Option<&str> {
        if id & TEXT == 0 {
            return None;
        }
        self.texts.as_ref()?.get(&id).map(|text| &**text)
    }

    /// `id` as a message shows it: the number, or the text in quotes.
    pub fn show(&self, id: u64) -> impl fmt::Display + '_ {
        Shown { names: self, id }
    }

    /// Adds the texts of `other`.
    ///
    /// # Errors
    ///
    /// Those of [`add`](Self::add).
    pub fn join(&mut self, other: &IdNames) -> Result<()> {
        let Some(theirs) = &other.texts else {
            return Ok(());
        };
        match &mut self.texts {
            None => self.texts = Some(Arc::clone(theirs)),
            Some(ours) if Arc::ptr_eq(ours, theirs) => {}
            Some(ours) => append(Arc::make_mut(ours), Texts::clone(theirs))?,
        }
        Ok(())
    }

    /// Adds the texts `other` has of `ids`. For a few ids of a large dataset,
    /// this reads those ids and not the dataset's every text.
    pub(crate) fn join_some(
        &mut self,
        other: &IdNames,
        ids: impl IntoIterator<Item = u64>,
    ) -> Result<()> {
        let shared = match (&self.texts, &other.texts) {
            (_, None) => return Ok(()),
            (None, Some(_)) => return self.join(other),
            (Some(ours), Some(theirs)) => Arc::ptr_eq(ours, theirs),
        };
        if !shared {
            // The rows of one image follow each other.
            let mut last = None;
            for id in ids {
                if last.replace(id) == Some(id) {
                    continue;
                }
                match (self.text(id), other.text(id)) {
                    (None, Some(text)) => {
                        self.add(text)?;
                    }
                    (Some(a), Some(b)) if a != b => return Err(clash(a, b)),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The texts of `ids` alone: what a part of a dataset is pickled with.
    pub(crate) fn only(&self, ids: impl IntoIterator<Item = u64>) -> IdNames {
        let Some(texts) = &self.texts else {
            return Self::default();
        };
        let mut kept = Texts::default();
        for id in ids {
            if let Some(text) = texts.get(&id) {
                kept.entry(id).or_insert_with(|| text.clone());
            }
        }
        Self::of(kept)
    }

    /// Sorts `ids`: numbers by value, and texts as text. That is the order an
    /// evaluation takes images in, and so what ranks two equal scores.
    pub fn sort(&self, ids: &mut [u64]) {
        if self.is_empty() {
            ids.sort_unstable();
            return;
        }
        // Texts come after the numbers data has, and before the ones a class
        // hierarchy counts down from the largest, for its groups.
        let key = |id: u64| {
            let text = self.text(id);
            (text.is_none() && id & TEXT != 0, text, id)
        };
        ids.sort_by(|&a, &b| key(a).cmp(&key(b)));
    }

    /// An error when `ids`, the column `what`, are not all numbers or all
    /// text. `1` and `"1"` are two ids, so a column with both is a mistake
    /// that would leave rows without their image.
    pub(crate) fn check_one_kind(
        &self,
        what: &str,
        ids: impl IntoIterator<Item = u64>,
    ) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        let mut ids = ids.into_iter();
        let Some(first) = ids.next() else {
            return Ok(());
        };
        let is_text = self.text(first).is_some();
        match ids.find(|&id| self.text(id).is_some() != is_text) {
            Some(other) => Err(Error::InvalidInput(format!(
                "{what} are numbers and text, such as {} and {}: use one or the other",
                self.show(first),
                self.show(other)
            ))),
            None => Ok(()),
        }
    }

    /// `message`, with each id of a text shown as the text, in quotes.
    ///
    /// The engine knows ids as numbers and says them so. A number of 19 or 20
    /// digits that is the id of a text here is one it said.
    pub fn tell(&self, message: String) -> String {
        if self.is_empty() {
            return message;
        }
        let mut out = String::with_capacity(message.len());
        let mut rest = message.as_str();
        while let Some(start) = rest.find(|c: char| c.is_ascii_digit()) {
            let end = rest[start..]
                .find(|c: char| !c.is_ascii_digit())
                .map_or(rest.len(), |len| start + len);
            out.push_str(&rest[..start]);
            let digits = &rest[start..end];
            match digits.parse().ok().filter(|&id| self.text(id).is_some()) {
                Some(id) => out.push_str(&self.show(id).to_string()),
                None => out.push_str(digits),
            }
            rest = &rest[end..];
        }
        out.push_str(rest);
        out
    }

    /// `error`, its message as [`tell`](Self::tell) has it.
    pub(crate) fn tell_error(&self, error: Error) -> Error {
        match error {
            Error::InvalidInput(message) => Error::InvalidInput(self.tell(message)),
            Error::InvalidState(message) => Error::InvalidState(self.tell(message)),
            Error::Convert(
                e
                @ (ConvertError::MissingImageDimensions(_) | ConvertError::UnknownCategory { .. }),
            ) if !self.is_empty() => Error::InvalidInput(self.tell(e.to_string())),
            other => other,
        }
    }

    /// `id` as a file holds it.
    pub(crate) fn written(&self, id: u64) -> WrittenId<'_> {
        match self.text(id) {
            Some(text) => WrittenId::Text(text),
            None => WrittenId::Number(id),
        }
    }

    /// The name an unnamed class with label `id` gets.
    pub(crate) fn placeholder(&self, id: u64) -> String {
        match self.text(id) {
            Some(text) => text.to_owned(),
            None => crate::types::placeholder_cat_name(id),
        }
    }
}

struct Shown<'a> {
    names: &'a IdNames,
    id: u64,
}

impl fmt::Display for Shown<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.names.text(self.id) {
            Some(text) => write!(f, "{text:?}"),
            None => write!(f, "{}", self.id),
        }
    }
}

/// An id as a file holds it: a number or a string.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(untagged)]
pub(crate) enum WrittenId<'a> {
    Number(u64),
    Text(&'a str),
}

/// A list of ids as a file holds it.
pub(crate) struct WrittenIds<'a> {
    pub(crate) names: &'a IdNames,
    pub(crate) ids: &'a [u64],
}

impl Serialize for WrittenIds<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(self.ids.iter().map(|&id| self.names.written(id)))
    }
}

/// Written as the texts alone, in order: the ids are worked out again.
impl Serialize for IdNames {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut texts: Vec<&str> = (self.texts.iter())
            .flat_map(|texts| texts.values().map(|text| &**text))
            .collect();
        texts.sort_unstable();
        texts.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for IdNames {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let mut texts = Texts::default();
        for text in Vec::<String>::deserialize(deserializer)? {
            insert(&mut texts, &text).map_err(serde::de::Error::custom)?;
        }
        Ok(Self::of(texts))
    }
}

/// What the threads of one read have met.
#[derive(Default)]
struct Met {
    texts: Texts,
    /// Two of them have one id.
    clash: Option<Error>,
}

thread_local! {
    /// The texts this thread has met in the read it is in, `None` outside one.
    static READING: RefCell<Option<Texts>> = const { RefCell::new(None) };
}

/// A read that takes text ids, to be entered on each thread that takes part.
#[derive(Clone)]
pub(crate) struct Reading(Option<Arc<Mutex<Met>>>);

thread_local! {
    static CURRENT: RefCell<Reading> = const { RefCell::new(Reading(None)) };
}

impl Reading {
    /// The read this thread is in, for the threads it hands work to.
    pub(crate) fn current() -> Self {
        CURRENT.with_borrow(Reading::clone)
    }

    /// Runs `read` as a part of this read, on whichever thread this is.
    pub(crate) fn enter<T>(&self, read: impl FnOnce() -> T) -> T {
        /// Puts back what the thread was in, after a panic too.
        struct Restore(Option<(Reading, Option<Texts>)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                if let Some((current, met)) = self.0.take() {
                    CURRENT.set(current);
                    READING.set(met);
                }
            }
        }
        let texts = self.0.as_ref().map(|_| Texts::default());
        let restore = Restore(Some((
            CURRENT.replace(self.clone()),
            READING.replace(texts),
        )));
        let out = read();
        let texts = READING.take().unwrap_or_default();
        drop(restore);
        if let (Some(met), false) = (&self.0, texts.is_empty()) {
            let mut met = met.lock().unwrap_or_else(PoisonError::into_inner);
            if let Err(e) = append(&mut met.texts, texts) {
                met.clash = Some(e);
            }
        }
        out
    }
}

/// Runs `read`, in which an id may be text, and gives the texts it met.
///
/// # Errors
///
/// `Error::InvalidInput` when two of the texts have one id.
pub(crate) fn reading<T>(read: impl FnOnce() -> Result<T>) -> Result<(T, IdNames)> {
    let met = Arc::new(Mutex::new(Met::default()));
    let out = Reading(Some(Arc::clone(&met))).enter(read)?;
    let met = std::mem::take(&mut *met.lock().unwrap_or_else(PoisonError::into_inner));
    match met.clash {
        Some(e) => Err(e),
        None => Ok((out, IdNames::of(met.texts))),
    }
}

/// The id of `text` met in a read that takes text ids, `None` in one that
/// does not.
pub(crate) fn text_id(text: &str) -> Option<Result<u64>> {
    READING.with_borrow_mut(|texts| texts.as_mut().map(|texts| insert(texts, text)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A pickle holds these beside their texts.
    #[test]
    fn the_id_of_a_text_never_changes() {
        assert_eq!(id_of(""), 0xefd0_1f60_ba99_2926);
        assert_eq!(id_of("a"), 0x82a2_a958_a9be_ce5b);
        assert_eq!(id_of("/m/01g317"), 0xced6_56c1_4e84_ae7e);
    }

    /// No two texts with one id are known, so one is made up: each thread of a
    /// read meets its own text under the id of `"a"`.
    #[test]
    fn two_texts_with_one_id_are_an_error_wherever_they_meet() {
        let known = |text: &str| Texts::from_iter([(id_of("a"), text.into())]);
        let refused = |result: Result<()>| {
            let message = result.unwrap_err().to_string();
            assert!(message.contains("cannot be told apart"), "{message}");
        };
        refused(insert(&mut known("b"), "a").map(drop));
        refused(IdNames::of(known("b")).join(&IdNames::of(known("a"))));
        let ids = [id_of("a")];
        refused(IdNames::of(known("b")).join_some(&IdNames::of(known("a")), ids));
        refused(
            reading(|| {
                let current = Reading::current();
                std::thread::scope(|threads| {
                    for text in ["a", "b"] {
                        let current = &current;
                        threads.spawn(move || {
                            current.enter(|| READING.set(Some(known(text))));
                        });
                    }
                });
                Ok(())
            })
            .map(drop),
        );
    }
}
