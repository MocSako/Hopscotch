//! Splits text into the word pieces that the language model knows.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// BERT's lowercase WordPiece tokenizer.
///
/// Unlike the original, it does not put spaces around Chinese characters,
/// since the demo's sentences are in English.
pub struct Tokenizer {
    ids: HashMap<String, u32>,
    unknown: u32,
    start: u32,
    end: u32,
}

impl Tokenizer {
    /// Reads a `vocab.txt`, where a piece's line number is its id. Pieces that
    /// continue a word start with `##`.
    pub fn new(vocab: &str) -> Result<Self, String> {
        let ids: HashMap<String, u32> = vocab.lines().map(String::from).zip(0..).collect();
        let special = |piece: &str| {
            let id = ids.get(piece).copied();
            id.ok_or_else(|| format!("the vocabulary has no {piece}"))
        };
        Ok(Tokenizer {
            unknown: special("[UNK]")?,
            start: special("[CLS]")?,
            end: special("[SEP]")?,
            ids,
        })
    }

    /// The ids of the text's pieces between a start and an end marker, `max`
    /// at most.
    pub fn encode(&self, text: &str, max: usize) -> Vec<u32> {
        let mut ids = vec![self.start];
        for word in words(text) {
            ids.extend(self.pieces(&word));
        }
        ids.truncate(max - 1);
        ids.push(self.end);
        ids
    }

    /// Splits a word into the longest pieces that fit, from left to right.
    fn pieces(&self, word: &str) -> Vec<u32> {
        let mut pieces = Vec::new();
        let mut rest = word.to_string();
        let mut prefix = 0;
        while rest.len() > prefix {
            let ends = rest.char_indices().map(|(at, c)| at + c.len_utf8());
            let mut longest_first = ends.filter(|&end| end > prefix).rev();
            let found = longest_first.find_map(|end| Some((end, *self.ids.get(&rest[..end])?)));
            let Some((end, id)) = found else {
                return vec![self.unknown];
            };
            pieces.push(id);
            rest = format!("##{}", &rest[end..]);
            prefix = 2;
        }
        pieces
    }
}

/// Lowercase words without accents. Every punctuation mark is its own word.
fn words(text: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let is_accent = |c: &char| c.general_category() == GeneralCategory::NonspacingMark;
    for c in text.to_lowercase().nfd().filter(|c| !is_accent(c)) {
        if c.is_whitespace() || c.is_control() {
            words.push(String::new());
        } else if is_punctuation(c) {
            words.extend([c.to_string(), String::new()]);
        } else if let Some(word) = words.last_mut() {
            word.push(c);
        }
    }
    words.retain(|word| !word.is_empty());
    words
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || c.general_category_group() == GeneralCategoryGroup::Punctuation
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: &str = "[UNK]\n[CLS]\n[SEP]\ncafe\nplay\n##ing\n##s\n'\ns\n!";

    fn encode(text: &str) -> Vec<u32> {
        Tokenizer::new(VOCAB).unwrap().encode(text, 16)
    }

    #[test]
    fn splits_a_word_into_its_longest_pieces() {
        assert_eq!(encode("playing plays"), [1, 4, 5, 4, 6, 2]);
    }

    #[test]
    fn ignores_case_accents_and_spacing() {
        assert_eq!(encode("  CAFÉ\tCafe\u{301} "), [1, 3, 3, 2]);
    }

    #[test]
    fn punctuation_is_split_off() {
        assert_eq!(encode("play's!!"), [1, 4, 7, 8, 9, 9, 2]);
    }

    #[test]
    fn a_word_with_an_unknown_part_is_unknown() {
        assert_eq!(encode("player 日本 play"), [1, 0, 0, 4, 2]);
    }

    #[test]
    fn long_text_is_cut_before_the_end_marker() {
        let tokenizer = Tokenizer::new(VOCAB).unwrap();
        assert_eq!(tokenizer.encode("play play play", 3), [1, 4, 2]);
    }

    #[test]
    fn empty_text_has_only_the_markers() {
        assert_eq!(encode(" "), [1, 2]);
    }

    #[test]
    fn a_vocabulary_needs_the_special_pieces() {
        assert!(Tokenizer::new("[UNK]\n[CLS]\nplay").is_err());
    }
}
