//! What JavaScript can call. WebAssembly functions only pass numbers, so bytes
//! go in through [`input`] and results come out through [`hits`].
//!
//! A failure panics, which JavaScript sees as an exception.

use std::cell::RefCell;

use crate::Searcher;

#[derive(Default)]
struct State {
    input: Vec<u8>,
    vocab: Vec<u8>,
    model: Vec<u8>,
    searcher: Option<Searcher>,
    vector: Vec<f32>,
    /// Id and similarity of each result, one after the other.
    hits: Vec<[u8; 4]>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(f)
}

/// Makes room for `len` bytes and returns where to write them. The next call
/// uses them.
#[unsafe(no_mangle)]
extern "C" fn input(len: usize) -> *mut u8 {
    with(|state| {
        state.input = vec![0; len];
        state.input.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
extern "C" fn set_vocab() {
    with(|state| state.vocab = std::mem::take(&mut state.input));
}

#[unsafe(no_mangle)]
extern "C" fn set_model() {
    with(|state| state.model = std::mem::take(&mut state.input));
}

/// Takes the index and gets ready to search, once the other two are set.
#[unsafe(no_mangle)]
extern "C" fn start() {
    with(|state| {
        let index = std::mem::take(&mut state.input);
        let model = std::mem::take(&mut state.model);
        let vocab = String::from_utf8(std::mem::take(&mut state.vocab)).unwrap();
        state.searcher = Some(Searcher::new(&vocab, &model, &index).unwrap());
    });
}

/// Turns a search into a vector for [`search`].
#[unsafe(no_mangle)]
extern "C" fn embed() {
    with(|state| {
        let text = str::from_utf8(&state.input).unwrap();
        state.vector = state.searcher.as_ref().unwrap().embed(text);
    });
}

/// Finds the nearest sentences and returns how many there are.
#[unsafe(no_mangle)]
extern "C" fn search() -> usize {
    with(|state| {
        let hits = state.searcher.as_ref().unwrap().search(&state.vector);
        let hits = hits.unwrap();
        let pairs = hits.iter().map(|&(id, distance)| {
            let similarity = 1.0 - distance;
            [id.to_le_bytes(), similarity.to_le_bytes()]
        });
        state.hits = pairs.flatten().collect();
        hits.len()
    })
}

/// Where the results are: a `u32` line number and an `f32` similarity each.
#[unsafe(no_mangle)]
extern "C" fn hits() -> *const [u8; 4] {
    with(|state| state.hits.as_ptr())
}
