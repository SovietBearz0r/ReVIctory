//! Opt-in, thread-local timings for an offline shader translation.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Timing {
    pub calls: usize,
    pub elapsed: Duration,
}

#[derive(Default)]
pub struct Profile {
    pub stages: BTreeMap<&'static str, Timing>,
    pub instructions: usize,
    lazy_decoder: bool,
    merge_entry: bool,
}

thread_local! {
    static ACTIVE: RefCell<Option<Profile>> = const { RefCell::new(None) };
}

/// Collect timings from one operation. Nested profiles are unsupported.
pub fn collect<T>(lazy_decoder: bool, merge_entry: bool, run: impl FnOnce() -> T) -> (T, Profile) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|active| {
                active.borrow_mut().take();
            });
        }
    }

    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        assert!(active.is_none(), "nested translation profile");
        *active = Some(Profile {
            lazy_decoder,
            merge_entry,
            ..Profile::default()
        });
    });
    let _reset = Reset;
    let result = run();
    let profile = ACTIVE.with(|active| active.borrow_mut().take().expect("active profile"));
    (result, profile)
}

pub fn decoder() -> Option<bool> {
    ACTIVE.with(|active| active.borrow().as_ref().map(|p| p.lazy_decoder))
}

pub(crate) fn merge_entry() -> bool {
    ACTIVE.with(|active| {
        active
            .borrow()
            .as_ref()
            .is_none_or(|profile| profile.merge_entry)
    })
}

pub fn instructions(count: usize) {
    ACTIVE.with(|active| {
        if let Some(profile) = active.borrow_mut().as_mut() {
            profile.instructions = profile.instructions.max(count);
        }
    });
}

pub struct Span(Option<(&'static str, Instant)>);

pub fn span(name: &'static str) -> Span {
    Span(ACTIVE.with(|active| active.borrow().is_some().then(|| (name, Instant::now()))))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((name, start)) = self.0 {
            let elapsed = start.elapsed();
            ACTIVE.with(|active| {
                if let Some(profile) = active.borrow_mut().as_mut() {
                    let timing = profile.stages.entry(name).or_default();
                    timing.calls += 1;
                    timing.elapsed += elapsed;
                }
            });
        }
    }
}
