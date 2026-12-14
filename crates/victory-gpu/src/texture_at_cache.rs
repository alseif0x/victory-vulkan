//! Bounded per-thread lookup adapted from VODKA v0.7.1 (Bud-Open, LarpCity #1279,
//! 1b3a83d589b9 via ka1qux/clancy-larp 072268e50d1a). Opt in with
//! `VICTORY_TEXTURE_AT_CACHE=1` or `LARP_TEXTURE_AT_CACHE=1` (default off for A/B).
//!
//! Only [`super::PLACED_TEXTURES`] qualifies. Verified strictly append-only across
//! `resource.rs` (entries are never evicted or freed for the run; host texture copies
//! may be retired and re-created on the same stable `Resource` identity). Dynamic
//! title-owned textures returned by `crate::texture::host_written_like` are checked
//! BEFORE this cache and are never inserted here.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use super::This;

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes(c.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

fn requested(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        let s = raw.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

fn requested_from(victory: Option<&str>, larp: Option<&str>) -> bool {
    requested(victory.or(larp))
}

#[cfg(windows)]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let victory = std::env::var("VICTORY_TEXTURE_AT_CACHE").ok();
        let larp = std::env::var("LARP_TEXTURE_AT_CACHE").ok();
        requested_from(victory.as_deref(), larp.as_deref())
    })
}

type Entries = FastMap<(u64, [u32; 14]), This>;
const LIMIT: usize = 16_384;

thread_local! {
    static LOCAL: RefCell<Entries> = RefCell::new(Entries::default());
}

pub(super) fn lookup(
    address: u64,
    key: &[u32; 14],
    table: impl FnOnce(u64, &[u32; 14]) -> Option<This>,
) -> Option<This> {
    // If thread-local storage is being torn down, use the shared table alone.
    if let Ok(Some(found)) = LOCAL.try_with(|map| map.borrow().get(&(address, *key)).copied()) {
        return Some(found);
    }
    // Drop the borrow before going through the driver and creation callbacks.
    // Publish only once all initialization under the table lock has finished.
    let found = table(address, key)?;
    if !found.is_null() {
        let _ = LOCAL.try_with(|map| {
            let mut map = map.borrow_mut();
            if map.len() >= LIMIT {
                map.clear();
            }
            map.insert((address, *key), found);
        });
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::placed_desc_key;

    #[test]
    fn explicit_opt_in_only_and_victory_precedence() {
        for off in [
            None,
            Some(""),
            Some("off"),
            Some("0"),
            Some("false"),
            Some("typo"),
        ] {
            assert!(!requested(off));
        }
        for on in [" 1 ", "ON", "True"] {
            assert!(requested(Some(on)));
        }
        assert!(requested_from(Some("1"), None));
        assert!(requested_from(None, Some("1")));
        assert!(!requested_from(Some("0"), Some("1")));
        assert!(!requested_from(None, None));
    }

    #[test]
    fn canonical_hits_retry_failures_and_distinguish_address_and_description() {
        // Use a fresh TLS lifetime for synthetic identities that must never
        // escape into another test. No pointer in these tests is dereferenced.
        std::thread::spawn(|| {
            let first: This = std::ptr::without_provenance(0x1000);
            let other: This = std::ptr::without_provenance(0x2000);
            let mut desc = [3; 14];
            let key = placed_desc_key(&desc);
            assert_eq!(lookup(7, &key, |_, _| None), None);
            assert_eq!(
                lookup(7, &key, |_, _| Some(std::ptr::null())),
                Some(std::ptr::null())
            );
            assert_eq!(lookup(7, &key, |_, _| Some(first)), Some(first));
            desc[1] = 8;
            desc[13] = 9;
            assert_eq!(
                lookup(7, &placed_desc_key(&desc), |_, _| unreachable!()),
                Some(first)
            );
            assert_eq!(lookup(8, &key, |_, _| Some(other)), Some(other));
            desc[2] += 1;
            assert_eq!(
                lookup(7, &placed_desc_key(&desc), |_, _| Some(other)),
                Some(other)
            );
        })
        .join()
        .unwrap();
    }

    #[test]
    fn misses_allow_nested_lookup_and_remain_bounded() {
        std::thread::spawn(|| {
            let key = [0; 14];
            let id: This = std::ptr::without_provenance(0x1000);
            let nested = lookup(1, &key, |_, _| lookup(2, &key, |_, _| Some(id)));
            assert_eq!(nested, Some(id));
            for addr in 3..=LIMIT as u64 {
                assert_eq!(lookup(addr, &key, |_, _| Some(id)), Some(id));
            }
            LOCAL.with(|map| assert_eq!(map.borrow().len(), LIMIT));
            assert_eq!(lookup(0, &key, |_, _| Some(id)), Some(id));
            LOCAL.with(|map| assert_eq!(map.borrow().len(), 1));
            assert_eq!(lookup(1, &key, |_, _| None), None);
        })
        .join()
        .unwrap();
    }
}
