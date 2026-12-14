//! What the translator fingerprint (`build.rs`) reads of a file. Shared by the build
//! script and, for its tests, `src/shader_cache.rs`, so both see one definition.

use std::collections::{BTreeMap, BTreeSet};

/// Rust source without its comments, trailing spaces and blank lines.
/// Strings, raw strings, raw identifiers, char and byte literals and lifetimes are kept
/// as they are.
pub(crate) fn code(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            // A line comment runs to the end of the line (the newline is kept).
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            // Block comments nest.
            let mut depth = 0;
            while i < b.len() {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            out.push(b' ');
        } else if c == b'r' && matches!(b.get(i + 1), Some(b'"' | b'#')) && !ident(b, i) {
            // A raw string (`r"..."`, `r#"..."#`, also after a `b`), or a raw identifier
            // (`r#type`), which is no string and is kept as it is.
            let start = i;
            i += 1;
            let mut hashes = 0;
            while b.get(i) == Some(&b'#') {
                hashes += 1;
                i += 1;
            }
            if b.get(i) != Some(&b'"') {
                out.extend_from_slice(&b[start..i]);
                continue;
            }
            i += 1;
            while i < b.len() {
                if b[i] == b'"'
                    && b[i + 1..]
                        .iter()
                        .take(hashes)
                        .filter(|&&h| h == b'#')
                        .count()
                        == hashes
                {
                    i += 1 + hashes;
                    break;
                }
                i += 1;
            }
            out.extend_from_slice(&b[start..i.min(b.len())]);
        } else if c == b'"' {
            let start = i;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
            out.extend_from_slice(&b[start..i.min(b.len())]);
        } else if c == b'\'' {
            // A char literal ('x', '\n', '\u{..}'), or a lifetime ('a).
            let start = i;
            let end = if b.get(i + 1) == Some(&b'\\') {
                b.get(i + 3..)
                    .and_then(|r| r.iter().position(|&x| x == b'\''))
                    .map(|p| i + 4 + p)
            } else {
                let len = text[i + 1..].chars().next().map_or(1, char::len_utf8);
                (b.get(i + 1 + len) == Some(&b'\'')).then_some(i + 2 + len)
            };
            i = end.unwrap_or(i + 1);
            out.extend_from_slice(&b[start..i.min(b.len())]);
        } else {
            out.push(c);
            i += 1;
        }
    }
    let text = String::from_utf8_lossy(&out);
    let mut kept = String::with_capacity(text.len());
    for line in text.lines().map(str::trim_end).filter(|l| !l.is_empty()) {
        kept.push_str(line);
        kept.push('\n');
    }
    kept
}

/// Whether the `r` at `i` ends an identifier (`bar"`) rather than starting a raw string
/// (`r"`, `br"`).
fn ident(b: &[u8], i: usize) -> bool {
    let word = |j: usize| b[j].is_ascii_alphanumeric() || b[j] == b'_';
    match i {
        0 => false,
        1 => b[0] != b'b' && word(0),
        _ if b[i - 1] == b'b' => word(i - 2),
        _ => word(i - 1),
    }
}

/// The `Cargo.lock` entries of `root` and everything it depends on.
pub(crate) fn locked(lock: &str, root: &str) -> String {
    let mut packages: BTreeMap<String, String> = BTreeMap::new();
    let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for block in lock.split("[[package]]").skip(1) {
        let block = block.split("\n[").next().unwrap_or(block).trim();
        let Some(name) = block.lines().find_map(|l| l.strip_prefix("name = ")) else {
            continue;
        };
        let name = name.trim_matches('"').to_string();
        let mut list = Vec::new();
        if let Some(rest) = block.split("dependencies = [").nth(1) {
            for dep in rest.split(']').next().unwrap_or("").split(',') {
                let dep = dep.trim().trim_matches('"');
                if let Some(dep) = dep.split(' ').next().filter(|d| !d.is_empty()) {
                    list.push(dep.to_string());
                }
            }
        }
        // A name locked twice (two versions) keeps both entries.
        packages.entry(name.clone()).or_default().push_str(block);
        deps.entry(name).or_default().extend(list);
    }
    let mut seen = BTreeSet::new();
    let mut todo = vec![root.to_string()];
    while let Some(name) = todo.pop() {
        if seen.insert(name.clone()) {
            todo.extend(deps.get(&name).into_iter().flatten().cloned());
        }
    }
    seen.iter()
        .filter_map(|n| packages.get(n))
        .map(|b| format!("{b}\n"))
        .collect()
}

/// `code` without its test modules (`#[cfg(test)] mod name { .. }`). A block whose end is
/// not found is kept: a wrong guess here would hide a translator change from the
/// fingerprint, so the doubtful case costs a translation, never a stale one.
pub(crate) fn untested(code: &str) -> String {
    let lines: Vec<&str> = code.lines().collect();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    while i < lines.len() {
        let open = test_cfg(lines[i].trim())
            && lines
                .get(i + 1)
                .is_some_and(|l| l.trim_start().starts_with("mod ") && l.ends_with('{'));
        if open && let Some(end) = block_end(&lines[i + 1..]) {
            i += 2 + end;
            continue;
        }
        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

/// The line of `lines` that closes the brace the first one opens, when it ends the line.
fn block_end(lines: &[&str]) -> Option<usize> {
    let mut depth = 0i32;
    for (n, line) in lines.iter().enumerate() {
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return (i + 1 == b.len()).then_some(n);
                    }
                }
                // Strings and char literals may hold braces. One that runs over lines
                // or is raw is not followed: give up.
                b'"' => {
                    if i > 0 && matches!(b[i - 1], b'r' | b'#') {
                        return None;
                    }
                    i += 1;
                    while i < b.len() && b[i] != b'"' {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                    if i >= b.len() {
                        return None;
                    }
                }
                b'\'' if b.get(i + 2) == Some(&b'\'') => i += 2,
                b'\'' if b.get(i + 1) == Some(&b'\\') => {
                    i += 2 + b.get(i + 3..)?.iter().position(|&x| x == b'\'')? + 1;
                }
                _ => {}
            }
            i += 1;
        }
    }
    None
}

/// Whether a `#[cfg(..)]` line keeps what follows out of every build but tests: `test`
/// as a whole word (not `latest` or `testing`), as `test` or `all(test, windows)`; not
/// `any(test, ..)` or `not(test)`.
fn test_cfg(line: &str) -> bool {
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = line.as_bytes();
    let has_test = line
        .match_indices("test")
        .any(|(at, _)| (at == 0 || !word(b[at - 1])) && b.get(at + 4).is_none_or(|&c| !word(c)));
    line.starts_with("#[cfg(") && has_test && !line.contains("any(") && !line.contains("not(")
}

/// Whether the `mod` line of the file at `path` (in its folder's `mod.rs` or `lib.rs`) is
/// behind a `cfg` that needs `test`.
pub(crate) fn tests_only(path: &std::path::Path) -> bool {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    ["mod.rs", "lib.rs"].iter().any(|parent| {
        let text = std::fs::read_to_string(dir.join(parent)).unwrap_or_default();
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        lines
            .windows(2)
            .any(|w| w[1] == format!("mod {stem};") && test_cfg(w[0]))
    })
}

/// Whether `rel_unix` (path relative to `victory-shader/src`, forward-slash separated)
/// is a per-hash shader rule data table (`emit/by_hash/*.rs` or `emit/sites/table.rs`).
///
/// Changes to these files are scoped to the individual shader hashes they name rather
/// than invalidating the global `VICTORY_TRANSLATOR` fingerprint for all ~3,200 shaders.
pub(crate) fn is_scoped_rule_table(rel_unix: &str) -> bool {
    rel_unix == "emit/sites/table.rs"
        || (rel_unix.starts_with("emit/by_hash/") && rel_unix.ends_with(".rs"))
}

/// Parsed per-hash rule data from a single comment-stripped table file.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ScopedTable {
    /// Per-64-bit-hash normalized entry code snippets found in the table's top-level slice.
    pub entries: BTreeMap<u64, Vec<String>>,
    /// Any code outside the top-level entry slice (e.g. file-local helper `const` arrays
    /// in `by_hash/code.rs`, or the entire file for shared helper tables like `defrag_scan.rs`).
    pub prelude: String,
}

/// Parses a comment-stripped (`code(&text)`) Rust data-table file into per-hash entries.
pub(crate) fn parse_scoped_table(stripped: &str) -> ScopedTable {
    let Some((slice_open, slice_close)) = find_last_top_level_slice(stripped) else {
        return ScopedTable {
            entries: BTreeMap::new(),
            prelude: normalize_ws(stripped),
        };
    };
    let prelude_raw = format!("{}\n{}", &stripped[..slice_open], &stripped[slice_close + 1..]);
    let prelude = normalize_ws(&prelude_raw);
    let body = &stripped[slice_open + 2..slice_close];
    let mut entries: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for raw_item in split_top_level_commas(body) {
        let item = normalize_ws(raw_item);
        if item.is_empty() {
            continue;
        }
        let hashes = extract_hashes_from_entry(&item);
        for h in hashes {
            entries.entry(h).or_default().push(item.clone());
        }
    }
    if entries.is_empty() {
        return ScopedTable {
            entries,
            prelude: normalize_ws(stripped),
        };
    }
    ScopedTable { entries, prelude }
}

/// Computes canonical per-hash rule digests from `(rel_unix_path, stripped_code)` pairs.
///
/// The resulting list is sorted by `u64` hash for O(log N) binary search at runtime.
/// Entry order within a file and comments/blank lines do not affect any digest; editing,
/// adding, or removing a rule for one hash changes only that hash's digest. Sibling
/// `include!("...")` fragments (e.g. `fog_tile_bounds.rs` included by `code.rs`) are
/// expanded into the referencing entry so editing a fragment invalidates only the hash(es)
/// that reference it rather than every entry in `BY_HASH_RULES`.
pub(crate) fn compute_scoped_rule_digests(files: &[(String, String)]) -> Vec<(u64, [u8; 32])> {
    let by_rel: BTreeMap<&str, &str> = files
        .iter()
        .map(|(rel, text)| (rel.as_str(), text.as_str()))
        .collect();
    let mut inlined: BTreeSet<String> = BTreeSet::new();
    let expanded: Vec<(&str, String)> = files
        .iter()
        .map(|(rel, text)| {
            let mut stack = BTreeSet::new();
            stack.insert(rel.clone());
            let body = inline_sibling_includes(rel, text, &by_rel, &mut inlined, &mut stack);
            (rel.as_str(), body)
        })
        .collect();

    let mut shared_helpers: Vec<(&str, String)> = Vec::new();
    let mut per_hash: BTreeMap<u64, Vec<(&str, String, String)>> = BTreeMap::new();

    for (rel, stripped) in &expanded {
        let parsed = parse_scoped_table(stripped);
        if parsed.entries.is_empty() {
            if !parsed.prelude.is_empty() && !inlined.contains(*rel) {
                shared_helpers.push((*rel, parsed.prelude));
            }
            continue;
        }
        for (h, items) in parsed.entries {
            let slot = per_hash.entry(h).or_default();
            for item in items {
                slot.push((*rel, parsed.prelude.clone(), item));
            }
        }
    }

    shared_helpers.sort();
    let mut shared_hash = blake3::Hasher::new();
    for (rel, content) in &shared_helpers {
        shared_hash.update(rel.as_bytes());
        shared_hash.update(&[0]);
        shared_hash.update(&(content.len() as u64).to_le_bytes());
        shared_hash.update(content.as_bytes());
    }
    let shared_digest = *shared_hash.finalize().as_bytes();

    per_hash
        .into_iter()
        .map(|(h, mut items)| {
            items.sort();
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"victory-scoped-by-hash-v1\0");
            hasher.update(&h.to_le_bytes());
            if !shared_helpers.is_empty() {
                hasher.update(&shared_digest);
            }
            for (rel, prelude, item) in items {
                hasher.update(rel.as_bytes());
                hasher.update(&[0]);
                hasher.update(&(prelude.len() as u64).to_le_bytes());
                hasher.update(prelude.as_bytes());
                hasher.update(&(item.len() as u64).to_le_bytes());
                hasher.update(item.as_bytes());
            }
            (h, *hasher.finalize().as_bytes())
        })
        .collect()
}

/// Expands `include!("sibling.rs")` calls whose target exists in `by_rel` within the same
/// directory as `rel`, recording expanded targets in `inlined` so they do not spill into
/// `shared_helpers`.
fn inline_sibling_includes(
    rel: &str,
    text: &str,
    by_rel: &BTreeMap<&str, &str>,
    inlined: &mut BTreeSet<String>,
    stack: &mut BTreeSet<String>,
) -> String {
    let dir = rel.rsplit_once('/').map_or("", |(d, _)| d);
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' {
            let end = skip_string(b, i);
            out.push_str(&text[i..end]);
            i = end;
            continue;
        }
        if b[i] == b'\'' {
            let end = skip_char_or_lifetime(b, i);
            out.push_str(&text[i..end]);
            i = end;
            continue;
        }
        if text[i..].starts_with("include!")
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
        {
            let mut j = i + "include!".len();
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if b.get(j) == Some(&b'(') {
                j += 1;
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if b.get(j) == Some(&b'"') {
                    let str_end = skip_string(b, j);
                    let mut k = str_end;
                    while k < b.len() && b[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if b.get(k) == Some(&b')') && str_end >= j + 2 {
                        let name = &text[j + 1..str_end - 1];
                        let target = if dir.is_empty() {
                            name.to_string()
                        } else {
                            format!("{dir}/{name}")
                        };
                        if let Some(&child) = by_rel.get(target.as_str())
                            && stack.insert(target.clone())
                        {
                            inlined.insert(target.clone());
                            let expanded =
                                inline_sibling_includes(&target, child, by_rel, inlined, stack);
                            stack.remove(&target);
                            out.push_str(&expanded);
                            i = k + 1;
                            continue;
                        }
                    }
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Finds the `(start_of_&[, matching_])` byte offsets of the final top-level `&[ ... ]`
/// slice expression (allowing a single outer `{ ... }` block as in `by_hash/code.rs`).
fn find_last_top_level_slice(s: &str) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut outer_block = false;
    // Detect a single outer `{ ... }` block (e.g. `by_hash/code.rs`).
    let trimmed = s.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        outer_block = true;
    }
    let target_brace = usize::from(outer_block);
    let mut last_slice: Option<(usize, usize)> = None;
    let mut active_slice_start: Option<usize> = None;

    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            i = skip_string(b, i);
            continue;
        }
        if c == b'\'' {
            i = skip_char_or_lifetime(b, i);
            continue;
        }
        if c == b'&'
            && b.get(i + 1) == Some(&b'[')
            && active_slice_start.is_none()
            && brace_depth == target_brace
            && paren_depth == 0
            && bracket_depth == 0
        {
            // Ignore `&[T]` type annotations (followed by `]` without a `,` or inside `:` before `=`),
            // by checking whether this `&[` starts a value expression rather than a type after `:`.
            let before = s[..i].trim_end();
            if !before.ends_with(':') {
                active_slice_start = Some(i);
                bracket_depth = 1;
                i += 2;
                continue;
            }
        }
        match c {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                if bracket_depth == 0
                    && let Some(start) = active_slice_start.take()
                {
                    last_slice = Some((start, i));
                }
            }
            _ => {}
        }
        i += 1;
    }
    last_slice
}

/// Splits `s` on commas at delimiter depth 0 (outside strings, char literals, `()`, `[]`, `{}`).
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut depth = 0usize;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            i = skip_string(b, i);
            continue;
        }
        if c == b'\'' {
            i = skip_char_or_lifetime(b, i);
            continue;
        }
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Extracts unique 64-bit shader hashes referenced in a single table entry:
/// - `0x<12..=16 hex digits>` integer literals (ignoring `_`)
/// - `"<16 hex digits>..."` string prefixes (as in `by_hash/rules.rs` or hash arrays)
fn extract_hashes_from_entry(entry: &str) -> BTreeSet<u64> {
    let b = entry.as_bytes();
    let mut found = BTreeSet::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' {
            let start = i + 1;
            let end = skip_string(b, i);
            if end > start + 1 {
                let inner = &entry[start..end - 1];
                if let Some(tok) = inner.split_whitespace().next()
                    && tok.len() == 16
                    && tok.bytes().all(|c| c.is_ascii_hexdigit())
                    && let Ok(v) = u64::from_str_radix(tok, 16)
                {
                    found.insert(v);
                }
            }
            i = end;
            continue;
        }
        if b[i] == b'0'
            && matches!(b.get(i + 1), Some(b'x' | b'X'))
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
        {
            let mut j = i + 2;
            let mut digits = String::new();
            while j < b.len() && (b[j].is_ascii_hexdigit() || b[j] == b'_') {
                if b[j] != b'_' {
                    digits.push(b[j] as char);
                }
                j += 1;
            }
            // Skip any integer type suffix like `u64`.
            let suffix_start = j;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            let suffix = &entry[suffix_start..j];
            if (12..=16).contains(&digits.len())
                && (suffix.is_empty() || suffix == "u64")
                && let Ok(v) = u64::from_str_radix(&digits, 16)
            {
                found.insert(v);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    found
}

fn skip_string(b: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < b.len() && b[i] != b'"' {
        i += if b[i] == b'\\' { 2 } else { 1 };
    }
    (i + 1).min(b.len())
}

fn skip_char_or_lifetime(b: &[u8], start: usize) -> usize {
    if b.get(start + 1) == Some(&b'\\') {
        let mut i = start + 3;
        while i < b.len() && b[i] != b'\'' {
            i += 1;
        }
        return (i + 1).min(b.len());
    }
    if b.get(start + 2) == Some(&b'\'') {
        return (start + 3).min(b.len());
    }
    start + 1
}

/// Normalizes whitespace outside string literals so formatting changes do not alter digests.
fn normalize_ws(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut pending_space = false;
    while i < b.len() {
        if b[i] == b'"' {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            let end = skip_string(b, i);
            out.push_str(&s[i..end]);
            i = end;
            continue;
        }
        if b[i].is_ascii_whitespace() {
            pending_space = true;
            i += 1;
            continue;
        }
        if pending_space && !out.is_empty() {
            out.push(' ');
        }
        pending_space = false;
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_drops_comments_and_blank_lines() {
        let text = "// head\nfn a() { // tail   \n\n    let x = 1; /* mid /* nested */ still */ let y = 2;\n}\n   \n";
        assert_eq!(code(text), "fn a() {\n    let x = 1;   let y = 2;\n}\n");
    }

    #[test]
    fn code_keeps_literals_whole() {
        for text in [
            "let s = \"// not a comment\";\n",
            "let s = \"a \\\" /* b \\\\\";\n",
            "let s = r\"// raw\";\n",
            "let s = r#\"say \"hi\" // there\"#;\n",
            "let s = br##\"x \"# y // z\"##;\n",
            "let s = b\"// bytes\";\n",
            "let r#type = 1; let c = '/'; let d = '\\''; let e = '\"'; let f = '\\u{1F600}';\n",
            "let c = b'/'; let d = b'\"'; let u = '\u{e9}';\n",
            "fn f<'a>(x: &'a str) -> &'static str { x }\n",
        ] {
            assert_eq!(code(text), text, "{text}");
        }
        // What follows a literal is read as code again.
        assert_eq!(
            code("let s = \"//\"; // gone\nlet t = 1;\n"),
            "let s = \"//\";\nlet t = 1;\n"
        );
        assert_eq!(
            code("let c = '\"'; // \"\nlet t = 1;\n"),
            "let c = '\"';\nlet t = 1;\n"
        );
        assert_eq!(code("fn f<'a>() {} // 'x\n"), "fn f<'a>() {}\n");
        // An identifier ending in `r` is no raw string.
        assert_eq!(code("let bar = foo\"x\"; // c\n"), "let bar = foo\"x\";\n");
    }

    #[test]
    fn code_is_idempotent() {
        let text = "// c\nfn a<'a>() { let s = r#\"/* x \"# ; /* y */ }\n\n";
        let once = code(text);
        assert_eq!(code(&once), once);
    }

    #[test]
    fn code_survives_unterminated_input() {
        for text in [
            "\"open",
            "r#\"open",
            "/* open",
            "'",
            "'\\",
            "let c = '",
            "r#",
        ] {
            let _ = code(text);
        }
    }

    const LOCK: &str = r#"version = 4

[[package]]
name = "app"
version = "0.1.0"
dependencies = [
 "lib",
 "other",
]

[[package]]
name = "lib"
version = "0.1.0"
dependencies = [
 "leaf 0.2.0",
]

[[package]]
name = "leaf"
version = "0.2.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aa"

[[package]]
name = "leaf"
version = "0.3.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bb"

[[package]]
name = "other"
version = "0.1.0"
"#;

    #[test]
    fn locked_keeps_what_a_package_is_built_from() {
        let lib = locked(LOCK, "lib");
        assert!(lib.contains("name = \"lib\""));
        // A name locked twice keeps both versions.
        assert!(lib.contains("checksum = \"aa\"") && lib.contains("checksum = \"bb\""));
        assert!(!lib.contains("name = \"app\"") && !lib.contains("name = \"other\""));
        // A change to a package it is not built from changes nothing.
        let edited = LOCK.replace(
            "name = \"other\"\nversion = \"0.1.0\"",
            "name = \"other\"\nversion = \"9.9.9\"",
        );
        assert_ne!(edited, LOCK);
        assert_eq!(locked(&edited, "lib"), lib);
        assert_ne!(locked(&edited, "app"), locked(LOCK, "app"));
        // A package that is not locked has nothing.
        assert_eq!(locked(LOCK, "missing"), "");
    }

    #[test]
    fn locked_reads_the_real_lock() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let lock = std::fs::read_to_string(root.join("Cargo.lock"))
            .unwrap()
            .replace('\r', "");
        let shader = locked(&lock, "victory-shader");
        assert!(shader.contains("name = \"victory-shader\""));
        assert!(!shader.contains("name = \"victory-gpu\""));
        assert!(shader.len() < lock.len());
    }

    /// Every source of the translator: a comment and a blank line change nothing, a digit
    /// does, and the code that is left is as balanced as the file was.
    #[test]
    fn real_translator_sources_fingerprint_by_code() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-shader/src");
        let mut dirs = vec![src];
        let mut seen = 0;
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                if path.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap().replace('\r', "");
                let plain = code(&text);
                let what = path.display();
                assert_eq!(code(&plain), plain, "{what}: not idempotent");
                let touched = format!("// a {{ ( [ comment\n\n{text}\n  \n/* {{ */\n");
                assert_eq!(code(&touched), plain, "{what}: a comment changed it");
                if let Some(at) = plain.find(|c: char| c.is_ascii_digit()) {
                    let mut changed = plain.clone().into_bytes();
                    changed[at] = if changed[at] == b'7' { b'3' } else { b'7' };
                    assert_ne!(code(&String::from_utf8(changed).unwrap()), plain, "{what}");
                }
                // Only comments went: the bracket balance of the code stays where the
                // file's own was, apart from brackets that comments held.
                let balance = |t: &str, open: char, close: char| {
                    t.matches(open).count() as i64 - t.matches(close).count() as i64
                };
                let no_comment_lines: String = text
                    .lines()
                    .filter(|l| !l.trim_start().starts_with("//"))
                    .map(|l| format!("{l}\n"))
                    .collect();
                for (open, close) in [('{', '}'), ('(', ')'), ('[', ']')] {
                    let (a, b) = (
                        balance(&plain, open, close),
                        balance(&no_comment_lines, open, close),
                    );
                    assert!(
                        (a - b).abs() <= 8,
                        "{what}: {open}{close} balance {a} vs {b}"
                    );
                }
                seen += 1;
            }
        }
        assert!(seen > 50, "found only {seen} sources");
    }

    #[test]
    fn untested_drops_test_modules_only() {
        let kept = "fn a() {}\n#[cfg(not(test))]\nmod real {\n    fn b() {}\n}\n";
        assert_eq!(untested(kept), kept);
        for cfg in [
            "#[cfg(any(test, windows))]",
            "#[cfg(feature = \"latest\")]",
            "#[cfg(testing)]",
            "#[cfg(not(test))]",
        ] {
            let text = format!("{cfg}\nmod m {{\n    fn f() {{}}\n}}\n");
            assert_eq!(untested(&text), text, "{cfg}");
        }
        for cfg in ["#[cfg(test)]", "#[cfg(all(test, windows))]"] {
            let text = format!(
                "fn a() {{}}\n{cfg}\nmod tests {{\n    use super::*;\n    fn f() {{ if x {{ y() }} }}\n}}\nfn z() {{}}\n"
            );
            assert_eq!(untested(&text), "fn a() {}\nfn z() {}\n", "{cfg}");
        }
        // A test function (no module) stays: only whole modules go.
        let func = "#[cfg(test)]\nfn helper() {\n}\n";
        assert_eq!(untested(func), func);
    }

    #[test]
    fn untested_follows_braces_in_literals_and_keeps_what_it_cannot() {
        let text = "#[cfg(test)]\nmod tests {\n    const A: &str = \"}\";\n    const B: char = '}';\n    const C: char = '\\'';\n    fn f<'a>(_: &'a str) {}\n}\nfn after() {}\n";
        assert_eq!(untested(text), "fn after() {}\n");
        // A raw string, a string over several lines, a module never closed, and one
        // closed with code after the brace are kept whole.
        for body in [
            "    const A: &str = r\"}\";\n}\n",
            "    const A: &str = \"open\n}\n",
            "    fn f() {\n",
            "    fn f() {}\n} fn g() {}\n",
        ] {
            let text = format!("#[cfg(test)]\nmod tests {{\n{body}");
            assert_eq!(untested(&text), text, "{body}");
        }
    }

    #[test]
    fn test_cfg_takes_test_as_a_word() {
        for yes in [
            "#[cfg(test)]",
            "#[cfg(all(test, windows))]",
            "#[cfg(all(windows, test))]",
        ] {
            assert!(test_cfg(yes), "{yes}");
        }
        for no in [
            "#[cfg(latest)]",
            "#[cfg(testing)]",
            "#[cfg(feature = \"test_util\")]",
            "#[cfg(not(test))]",
            "#[cfg(any(test, windows))]",
            "#[derive(test)]",
        ] {
            assert!(!test_cfg(no), "{no}");
        }
    }

    #[test]
    fn tests_only_reads_the_parent_module_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("mod.rs"),
            "#[cfg(test)]\nmod a_tests;\nmod b_tests;\n#[cfg(not(test))]\nmod c_tests;\n  #[cfg(all(test, windows))]\n  mod d_tests;\n",
        )
        .unwrap();
        let at = |name: &str| tests_only(&dir.path().join(name));
        assert!(at("a_tests.rs") && at("d_tests.rs"));
        assert!(!at("b_tests.rs") && !at("c_tests.rs") && !at("e_tests.rs"));
    }

    /// A test module added to any real source leaves what is hashed as it was, and what is
    /// dropped is whole blocks: the bracket balance of the rest does not move.
    #[test]
    fn real_translator_sources_lose_only_their_test_modules() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-shader/src");
        let mut dirs = vec![src];
        let (mut seen, mut with_tests) = (0, 0);
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                if path.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap().replace('\r', "");
                let plain = code(&text);
                let rest = untested(&plain);
                let what = path.display();
                let added = format!(
                    "{plain}#[cfg(test)]\nmod added_tests {{\n    fn f() {{ let _ = ('{{', \"}}\"); }}\n}}\n"
                );
                assert_eq!(
                    untested(&added),
                    rest,
                    "{what}: an added test module is hashed"
                );
                for (open, close) in [('{', '}'), ('(', ')'), ('[', ']')] {
                    let balance =
                        |t: &str| t.matches(open).count() as i64 - t.matches(close).count() as i64;
                    // Braces in literals are not counted by either side alike only when a
                    // module holds them, so allow what such modules hold.
                    let held = balance(&plain) - balance(&rest);
                    assert!(held.abs() <= 16, "{what}: {open}{close} dropped {held}");
                }
                seen += 1;
                with_tests += usize::from(rest.len() < plain.len());
            }
        }
        assert!(
            seen > 50 && with_tests > 10,
            "{seen} sources, {with_tests} with test modules"
        );
    }

    #[test]
    fn scoped_rule_table_classification() {
        assert!(is_scoped_rule_table("emit/by_hash/stripped_gone.rs"));
        assert!(is_scoped_rule_table("emit/by_hash/whole.rs"));
        assert!(is_scoped_rule_table("emit/by_hash/rules.rs"));
        assert!(is_scoped_rule_table("emit/by_hash/code.rs"));
        assert!(is_scoped_rule_table("emit/sites/table.rs"));
        assert!(!is_scoped_rule_table("emit/by_hash.rs"));
        assert!(!is_scoped_rule_table("emit/sites.rs"));
        assert!(!is_scoped_rule_table("emit/lower.rs"));
    }

    #[test]
    fn scoped_rule_digests_isolate_single_hash_edits_and_ignore_order_or_comments() {
        let whole_a = code(
            r#"
            // comment
            &[
                (0x804b342cb4b9d1e9, Rule::LanePairs),
                (0x0a5ecfee6b79e13b, Rule::WaveWide),
            ]
            "#,
        );
        // Same entries in opposite order with extra comments/whitespace.
        let whole_reordered = code(
            r#"
            &[
                // moved up
                (0x0a5ecfee6b79e13b, Rule::WaveWide),
                (0x804b342cb4b9d1e9,   Rule::LanePairs),
            ]
            "#,
        );
        let d1 = compute_scoped_rule_digests(&[("emit/by_hash/whole.rs".into(), whole_a.clone())]);
        let d2 = compute_scoped_rule_digests(&[("emit/by_hash/whole.rs".into(), whole_reordered)]);
        assert_eq!(d1, d2, "reordering or comments must not change any digest");

        // Tweak only one hash's rule and add a third hash.
        let whole_edited = code(
            r#"
            &[
                (0x804b342cb4b9d1e9, Rule::WaveWide),
                (0x0a5ecfee6b79e13b, Rule::WaveWide),
                (0x369cbe906ea72764, Rule::LocalWaves),
            ]
            "#,
        );
        let d3 = compute_scoped_rule_digests(&[("emit/by_hash/whole.rs".into(), whole_edited)]);
        let map1: BTreeMap<u64, [u8; 32]> = d1.into_iter().collect();
        let map3: BTreeMap<u64, [u8; 32]> = d3.into_iter().collect();
        assert_eq!(
            map1[&0x0a5ecfee6b79e13b], map3[&0x0a5ecfee6b79e13b],
            "untouched shader hash must keep identical digest"
        );
        assert_ne!(
            map1[&0x804b342cb4b9d1e9], map3[&0x804b342cb4b9d1e9],
            "modified shader hash must get a new digest"
        );
        assert!(map3.contains_key(&0x369cbe906ea72764));
    }

    #[test]
    fn scoped_rule_digests_handle_code_blocks_rules_strings_and_sites_entries() {
        let code_file = code(
            r#"
            {
                const HELPER: &[u32] = &[0xBF80_0000];
                &[
                    Code { len: 100, fnv: 0x1122_3344_5566_7788, from: 0, to: 4, words: HELPER, every_host: true },
                ]
            }
            "#,
        );
        let rules_file = code(
            r#"
            &[
                (0x1009_d116_6a92_7375, "0ae69044bfd15035 CS_Test", Rules { swizzle_exec: true, unread: &[] }),
            ]
            "#,
        );
        let sites_file = code(
            r#"
            &[
                Entry { hash: 0xf607_780a_a8e5_02d0, sites: &[] },
            ]
            "#,
        );
        let digests = compute_scoped_rule_digests(&[
            ("emit/by_hash/code.rs".into(), code_file),
            ("emit/by_hash/rules.rs".into(), rules_file),
            ("emit/sites/table.rs".into(), sites_file),
        ]);
        let keys: BTreeSet<u64> = digests.iter().map(|(k, _)| *k).collect();
        assert!(keys.contains(&0x1122_3344_5566_7788));
        assert!(keys.contains(&0x1009_d116_6a92_7375));
        assert!(keys.contains(&0x0ae6_9044_bfd1_5035));
        assert!(keys.contains(&0xf607_780a_a8e5_02d0));
        // 32-bit opcode constant 0xBF80_0000 must not be mistaken for a 64-bit hash.
        assert!(!keys.contains(&0xBF80_0000));
    }

    #[test]
    fn scoped_rule_digests_inline_sibling_includes_without_global_invalidation() {
        let code_file = code(
            r#"
            &[
                Code { len: 100, fnv: 0x1122_3344_5566_7788, from: 0, to: 4, words: &[0xBF80_0000], every_host: true },
                Code { len: 3744, fnv: 0x344d_95a2_00f6_26b7, from: 0x104, to: 0x110, words: include!("fog_tile_bounds.rs"), every_host: true },
            ]
            "#,
        );
        let fog_a = code("&[0x8600_1300, 0x7E00_0300, 0xBF81_0000]");
        let fog_b = code("&[0x8600_1300, 0x7E00_0301, 0xBF81_0000]");
        let whole_file = code("&[(0x804b_342c_b4b9_d1e9, Rule::LanePairs)]");

        let map_a: BTreeMap<u64, [u8; 32]> = compute_scoped_rule_digests(&[
            ("emit/by_hash/code.rs".into(), code_file.clone()),
            ("emit/by_hash/fog_tile_bounds.rs".into(), fog_a),
            ("emit/by_hash/whole.rs".into(), whole_file.clone()),
        ])
        .into_iter()
        .collect();
        let map_b: BTreeMap<u64, [u8; 32]> = compute_scoped_rule_digests(&[
            ("emit/by_hash/code.rs".into(), code_file),
            ("emit/by_hash/fog_tile_bounds.rs".into(), fog_b),
            ("emit/by_hash/whole.rs".into(), whole_file),
        ])
        .into_iter()
        .collect();

        assert_ne!(
            map_a[&0x344d_95a2_00f6_26b7], map_b[&0x344d_95a2_00f6_26b7],
            "editing fog_tile_bounds.rs must invalidate the fog shader hash"
        );
        assert_eq!(
            map_a[&0x1122_3344_5566_7788], map_b[&0x1122_3344_5566_7788],
            "editing fog_tile_bounds.rs must NOT invalidate unrelated code.rs entries"
        );
        assert_eq!(
            map_a[&0x804b_342c_b4b9_d1e9], map_b[&0x804b_342c_b4b9_d1e9],
            "editing fog_tile_bounds.rs must NOT invalidate unrelated by_hash tables"
        );
    }

    #[test]
    fn real_by_hash_tables_parse_cleanly_without_global_invalidation() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../victory-shader/src/emit/by_hash");
        let mut files: Vec<(String, String)> = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy();
            let rel = format!("emit/by_hash/{name}");
            assert!(is_scoped_rule_table(&rel), "{rel}");
            let text = std::fs::read_to_string(&path).unwrap().replace('\r', "");
            files.push((rel, untested(&code(&text))));
        }
        files.sort();
        assert!(files.len() >= 7, "expected >=7 emit/by_hash tables, got {}", files.len());

        let base: BTreeMap<u64, [u8; 32]> = compute_scoped_rule_digests(&files).into_iter().collect();
        // Verify entries across every by_hash table are captured.
        for expected in [
            0x50dd_1599_dd20_8467, // code.rs: CS_TemporalResolve2_Water
            0xdd96_a4a9_16a1_62b7, // code.rs: CS_TV_Tiled
            0x8ea4_3934_218a_8a8f, // code.rs: TV_Tiled_LocalLights
            0x344d_95a2_00f6_26b7, // code.rs: CS_GenerateRayCoords (fog_tile_bounds.rs)
            0x804b_342c_b4b9_d1e9, // whole.rs + stripped_gone.rs: tiled shadow LanePairs
            0x0a5e_cfee_6b79_e13b, // whole.rs: CS_GenerateShadowMasks_HairOnly
            0xa53a_7977_fe76_2268, // alike.rs + whole.rs: CS_IrradianceCache_Shade
            0x5dc3_b259_8662_2949, // idle_lds_reads.rs + stripped_gone.rs: CS_TV_Tiled
            0xcdbe_f7a4_c5a6_bfb2, // rules.rs: CS_AlphTransmissionPrefilterMip DXIL hash
            0x2da4_beb3_8650_9b77, // rules.rs: CS_AlphTransmissionPrefilterMip container hash
        ] {
            assert!(base.contains_key(&expected), "missing hash 0x{expected:016x} in BY_HASH_RULES");
        }
        // Forbidden #2806 shadow-atlas `<< 2` consumer patch FNV-1a hashes
        // (`eb9a057a81d18c42` = 0x40c3_10aa_bce1_82f4, `e6ac855a4cddb16d` = 0x342a_9848_c7dc_1377)
        // must NOT appear.
        for forbidden in [0x40c3_10aa_bce1_82f4u64, 0x342a_9848_c7dc_1377] {
            assert!(!base.contains_key(&forbidden), "forbidden #2806 hash 0x{forbidden:016x} present");
        }

        // Editing fog_tile_bounds.rs must invalidate ONLY 0x344d_95a2_00f6_26b7.
        let mut edited_fog = files.clone();
        let fog_entry = edited_fog
            .iter_mut()
            .find(|(rel, _)| rel == "emit/by_hash/fog_tile_bounds.rs")
            .expect("fog_tile_bounds.rs");
        let before_fog = fog_entry.1.clone();
        fog_entry.1 = fog_entry.1.replace("0xBF88_0016", "0xBF88_0017");
        assert_ne!(fog_entry.1, before_fog, "fog_tile_bounds.rs edit must change content");
        let after_fog: BTreeMap<u64, [u8; 32]> =
            compute_scoped_rule_digests(&edited_fog).into_iter().collect();
        let changed: Vec<u64> = base
            .iter()
            .filter(|(k, v)| after_fog.get(*k) != Some(*v))
            .map(|(k, _)| *k)
            .collect();
        assert_eq!(
            changed,
            vec![0x344d_95a2_00f6_26b7],
            "editing fog_tile_bounds.rs invalidated unexpected hashes: {changed:x?}"
        );
    }
}
