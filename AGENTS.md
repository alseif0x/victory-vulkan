# Working on this code

For anyone changing this repository, person or coding agent. It is short on
purpose. Read it before the first edit, and read `docs/architecture.md` and
`docs/asset-policy.md` after it.

This layer runs a console title's own machine code on a PC and stands in for
the console's graphics and system interfaces. The title was written for a
machine where the CPU and the GPU share one memory. A PC with a discrete card
does not have that. Nearly every hard problem here, and nearly every slow
frame, comes down to one question:

**Where are the bytes, and who moves them?**

If you cannot answer that for the code you are about to write, you are not
ready to write it.

## Know your copies

A buffer of the title's can exist in up to four places: the title's own
memory, a copy of ours in PC memory, an upload heap, and the card. Each hop
between them is a memcpy somebody pays for every frame, and the hop to the
card crosses the bus.

Before adding code that touches such bytes, write down (in the comment, not in
your head):

1. Which of those places the bytes are in when your code runs.
2. Which hops your change adds, removes or repeats, and how many bytes a
   frame go over each.
3. Who reads the result: a shader on the card, the title's CPU, or us.

Rules that follow from it:

- **One move per byte, at most.** A byte that streams in from the title goes
  to the card once. It does not go title -> ours -> staging -> upload -> card
  because four people each added a convenient buffer.
- **Data the card made stays on the card.** If a shader wrote it and a shader
  reads it, the CPU has no business in between. Reading card memory back is
  for the few bytes the title's own CPU code reads, nothing else.
- **Work on GPU data is GPU work.** Write a compute pass and record it into
  the title's command list (`ambient.rs` shows the pattern). Do not map,
  loop on the CPU and upload again.
- **The bus is the cost.** A heap in PC memory that shaders read looks like
  "no copy" and is the slowest option on a discrete card: every load crosses
  the bus. The tree has the measurement (one list went from 50.5 ms to
  4.5 ms when its copies moved onto the card). "In place" and "on the card"
  are different things; say which one you mean.
- **No staging buffers by habit.** A `Vec` you fill and then copy out of is
  a copy you chose. Write into the destination.

## Cast, do not copy

The title hands us structures by address. They already have a layout.

- Describe it once: `#[repr(C)]` struct, fields named, a `const` size
  assertion under it. Then read it where it lies. No field-by-field
  `from_le_bytes` over a byte copy, no intermediate `Vec<u8>`.
- Title pointers are untrusted and unaligned: `read_unaligned`, null checks,
  bounded counts. Where the memory may not be mapped at all, read it through
  the fault-safe readers (`host::read_into`, `host::read_there`), once, into
  the buffer that is kept.
- A layout you worked out from a run goes in the struct's doc comment with
  how it was worked out. A guess is labelled a guess.
- Every `unsafe` block gets one `// SAFETY:` line that says why it holds.

## Threads

- **Never stall the title's threads.** The title has a watchdog: a frame
  that stands for 30 seconds ends the run, deliberately. Anything that can
  take long (shader translation, host pipeline creation, big allocations)
  goes to workers, started as early as its inputs are known, in parallel.
  A loop that makes fifty pipelines one after another on a recording thread
  is how a run was lost; do not write the next one.
- Take a lock, do the small thing, release it. No translation, no D3D12
  object creation, no kernel calls in a loop under a lock other threads
  need every frame.
- Know which thread you are on: the title records on several, we submit and
  land on others. State it in the function's doc comment when it matters.
- Per-frame work is budgeted in milliseconds. If yours is not free, it gets
  a number in the periodic stats line of its module.

## Fix the cause

- Patch a value where it is produced, not a copy of it on its way somewhere.
  A fix applied to our copy of the title's data leaves the title's own CPU
  code (culling, level of detail, anything derived) working from the old
  value, and the two disagree from then on.
- Do not paper over a missing implementation by answering success. A method
  that is not implemented fails honestly and logs what it was given, so the
  next person can write it.
- No placeholder data, no "simulate for now", no TODO left behind. Finish
  it or leave the old behaviour in place and say what is missing.
- Smallest change that is correct. Do not reformat or reorganise what you
  did not need to touch.

## Switches

- New behaviour comes behind a `VICTORY_*` environment variable, off by
  default, read once. With it unset the layer must behave exactly as before
  your change.
- Describe the switch in a comment where the code reads it. If a player
  should be able to change it, add it to the F1 menu (`host/menu.rs`).
- The launcher clears every `VICTORY_*` variable of the shell before it
  applies its own: test through `-More @{ VICTORY_X = '1' }`, not by
  exporting.

## Measure, then claim

- "Should be faster" is not a result. Put the number before and after in
  the comment or the stats line, and say which run it came from.
- Build loop: `cargo check -p victory-gpu`, the crate's tests, then
  `cargo build --release` and a real run through `scripts\play-nvidia.ps1`.
  Each run writes a log under `%LOCALAPPDATA%\victory\logs`; read it.
- Nothing is done until it has run in the game. Say plainly what you
  verified in a run and what you only compiled.
- Tests use bytes you construct. See the next section for why.

## Nothing of the game in the repository

`docs/asset-policy.md` is not optional. No captured bytes, shader hashes
from a capture, disassembly, memory dumps or screenshots in the tree, in
tests, or in comments. Work on such data outside the repository and bring
back only what you learned, in your own words.

## No titles, anywhere

This project does not allow the mention of any copyrighted title in any
file. That is a rule, not a preference, and it has no exceptions.

- Never write the name of a game, its publisher, its studio, its series,
  its characters or its places: not in code, comments, tests, fixtures,
  docs, file or folder names, switch names, log text, commit messages,
  branch names, tags, release notes, issues or pull requests. Abbreviations
  and initials of a name count as the name.
- Write "the title" for the build being run, and "a title" for any other.
  A folder or file of the title's own is named by what it holds, not by
  what it is called.
- A path, log line or crash file from a run can carry a name. Take the
  name out before any of it goes into the tree, a note or a message.
- Text taken from elsewhere (an upstream change, a pull request, a bug
  report) is cleaned the same way before it lands. Credit the person, not
  the title.
- If you find a name already in the tree, remove it in the change you are
  making and say so.

## Comments and names

- Plain lowercase prose that explains why, in the voice the files already
  have. No exclamation marks, no sales language, no banners.
- Comment where the reasoning is not obvious from the code, and at every
  layout, lock and thread boundary. A run that taught something gets a
  sentence where the code changed because of it.
- Before naming or adding anything, search for what exists. Do not invent
  an include path, a helper or a second type for something the tree
  already has.

## For coding agents in particular

- Read the files you are about to change, and the callers. Do not edit
  from a guess about what a function does.
- Do not launch the game, kill it, or run a release build while someone is
  playing; the running game holds the binary.
- Other people have uncommitted work in the tree. Do not revert, stash or
  check out over anything you did not write.
- Report what failed as plainly as what worked.

## Checks the tree is held to (from upstream's repository notes)

- CI is green when three commands pass: `cargo clippy --workspace
  --all-targets --locked -- -D warnings`, the same with `--all-features`,
  and `cargo test --workspace --locked`. The suite needs no game data and
  no GPU; a test that needs either returns early when it is not there.
- `cargo test --workspace` never compiles `crates/victory-gpu/tests/replay*.rs`
  (they need the `diagnostics` feature); run `cargo test -p victory-gpu
  --features diagnostics` when touching replay.
- `cargo xtask policy --staged` (the pre-commit hook) refuses a new `.bin`,
  `.png` or `.log`, any file over the size limit in `xtask/src/policy.rs`
  (1 MiB), and long hex or base64 runs. A violation that lands needs a
  history rewrite, not a follow-up commit.
- There is no `cargo fmt` gate and the tree is not rustfmt-clean: never run
  `cargo fmt`, and do not reformat lines you did not otherwise change.
- Switches are read through `toggled!` (on unless exactly `0`) and
  `asked_for!` (on only with `1`) in `crates/victory-gpu/src/switch.rs`,
  cached once per run.
- `*.ps1` and `*.cmd` are CRLF, everything else LF (`.gitattributes`).

## Native Vulkan backend (monorepo workflow)

- **Single-branch monorepo layout**: `crates/victory-vulkan` lives directly inside this Cargo workspace alongside
  `crates/victory-gpu` (which bridges into it behind `--features vulkan`). Push ONLY to the personal `alseif` remote
  `main` branch (`git push alseif main`); NEVER push to upstream `origin`.
- **Protected invariants**:
  - Do not break `VictoryAbiSpec`, `VkPipelineLayout`, or `crates/victory-shader/` unless the task explicitly scopes
    changes to them.
  - Never delete `vk-spv-cache/*.spv` on disk; cache keys are content-addressed so existing entries stay reusable.
  - Keep pure LF line endings (`CR=0`) on Rust, shell, and Markdown files, and strict CRLF on `*.cmd` and `*.ps1`.
- **Required build and test gates**:
  - Asset policy: `cargo xtask policy --staged` (must pass before every commit).
  - Dual-feature compile check: both `cargo check -p victory-gpu --no-default-features` and
    `cargo check -p victory-gpu --features vulkan` must pass so D3D12-only and Vulkan builds stay green.
  - Native Linux GPU unit tests: `cargo test -p victory-vulkan --lib`.
  - Wine unit tests: run `victory-gpu` tests built with `--features vulkan` under Wine/Proton when touching bridge or
    watch logic.
  - Automated E2E visual QA: run with `VICTORY_AUTOPILOT=1`, set `VICTORY_VK_SNAPSHOT_DIR` (write the `snap` trigger
    file to capture PNG frames) and `VICTORY_VK_DIAG_DIR` (write the `diag` trigger file for one-frame draw/dispatch
    dumps), and visually inspect every captured image before claiming PASS.
