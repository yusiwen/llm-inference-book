# Chapter 11 · The Tokenizer

> - **Compute tier**: ✅ any laptop
> - **Status**: written - the vocabulary, the merge ranks and every encoded id are compared one by one against a second tokenizer implementation (`scripts/tok.py`, `scripts/tok-check.py`), and the comparison is exact rather than averaged; the cost of the merge loop is measured against the same reference implementation, while what other formats' converters and regex engines do is labelled reported; what is *not* here is the template that wraps those ids (Chapter 12) or the sampler (Chapter 13)
> - **Build step S11**: A tokenizer that loads its vocabulary from the model file and encodes and decodes text exactly as the reference does, including the awkward cases.
> - **Rule of this book**: This chapter is text to ids and back. What wraps those ids into a prompt (templates, special tokens in a conversation) is Chapter 12; what turns logits into the next id is Chapter 13.

## First, the gist

A model never sees characters. It sees integers, each one an index into a fixed vocabulary that the training
run learned at the same time as the weights. Turning text into those integers is **tokenization**, and it
happens entirely outside the network: a tokenizer is a lookup program with a merge table, and if it disagrees
with the one used at training time, the model is being handed ids that mean something else.

The usual algorithm is **byte-pair encoding** (BPE). Start from bytes, treat every byte as a one-character
symbol, then repeatedly join the pair that the file's merge table ranks lowest. Each join turns two symbols
into one, so a word becomes a short sequence of vocabulary entries, and the final symbols are looked up as ids.
That is a twenty-line loop, and this chapter shows the engine's version of it.

Everything hard about tokenization is around that loop. Which text goes into it - because a normalizer may
rewrite the input first. Where it may not cross - because a pre-tokenizer cuts the text into pieces, and no
merge may span a cut, which is why `" hello"` and `"hello"` are different tokens despite sharing five
characters. What gets a special id of its own rather than being tokenized as text. And what a byte-level
vocabulary does when it meets a character no merge ever produced.

None of those decisions is in the algorithm. They are recorded in the model file - partly. Chapter 2's
metadata map showed the keys; this chapter reads what they mean, measures them on one real file, and shows
the parts the file leaves out and the engine must therefore decide from context.

Every number below was produced twice: once by this book's instrument reading the GGUF
(`scripts/tok.py`), and once by the reference implementation in the model family's own `tokenizer.json`,
driven by HuggingFace `tokenizers` (`scripts/tok-check.py`). The two agree on every fixture string; if they
had not, this chapter would not exist in this form.

## What you'll be able to do

- Load a BPE vocabulary and merge table from the model file and encode text with no tokenizer library.
- Identify which pre-tokenization family a file declares, and what each family does to spaces, digits and
  bytes.
- Explain why the same visible text can produce two different id sequences, and which of the model's own
  fields decides that.
- Explain why a special token is declared by the file rather than inferred from its spelling, and what a
  missing byte token would mean.
- Say what a decode round trip does and does not prove.

## Lessons

- [ ] 1. Vocabulary, merges, and the merge loop on a real sentence
- [ ] 2. Pre-tokenization families: GPT-2, Llama-3, whitespace, SentencePiece-style, and the odd ones (payoff: one algorithm, many dialects)
- [ ] 3. Normalization before splitting: NFC, and why it changes the ids
- [ ] 4. Special tokens, byte fallback, and unknown characters that must not be silently dropped
- [ ] 5. Decoding is not the inverse: what round-tripping can and cannot prove

### Lesson 1 · Vocabulary, merges, and the merge loop on a real sentence

Two arrays in the file decide almost everything:

<!-- facts: tokenizer.tok-vocab -->
| Quantity | Value |
|---|---|
| Tokens in the vocabulary | 151,936 |
| Merges | 151,387 |
| Single-byte tokens | 256 |
| Tokens declared special | 22 |
| Unused placeholder slots | 271 |
| `tokenizer.ggml.model` | `gpt2` |
| `tokenizer.ggml.pre` | `qwen2` |
| Normalizer | not recorded in the file |
<!-- /facts -->

`tokens` is the vocabulary: a list of 151,936 strings, and an id is a position in that list. `merges` is the
merge table: 151,387 lines, each two symbols that were joined during training, **in the order they were
learned**. That order is the whole table - a merge's rank is its line number, and the loop always takes the
lowest-ranked pair currently adjacent.

Before the loop runs, one step has to happen: **byte-level encoding**. The vocabulary is a list of strings, and
raw byte values 0x00 to 0xFF are not all printable, so every byte is mapped to a printable character first -
`!` stays `!`, and a space becomes `\u0120` (which renders as an `G`-like mark and is why token dumps look
full of them). The vocabulary was built on those marks, so the encoder must produce them too. The map is a
fixed permutation of 256 characters, generated by the same twenty lines in every implementation since GPT-2.

The map is the same in every byte-level vocabulary, so its shape can be given as arithmetic rather than
borrowed from a library: the bytes that can be written down as themselves keep their value, and the rest are
moved aside. Which bytes those are, and where this file keeps the marks as ids, is in the file:

<!-- facts: tokenizer.tok-bytemap -->
| Byte | What it is | Its mark | Mark's code point | Written as itself? |
|---|---|---|---|---|
| `0x20` | space | `\u0120` | U+0120 | no |
| `0x0A` | newline | `\u010a` | U+010A | no |
| `0xE4` | a UTF-8 lead byte | `\u00e4` | U+00E4 | yes |

188 of the 256 byte values are their own mark; the other 68 are moved into the block that starts at U+0100. 256 entries of this vocabulary are those marks, at ids 0 to 255.
<!-- /facts -->

A lead byte of a three-byte UTF-8 character is inside the Latin-1 range and therefore keeps its own value
(`\u00e4` is the mark for `0xE4`), while a newline cannot be written down and is moved. That is the whole
of the confusion a vocabulary dump causes: the marks for a space and a newline are two Latin letters with
diacritics that nobody types, which is why `" the"` is stored as a four-character string beginning with one.
The count of marks is also the first fact about the id space - the marks are the lowest ids in the file, and
Lesson 4 says what the rest of it holds.

Then the loop, on one piece:

<!-- facts: tokenizer.tok-merges -->
| Round | Pair joined | Rank | Piece after |
|---|---|---|---|
| 0 | - | - | `_ h e l l o` |
| 1 | `e` + `l` | 45 | `_ h el l o` |
| 2 | `_` + `h` | 49 | `_h el l o` |
| 3 | `l` + `o` | 129 | `_h el lo` |
| 4 | `el` + `lo` | 4,535 | `_h ello` |
| 5 | `_h` + `ello` | 23,555 | `_hello` |
<!-- /facts -->

Six characters, five rounds, one token. Note the second column: round 1 joins `e`+`l` at rank 45 even though
`l`+`l` sits next to it and looks more obvious. Rank 45 beats whatever rank `l`+`l` has (or it has none), and
that is the entire decision rule - no frequency counting at encode time, no lookahead, no scoring.

<figure class="book-figure">{{#include ../figures/11-merge-loop.svg}}</figure>

*Figure 11.1 - the merge loop on the marks of `" hello"`. Each round joins the pair with the lowest rank in the merge table; the violet outline marks the pair that won, and the count of units falls from six to one. The leading space is drawn as `_` because the byte-level mark for 0x20 is not printable in this font.*

The engine's loop at the baseline is not a scan. The merge table is compiled once when the tokenizer loads:
every operand and every result is interned to a `u32` symbol id, and a rule is keyed by the pair of ids - so the
hot loop hashes two integers instead of cloning two strings.

<!-- code: src/tokenizer.rs::BpeMerges@e004e97 -->
```rust
/// The BPE merge table compiled for the encode loop (#1092).
///
/// The GGUF stores merges as `"left right"` strings, and the old table kept a
/// `(String, String)` key and cloned both halves for every adjacent pair on
/// every pass. Here each operand/result is interned once and the hot loop only
/// looks up a pair of `u32` symbol ids. `symbol_ids` is kept so the synthetic
/// tokenizers in the unit tests can still call `insert` after construction.
///
/// A symbol is any string that appears as a merge operand or a merge result.
/// The merge loop starts from single characters, so a character that appears in
/// no merge rule cannot participate in a merge: `char_symbols` is also the
/// complete initial alphabet.
#[derive(Clone, Default)]
pub struct BpeMerges {
    /// Symbol id → text.
    symbols: Vec<Arc<str>>,
    /// Text → symbol id, for insertion.
    symbol_ids: HashMap<Arc<str>, u32>,
    /// Single-character symbols: the only possible initial symbols of a merge.
    char_symbols: HashMap<char, u32>,
    /// `(left << 32) | right` → rank and merged symbol.
    rules: HashMap<u64, MergeRule>,
}
```
<!-- /code -->

A *symbol* is any string that appears as a merge operand or a result, and the replay starts from single
characters - so a character that is in no rule can never merge, and the encoder treats it as a hard boundary: it
collects maximal runs of merge-able characters, replays each run, and emits anything else through the byte
fallback. The replay is a doubly-linked list of symbol ids plus a min-heap of `(rank, left, right)` candidates.
A merge touches only its two neighbouring pairs, and a candidate the merge invalidated is skipped when it
surfaces:

<!-- code: src/tokenizer.rs::merge_symbols@e004e97 -->
```rust
    /// Replay the merge rules over `symbols`.
    ///
    /// Candidates sit in a min-heap keyed `(rank, left, right)`: lowest rank
    /// first, leftmost occurrence on a tie (the old scan kept the first index
    /// whose rank was strictly lower). Entries are invalidated lazily: a pop
    /// whose endpoints are gone, no longer adjacent, or whose pair no longer
    /// has that rank is stale. A merge only touches its two neighbouring pairs,
    /// so the whole piece is O(L log L) instead of the old O(L²).
    fn merge_symbols(&self, symbols: &[u32]) -> Vec<u32> {
        // ...

        let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(rule) = self.rule(nodes[i].symbol, nodes[i + 1].symbol) {
                heap.push(Reverse((rule.rank, i, i + 1)));
            }
        }

        while let Some(Reverse((rank, left, right))) = heap.pop() {
            if !nodes[left].alive || !nodes[right].alive {
                continue;
            }
            if nodes[left].next != Some(right) || nodes[right].prev != Some(left) {
                continue;
            }
            let Some(rule) = self.rule(nodes[left].symbol, nodes[right].symbol) else {
                continue;
            };
            if rule.rank != rank {
                continue;
            }

            nodes[left].symbol = rule.merged;
            nodes[right].alive = false;
            let next = nodes[right].next;
            nodes[left].next = next;
            if let Some(next) = next {
                nodes[next].prev = Some(left);
            }
// ...
    }
```
<!-- /code -->

That is $O(n \log n)$ in the piece length, and it is the production path. Until #1092 it was the twenty-line
scan this page used to quote: every round walked all adjacent pairs, cloned two strings per pair to key the
table, and spliced the winner out, so one piece of length $n$ cost $O(n^2)$ lookups. The ids are unchanged
between the two - a differential test replays exhaustive and deterministic-random pieces against the old scan,
and the committed fixtures still match. The piece is then looked up, and anything not in the vocabulary is
emitted byte by byte - which is Lesson 4's subject.

Two fixtures make the point that a leading space is part of the token, not decoration:

<!-- facts: tokenizer.tok-fixtures -->
| Fixture | Text (escaped) | Bytes | Ids | Count |
|---|---|---|---|---|
| empty | `` | 0 | `-` | 0 |
| one space | ` ` | 1 | `220` | 1 |
| plain word | `hello` | 5 | `14990` | 1 |
| leading space | ` hello` | 6 | `23811` | 1 |
| two spaces | `hello  world` | 12 | `14990, 220, 1879` | 3 |
| precomposed | `H\xe9llo` | 6 | `39, 18503, 385` | 3 |
| combining mark | `He\u0301llo` | 7 | `39, 18503, 385` | 3 |
| cjk | `\u4e2d\u6587` | 6 | `104811` | 1 |
| emoji | `\U0001f642` | 4 | `145080` | 1 |
| newlines | `line\n\nbreak` | 11 | `1056, 271, 8960` | 3 |
| digits | `1234567890` | 10 | `16, 17, 18, 19, 20, 21, 22, 23, 24, 15` | 10 |
| contraction | `don't` | 5 | `15007, 944` | 2 |
| special text | `<\|im_start\|>system` | 18 | `151644, 8948` | 2 |
| tab | `a\tb` | 3 | `64, 2233` | 2 |
| long | `aaaaaaaa... (200 chars)` | 200 | `69440, 69440, 69440, 69440, 69440, 69440, 69440, 69440, 69440, 69440 ...` | 25 |
<!-- /facts -->

`hello` is one id, `" hello"` is a different single id, and both are one token. The vocabulary contains a
version with the leading space baked in because that is what the training text looked like, and the merge loop
cannot produce the space-prefixed form from the bare one: the marks are already different at position zero.
This is the class of bug that makes an engine "work" and still be wrong, and it is invisible unless you compare
ids.

Two questions follow from that table, and neither is about correctness.

**Where the loop runs.** The function above is irregular work - a hash lookup keyed by a pair of ids, a heap
of candidates, pointer-chasing over a linked list - and nothing in it asks a device for anything: it is a host function, and the engine carries its tokenizer into
the loop that builds the graph for a prompt (Chapter 20). That it belongs there is my judgement, and the
reason is the loop's own character: a branch-heavy, irregular walk over a hash table is the work a device
built for regular arithmetic is worst at, while a host core with a cache hierarchy is good at exactly it.

**What it costs.** This chapter's instrument rescans the piece after every join, so a piece of length $n$
costs $O(n^2)$ - and the honest objection is that a long prompt is never one piece. Both the objection and the answer are
measured, on the same 100,000 characters, by this chapter's instrument and by the reference implementation
the model family ships with:

<!-- facts: tok-time.tok-time -->
| Quantity | Value |
|---|---|
| Corpus | 100,000 characters from a seeded 147-word list (`scripts/tok.py`, seed 20261221) |
| Pieces the pre-tokenizer cut | 21,058 |
| Piece length, median / 90th centile / longest | 5 / 6 / 8 characters |
| Tokens | 21,058 |
| This instrument, median of 7 runs | 45.0 ms (range 45.0-45.1 ms), 468,014 tokens per second |
| `tokenizers 0.23.3`, same bytes, median of 7 runs | 18.4 ms (range 18.3-18.6 ms), 1,143,766 tokens per second |
| Ids the two produced | identical |

| Unbroken piece | Tokens | This instrument | tokenizers 0.23.3 | Ratio |
|---|---|---|---|---|
| 200 characters (the `long` fixture) | 25 | 1.3 ms, median of 21 | 0.015 ms, median of 21 | 84x |
| 64 characters | 8 | 0.141 ms, median of 3 | 0.006 ms, median of 21 | 23x |
| 128 characters | 16 | 0.529 ms, median of 3 | 0.012 ms, median of 21 | 45x |
| 256 characters | 32 | 2.1 ms, median of 3 | 0.042 ms, median of 21 | 50x |
| 512 characters | 64 | 8.5 ms, median of 3 | 0.084 ms, median of 21 | 101x |
| 1,024 characters | 128 | 34.9 ms, median of 3 | 0.174 ms, median of 21 | 201x |
| 2,048 characters | 256 | 142.7 ms, median of 3 | 0.360 ms, median of 21 | 397x |
<!-- /facts -->

Read the first table's piece row before the second table. The pre-tokenizer cuts the corpus into pieces
whose longest member is shorter than a short word, so the loop that runs on ordinary prose is never the
quadratic one. The sweep is the case where it is: one unbroken letter run, a single piece by the `qwen2`
rule, doubled in length six times. This instrument's column rises by about four with every doubling - the
$O(n^2)$ a rescanning loop predicts - while the reference implementation's last row is roughly
thirty-two times its first, against a thirty-two-fold length: nearer $L \log L$ than $L^2$, and that shape is
what a different algorithm looks like from outside. The reference library merges through a priority queue
over adjacent pairs rather than rescanning after each join, and runs pieces on a thread pool (reported - the
library's design; its source is not vendored here, so what this book measures is the shape, not the
mechanism). A tokenizer whose per-piece cost is linear-ish keeps up with unbroken input; this chapter's
twenty-line loop does not need to, because nothing in the fixture set reaches it - and the engine no longer
has the problem either.

The engine's own loop was the quadratic one until the baseline. [minfer#1092](https://github.com/yusiwen/minfer/issues/1092)
measured `"a" * 8192` at 1.17 s and `"a" * 16384` at 4.69 s, and the fix that landed in `dfd269d` (merged as
`c1f34c6`) replaced the scan with the compiled-table heap replay above. The engine's own cost gate then reports,
on the same box and the same fixture set (reported - quoted from the engine's commit record and an ignored test,
not measured by this book's instrument): the 8,192-character run 1.17 s -> **1.39 ms**; the 16,384-character run
4.69 s -> **2.85 ms**, its 16384/8192 ratio falling from 4.00x to 2.04x; the 2,000-character unpunctuated
Chinese run 642.3 ms -> **0.68 ms**, against a punctuated control at 3.83 ms -> 0.60 ms. Identical ids to the
old loop are asserted on every one of those runs. Read the two columns honestly: this book's instrument is still
the rescanning one and shows $O(n^2)$; the engine's is not, and the shape it reports is $n \log n$.

A third mitigation in production tokenizers is a cache: a fragment's ids kept from the first time it was
seen, so a word that recurs costs a lookup. It is in shipped code rather than folklore - HuggingFace
`tokenizers` v1 keeps a word cache whose own header says the model "only encodes each word once", the idea
taken from gigatoken's pre-token cache, and crusoecloud's `fastokens` caches shared prefixes and whole
chat-template segments behind opt-in budgets (reported - their code; none of it is timed here). The opposite
choice is on record too: tiktoken's author wrote an LRU cache over the merge step and then deleted it once
the max-rank table served as the cache itself (reported, `tiktoken/src/lib.rs`), which is why a cache is a
trade and not a free win. This instrument has none, and the table above is evidence for the algorithm only -
do not read the reference column as evidence of a cache: the version timed here predates `tokenizers` v1's, and
the sweep measures a piece it has just encoded, where no cache can help. Say which mitigation a number is
evidence for.

<!-- facts: tok-time.provenance -->
*`scripts/tok.py`; encodes a seeded 100,000-character corpus, then one unbroken piece swept from 64 to 2,048 characters, with the book's instrument and - through `--ref` - with HuggingFace `tokenizers` on the model family's own `tokenizer.json`; on **aarch64, Linux 7.0.0-1027-nvidia, python 3.14.10, regex 2026.9.29, tokenizers 0.23.3**; median of 7 runs for the whole corpus and 21 for each long piece, with the minimum and maximum kept beside every median; the two implementations' ids are compared exactly. Command: see [the provenance index](../appendix/provenance.md#tok-time). Raw numbers: `facts/tok-time.json`.*
<!-- /facts -->

### Lesson 2 · Pre-tokenization families: one algorithm, many dialects

Before the merge loop, the text is cut into pieces that no merge may cross. The cut is one regular expression,
and the file names which one to use in a single string: `tokenizer.ggml.pre`, which for this model is
`qwen2`. The expression itself is not in the file. This is the first of the two things the file leaves out,
and the engine carries it as an enum of dialects:

<!-- code: src/tokenizer.rs::PreTokenizer@e004e97 -->
```rust
pub enum PreTokenizer {
    /// `qwen2` (aliases: `deepseek-r1-qwen`): Qwen2 / Qwen2.5 / Qwen3.
    Qwen2,
    /// `qwen35`: Qwen3.5 — letter runs also consume Unicode combining marks.
    Qwen35,
    /// `llama-bpe` (aliases: `llama3`, `llama-v3`): Llama 3.x — the letter and
    /// symbol arms are the Qwen2 ones, but digits group **up to three at a
    /// time** (`\p{N}{1,3}`).
    LlamaBpe,
    // ...
/// `jina-v1-en`: the **plain GPT-2** rule —
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`.
/// A piece may start with **one space** (the other rules allow a preceding
/// non-letter instead), digits group without limit, the symbol arm has no
/// trailing-newline tail, and there is no `\s*[\r\n]+` arm.
```
<!-- /code -->

Read `JinaV1En`'s doc comment carefully: it is the GPT-2 pattern, spelled out. That is the dialect most
tutorials teach, and it is **not** the one this model uses. The `qwen2` rule it does use is seven alternatives,
tried left to right at each position:

| Branch | What it matches |
|---|---|
| `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)` | a contraction suffix, case-insensitively |
| `[^\r\n\p{L}\p{N}]?\p{L}+` | optionally one non-letter mark, then a run of letters |
| `\p{N}` | **one** digit |
| ` ?[^\s\p{L}\p{N}]+[\r\n]*` | optional space, a run of symbols, then any newlines |
| `\s*[\r\n]+` | a newline run, with the spaces before it |
| `\s+(?!\S)` | whitespace not followed by more text (the trailing spaces) |
| `\s+` | any other whitespace |

Three branches are worth proving rather than believing, and the fixture table proves all three:

- **Digits split one at a time** (`\p{N}`, not `\p{N}+`): `1234567890` is ten ids. Compare Llama 3's rule,
  which is the same pattern with `\p{N}{1,3}` - the same string would be four ids there. Two files, two
  id sequences, same text.
- **The first space of a double space gets its own token**: `hello  world` is `14990, 220, 1879`. The
  `\s+(?!\S)` branch matches the first space plus... nothing, because it must not be followed by non-space,
  so the first space splits out alone; the second space stays attached to the word as `" world"`. The second
  id, `220`, is the single space; the third, `1879`, is `" world"` with the leading space included.
- **The leading space joins the word** (`[^\r\n\p{L}\p{N}]?\p{L}+`): `" hello"` is one piece rather than a
  space plus `hello`, which is why it is one id (23,811) and not `220` followed by `14,990`.

The expression being absent from the file is worth following one step further, because the answer differs by
format - and it is the difference between a file that can be read by anyone and a file that can only be read
by the program that wrote it:

| Where the pattern lives | What is stored | Who evaluates it |
|---|---|---|
| `tokenizer.json`, the model family's own file | the pattern as a string, under `pre_tokenizer` (the witness table in Lesson 4 records that this chain starts with a `Split`) | the library that reads the file |
| the `.gguf` | the label `tokenizer.ggml.pre`, and nothing else | - |
| llama.cpp's C++, `llama-vocab.cpp` | one pattern per label, written in C++ | the label selects it at load |
| `convert_hf_to_gguf.py`, at conversion time | the converter matches the file's pattern against a table and writes the label | runs once, when the file is made |

Two consequences are reported rather than measured here. The converter has to recognise a pattern it has seen
before: a pattern that is not in its table cannot be labelled, and a file in that state is either refused or
carries a label that selects a different pattern than the one it was trained with. And the reason a label
exists at all is that two regex engines are not interchangeable: the Python and Rust engines these files are
written against accept lookbehind and Unicode property classes, the C++ side runs its own smaller engine, so
each family's pattern is written out again by hand on that side. This book's engine meets the same wall from
the other side. What it can read is its enum; a label outside the enum is refused rather than approximated,
and that refusal is the next paragraph's subject.

Nothing about that is in the algorithm. The dialects are data, and a file that names a dialect the engine does
not implement has to be refused rather than approximated - an approximation here produces plausible ids and a
model that rambles.

The `pre` key only matters inside the byte-level BPE engine, which is the second half of the picture: the file
also names an *engine* in `tokenizer.ggml.model`, and the engine is what decides whether `pre` participates at
all.

### Lesson 3 · Normalization before splitting: NFC

Here is a question the format answers badly. The file records no normalizer. Yet the reference tokenizer for
this model declares one - `NFC` - and a tokenizer that skips it produces different ids for text that looks
identical on screen.

**NFC** is Unicode's composed form: `e` followed by a combining acute accent is two code points, and NFC
replaces that pair with the single code point `e-acute`. The text renders the same either way; the bytes differ,
and so do the marks the merge loop sees.

<!-- facts: tokenizer.tok-columns -->
| Fixture | No normalizer | NFC first | NFC + declared specials |
|---|---|---|---|
| combining mark | `1519, 53839, 75, 385` | `39, 18503, 385` | `39, 18503, 385` |
| special text | `27, 91, 318, 4906, 91, 29, 8948` | `27, 91, 318, 4906, 91, 29, 8948` | `151644, 8948` |

2 of 15 fixtures change ids between the raw pass and the engine's pass.
<!-- /facts -->

Four ids become three, and the three are exactly the ids of the precomposed string from the fixture table
(`39, 18503, 385`). Without the normalizer, `Héllo` typed with a combining accent is a different word to the
model than `Héllo` typed with a precomposed one - a difference the user cannot see and cannot report.

The engine decides this from the pre-tokenizer family, because the file does not say:

<!-- code: src/tokenizer.rs::Tokenizer::applies_nfc@e004e97 -->
```rust
/// Whether the input is normalized to NFC: true when the file's
/// pre-tokenizer rule declares one (ADR-0044). SentencePiece has no rule, and
/// the SPM families this engine accepts declare none.
pub fn applies_nfc(&self) -> bool {
    self.pre.map_or(false, |pre| pre.applies_nfc())
}

/// The text this tokenizer actually tokenizes: NFC when the rule declares it,
/// the input itself otherwise.
fn normalized<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
    if self.applies_nfc() {
        nfc::nfc(text)
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}
```
<!-- /code -->

`Cow` is the point of the second function's signature: the common case is text that is already normalized, and
copying every prompt to satisfy a normalizer that will not change it is a waste the type system can refuse. The
normalizer itself is a hand-written implementation - decomposition tables, canonical ordering by combining
class, then recomposition - with a fast test in front of it:

<!-- code: src/tokenizer/nfc.rs::needs_normalization@e004e97 -->
```rust
/// Whether `input` can change under NFC at all: a character that decomposes
/// (canonically), a combining mark that may need reordering, a conjoining jamo
/// that may compose, or a character that can be the second half of a canonical
/// composition — the last matters because Indic vowel signs compose with a
/// combining class of 0, so neither of the first two tests sees them. A
/// conservative test: a `true` answer only means the full pipeline runs.
fn needs_normalization(input: &str) -> bool {
    input.chars().any(|c| {
        let cp = c as u32;
        decomposition_of(cp).is_some()
            || combining_class(cp) != 0
            || is_hangul_jamo(cp)
            || is_composition_second(cp)
    })
}
```
<!-- /code -->

Four conditions, and the fourth is the one a from-scratch implementation misses: a character can participate in
a composition without decomposing and without being a combining mark - an Indic vowel sign has combining class
zero, so the first two tests say "nothing to do" and the text is silently left unnormalized. The comment calls
the test conservative on purpose: a false positive costs one pass, a false negative costs a wrong token.

If you implement this chapter in Rust, do not write your own normalization tables. The `unicode-normalization`
crate is the standard implementation and it is not a dependency worth avoiding; what the engine gained by
hand-writing it is visible only in `#132`'s ADRs, and the reason is the project's no-new-dependencies rule,
not a claim that hand-written tables are better.

### Lesson 4 · Special tokens, byte fallback, and characters that must not vanish

A vocabulary has more than text in it. The file classifies every entry with `tokenizer.ggml.token_type`, and the
histogram separates the normal vocabulary, declared specials, and unused reserved slots:

<!-- facts: tokenizer.tok-specials -->
| `token_type` | Meaning | Count |
|---|---|---|
| 1 | normal (text the splitter may produce) | 151,643 |
| 5 | unused | 271 |
| 3 | control | 20 |
| 4 | user-defined | 2 |

| Token | Id | Type |
|---|---|---|
| `<\|endoftext\|>` | 151643 | control |
| `<\|im_start\|>` | 151644 | control |
| `<\|im_end\|>` | 151645 | control |
| `<\|object_ref_start\|>` | 151646 | control |
| `<\|object_ref_end\|>` | 151647 | control |
| `<\|box_start\|>` | 151648 | control |
<!-- /facts -->

293 of the 151,936 entries are non-normal: the 20 control tokens, the 2 user-defined ones, and the 271 unused
placeholders the trainer reserved. 151,643 + 293 = 151,936, so the split is exact. Only the 22 declared
control/user-defined tokens are special to the engine's match-before-BPE table; the 271 unused slots are
reserved ids and are not matched as specials.

That accounting is also the cleanest thing to check on any file you meet, because the two vocabularies agree
where it matters and disagree where it does not: the GGUF's 151,643 normal entries are exactly the reference
`tokenizer.json`'s 151,643 vocabulary entries, its 20 control and 2 user-defined tokens are that file's 22
added tokens, and its 271 unused entries do not exist there at all - they are slots the writer reserved and
never filled. A tokenizer that reads the GGUF and a tokenizer that reads `tokenizer.json` therefore have the
same text vocabulary and a different number of ids, which is precisely the kind of difference that makes two
programs disagree about a prompt while both being right about their own file.

Why does it matter? Because a special token is matched **before** the merge loop, and it contributes its own
id, not its characters:

<!-- facts: tokenizer-witness.tok-witness -->
| Quantity | `tok-qwen2.5-0.5b.json` |
|---|---|
| Vocabulary entries | 151,643 |
| Merges | 151,387 |
| Added tokens | 22 |
| Normalizer | `NFC` |
| Pre-tokenizer starts with | `Split` |
| Tool | `tokenizers 0.23.3` |

Compared 15 fixture strings: **15 agree**.
<!-- /facts -->

The one fixture that shows the difference is `"<|im_start|>system"`: seven ids as plain text, two as the engine
encodes it (`151644, 8948`). Seven ids would be a prompt that reads like markup to the model and a session that
behaves mysteriously; two is a role boundary. This is ADR-0043's whole content - *a special token is declared by
the file, never inferred from its name* - and it is why the table above, not a string comparison, decides.

The engine scans for specials first, earliest position wins:

<!-- code: src/tokenizer.rs::Tokenizer::encode@e004e97 -->
```rust
pub fn encode(&self, text: &str) -> Vec<u32> {
    let normalized = self.normalized(text);
    let text: &str = normalized.as_ref();
    let mut result = Vec::new();
    let mut remaining = text;
    // SentencePiece prefixes the first raw-text segment (and every segment
    // after a special token) with a space — llama.cpp's `is_prev_special`,
    // which starts `true` (`src/llama-vocab.cpp:3413`).
    let mut prev_special = true;

    loop {
        // Find the earliest position where any special token starts.
        let mut earliest: Option<(usize, u32, usize)> = None; // (byte_pos, id, byte_len)
        'scan: for (ci, ch) in remaining.char_indices() {
            if let Some(group) = self.special_by_first.get(&ch) {
                let rest = &remaining[ci..];
                for (pat, id) in group {
                    if rest.starts_with(pat.as_str()) {
                        earliest = Some((ci, *id, pat.len()));
                        break 'scan; // group is longest-first; earliest char wins
                    }
                }
            }
        }

        if let Some((pos, id, len)) = earliest {
            // Encode text before the special token
            if pos > 0 {
                result.extend(self.encode_text(&remaining[..pos], prev_special));
            }
            result.push(id);
            remaining = &remaining[pos + len..];
            prev_special = true;
```
<!-- /code -->

Now the other half: what happens to a character that the merge loop cannot build. In a byte-level
vocabulary the answer is arithmetic - all 256 bytes have tokens, so any string can be represented exactly - and
the engine verifies that at load time and refuses to run without it:

<!-- code: src/tokenizer.rs::byte_fallback@e004e97 -->
```rust
/// One token per byte of a byte-encoded piece.
///
/// `Tokenizer::load` verified that every one of the 256 byte tokens exists,
/// so a miss here is an invariant violation and aborts with the value —
/// the engine never substitutes a wrong id.
fn byte_fallback(&self, piece: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(piece.len());
    for c in piece.chars() {
        let single = c.to_string();
        match self.vocab.get(&single) {
            Some(&id) => out.push(id),
            None => panic!(
                "tokenizer invariant violated: no token for byte-encoded character {c:?} \
                 (U+{:04X}); Tokenizer::load verifies all 256 byte tokens",
                c as u32
            ),
        }
    }
    out
}
```
<!-- /code -->

A `panic!` in a tokenizer looks like an overreaction until you compare it with the alternatives. Returning a
zero, or a best guess, or dropping the character, all produce text the model sees and the user did not write -
and a chat that quietly loses a combining mark or a stray byte is much harder to debug than a crash on load.
The invariant is checked once, at load, so the panic is unreachable in practice; that is the point of stating
it as a panic rather than as a fallback.

The arithmetic behind that invariant is what makes the fallback complete: there are $2^8 = 256$ byte values
and a UTF-8 encoder emits nothing else, so a vocabulary carrying every one of them can represent every string
a computer can hold. There is no unknown-token entry to fall back to, and this file declares none - the
histogram above has no entry of that type. That is the change byte-level BPE made over the character-level
vocabularies before it, whose base set was whatever characters the training corpus happened to contain and
which therefore had to spell "not in the vocabulary" as a token of its own (the GPT-2 report is where the
byte-level design enters the literature).

The id space keeps that history in its order, and the file's own arrays prove the division:

<!-- facts: tokenizer.tok-ids -->
| Ids | What wrote them | Count |
|---|---|---|
| 0-255 | the byte marks, one id per byte value | 256 |
| 256-151,642 | the merge table, one id per merge, in merge order | 151,387 |
| 151,643-151,664 | the entries the file declares special | 22 |
| 151,665-151,935 | slots the writer reserved and never filled | 271 |

256 + 151,387 + 22 + 271 = 151,936 - the four ranges close the vocabulary exactly.
<!-- /facts -->

The order is not decoration. An id below the first merge is a byte value, so one of those ids decodes to
exactly one byte, and a decoder can find the byte tokens by id rather than by spelling its way through the
vocabulary. Nothing in the format requires the four ranges to come in this order, or the declared specials to
sit beside the reserved slots - which is one more reason the `token_type` array and not an id range decides
what is special, exactly as the paragraph above argues.

A file that declares no vocabulary at all is the third case, and the engine refuses text tokenization rather
than inventing ids for it. The `decode_checked` entry point spells the refusal out:

<!-- code: src/tokenizer.rs::Tokenizer::decode_checked@e004e97 -->
```rust
pub fn decode_checked(&self, ids: &[u32]) -> Result<Vec<u8>, String> {
    if self.model == TokenizerModel::None {
        return Err(format!(
            "this file declares `tokenizer.ggml.model = {}` (a vocabulary-less model): its ids \
             have no text representation to decode",
            "none/no_vocab"
        ));
    }
    Ok(self.decode_bytes(ids))
}
```
<!-- /code -->

### Lesson 5 · Decoding is not the inverse

Decoding looks trivial: each id names a string, concatenate the strings, undo the byte-level map, interpret the
bytes as UTF-8. Two things make it not the inverse of encoding.

The first is the normalizer. `encode` may rewrite the text, so `decode(encode(x))` returns the *normalized*
text, not `x`. Fourteen of the fifteen fixtures come back unchanged; the combining-mark one comes back as its
precomposed form, because NFC changed it on the way in:

<!-- facts: tokenizer.tok-roundtrip -->
| Fixture | Text (escaped) | Ids | Decodes to | Same? |
|---|---|---|---|---|
| empty | `` | 0 id(s) | `` | yes |
| one space | ` ` | 1 id(s) | ` ` | yes |
| plain word | `hello` | 1 id(s) | `hello` | yes |
| leading space | ` hello` | 1 id(s) | ` hello` | yes |
| two spaces | `hello  world` | 3 id(s) | `hello  world` | yes |
| precomposed | `H\xe9llo` | 3 id(s) | `H\xe9llo` | yes |
| combining mark | `He\u0301llo` | 3 id(s) | `H\xe9llo` | **no** |
| cjk | `\u4e2d\u6587` | 1 id(s) | `\u4e2d\u6587` | yes |
| emoji | `\U0001f642` | 1 id(s) | `\U0001f642` | yes |
| newlines | `line\n\nbreak` | 3 id(s) | `line\n\nbreak` | yes |
| digits | `1234567890` | 10 id(s) | `1234567890` | yes |
| contraction | `don't` | 2 id(s) | `don't` | yes |
| special text | `<\|im_start\|>system` | 2 id(s) | `<\|im_start\|>system` | yes |
| tab | `a\tb` | 2 id(s) | `a\tb` | yes |
<!-- /facts -->

That is correct behaviour - the normalizer is part of the contract - but it means a round-trip test is not a
test of the tokenizer. It proves your decode is consistent with your encoder. It says nothing about whether
either matches the reference, and it cannot catch a pre-tokenizer difference at all, because both halves of
your own implementation share it.

The second reason decoding is not trivial is streaming. Bytes arrive one id at a time, and a single character
can be split across two ids - the holdback example below is exactly that, four bytes in two tokens:

<!-- facts: tokenizer.tok-holdback -->
`\U0001f9cb` encodes to `[123908, 233]` - one character, 2 tokens.

| Id | Bytes so far | Whole UTF-8 characters | Bytes held back | May print |
|---|---|---|---|---|
| 123908 | 3 | 0 | 3 | nothing |
| 233 | 4 | 4 | 0 | the character |
<!-- /facts -->

<figure class="book-figure">{{#include ../figures/11-utf8-holdback.svg}}</figure>

*Figure 11.2 - one character, two tokens. After the first id there are three bytes and zero whole characters, so a streamer must print nothing and hold all three; the second id completes the sequence. The rule is the last line: print the longest prefix that ends on a character boundary, keep the rest.*

A decoder that hands its bytes to the terminal as they arrive prints three invalid bytes, and the terminal shows
replacement characters. The engine's holdback is a byte scanner and nothing more:

<!-- code: src/tokenizer.rs::complete_utf8_prefix_len@e004e97 -->
```rust
/// character boundary.
///
/// Mirrors llama.cpp's `format_incomplete_utf8` holdback: when a multi-byte
/// character is split across two tokens, the trailing bytes are kept until the
/// character completes, so streamed output never contains U+FFFD.
pub fn complete_utf8_prefix_len(bytes: &[u8]) -> usize {
    let mut end = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let len = if b < 0x80 {
            1
        } else if b & 0xE0 == 0xC0 {
            2
        } else if b & 0xF0 == 0xE0 {
            3
        } else if b & 0xF8 == 0xF0 {
            4
        } else {
            1 // stray continuation byte: consume it as one unit
        };
        if i + len > bytes.len() {
            break; // incomplete trailing character
        }
        i += len;
        end = i;
    }
    end
}
```
<!-- /code -->

The leading byte of a UTF-8 sequence states its own length; `0b110xxxxx` is two bytes, `0b1110xxxx` three,
`0b11110xxx` four. So the rule is: walk the bytes, stop at the first sequence that runs past the end, and return
the offset of the last complete character. The `else` arm is not dead code - a stray continuation byte is a
corrupt sequence, and treating it as one byte lets the decoder make progress instead of stalling forever on data
it cannot parse.

**How to test a tokenizer, then.** Not by decoding the model's answers: compare ids, one string at a time,
against the reference. That is what this chapter's instrument does, and what the project does: fifteen strings,
fifteen exact id comparisons, a mismatch is a failure with the string printed. A tokenizer bug that reaches you
as a bad answer costs a week; a tokenizer bug that reaches you as a failing fixture costs a minute.

## Dialects seen in the wild

The file names one engine (`tokenizer.ggml.model`) and, inside the byte-level BPE engine, one pre-tokenizer
family (`tokenizer.ggml.pre`). What each family does, and which of them this book measures:

| Family | Engine / `pre` value | Space handling | What it does to digits | Measured here |
|---|---|---|---|---|
| GPT-2 style | `gpt2` + `jina-v1-en` | one optional space joins the piece | one run, no limit | no - documented from the engine's enum |
| Qwen2 style | `gpt2` + `qwen2` | one optional non-letter joins a letter run | one digit per id | **yes** - this model |
| Llama-3 style | `gpt2` + `llama-bpe` | same as Qwen2 | up to three digits per id | no |
| SentencePiece | `llama` | a leading U+2581 (the SPM space mark) is prefixed to each segment | whatever the scores prefer | no |
| Unigram | `t5` | text is rewritten by a precompiled charsmap first | whichever segment wins the Viterbi walk | no |
| WordPiece | `bert` | every word gets a phantom U+2581 prefix, greedy longest match | greedy longest match | no |
| vocabulary-less | `none` / `no_vocab` | none - there are no text ids | refused at the checked entry points | no |

One row of that table is measured on this model and the rest are read out of the engine's own documentation of
each dialect. The distinction matters: an unmeasured row is a claim about what other people's tokenizers do, and
the book marks it as such rather than dressing it in the authority of a number.

## Project

**Build step S11 · the tokenizer conformance suite.** Build a fixture set of awkward strings - leading spaces,
doubled spaces, non-ASCII, emoji, a lone combining mark, a string longer than the context - and compare your ids
with the reference tokenizer's, one string at a time. The fifteen strings in this chapter are a starting point,
not a standard; add the cases your own users type.

Do not test by decoding the model's answers. Test ids directly. A tokenizer bug that shows up as a bad answer
is a week of your life.

## Deliverable

- `encode` and `decode` driven from the model file, with a fixture-based conformance test
- A table naming which pre-tokenization families your engine supports and which it refuses
- A recorded diff against the reference tokenizer over your awkward fixture set

## How you know you passed

- Every fixture string produces identical ids to the reference, including the empty string and a single space.
- An unsupported dialect is refused with a message naming the field, not tokenized approximately.
- You can explain one real case where the same text tokenizes differently across two model files, and why.

## Reading

- code: `src/tokenizer.rs`, `src/tokenizer/nfc.rs` at the book's [pinned baseline](../appendix/baseline.md)
- decisions: ADR-0042 (the tokenizer applies the model's declared NFC normalizer), ADR-0043 (a special token
  is declared by the file), ADR-0044 (the normalizer follows the pre-tokenizer family), ADR-0045 (the engine
  dispatch is a match on `tokenizer.ggml.model`), ADR-0052 (vocabulary-less files refuse at the checked entry
  points)
- docs: `docs/CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md`
- reported, not measured here: llama.cpp's `llama-vocab.cpp` (the label-to-pattern table) and
  `convert_hf_to_gguf.py` (the converter that writes `tokenizer.ggml.pre`); HuggingFace `tokenizers` 0.23.3,
  which Lesson 1 times against this chapter's instrument on the model's own `tokenizer.json`; the word caches
  those libraries carry - `tokenizers` v1's `word_cache.rs`, crusoecloud's `fastokens` prefix and segment
  caches, and the note in `tiktoken/src/lib.rs` on why its author deleted the LRU he had written
- [bpe] Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units*
  (arXiv 2015, ACL 2016) - arXiv:1508.07909
- [gpt2] Radford, Wu, Child, Luan, Amodei and Sutskever, *Language Models are Unsupervised Multitask
  Learners* (OpenAI, 2019) - no arXiv ID (technical report)
- [jm] Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft) - no arXiv ID (book; the
  tokenization chapter)

## Backfill

- [x] Question 1: Why can the same visible text produce two id sequences? (normalizer, pre-tokenizer, and what the file does not record) - The model file's declared `pre` dialect and normalizer decide: the same bytes split differently under GPT-2, Llama-3, whitespace or SentencePiece families, and normalization (Lesson 3's NFC) can change the ids before any merge runs. The book's tokenizer is compared id-for-id with the model family's reference tokenizer on 15 fixtures, so a dialect mismatch is a failure rather than a statistic.
- [x] Question 2: Where does the algorithm end and the dialect begin? (one merge loop, one regex table) - The merge loop is one algorithm over the vocabulary and merge table read from the file; the dialect is the pre-tokenizer regex table, the normalizer, and the special-token rules. One algorithm, many dialects: the file names which one it expects, and the chapter's job is to read that name rather than guess.
- [x] Question 3: What must never be silent? (a missing byte token, an unsupported dialect, a special token inferred from its name) - A missing byte token makes some input unrepresentable; an unsupported pre-tokenizer dialect or a special token inferred from its spelling rather than its declared id is a silent mis-tokenization. Lesson 4 refuses those instead of falling back, and byte fallback covers every byte only when its tokens exist.
- [x] Question 4: What does a round trip actually prove? (bytes survive, text may not) - Bytes survive only when every byte maps to a token and decoding concatenates them back; text may not survive because normalization can merge distinct byte strings and special tokens are not ordinary text. Round-trip equality is therefore a byte-level check (the chapter's witness), not a bijection between strings and id sequences - Lesson 5.

<!-- facts: tokenizer-witness.provenance -->
*`scripts/tok-check.py`; runs the model family's reference tokenizer on the same fixtures and compares ids with the book's instrument; 15 of 15 fixtures agree; a mismatch is a failure, not a statistic. Raw numbers: `facts/tokenizer-witness.json`.*
<!-- /facts -->

<!-- facts: tokenizer.provenance -->
*`scripts/tok.py`; encodes a fixture set of awkward strings from the vocabulary and merges inside the GGUF, and decodes the ids back; the ids are compared one by one against the reference tokenizer implementation (scripts/tok-check.py, HuggingFace `tokenizers` on the model family's own `tokenizer.json`); on **aarch64, Linux 7.0.0-1027-nvidia, python 3.14.10, regex 2026.9.29**; exact id equality on every fixture string; nothing here is averaged. Command: see [the provenance index](../appendix/provenance.md#tokenizer). Raw numbers: `facts/tokenizer.json`.*
<!-- /facts -->
