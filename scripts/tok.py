#!/usr/bin/env python3
"""tok.py - the book's tokenizer instrument: GGUF vocabulary in, token ids out.

This is a measuring instrument, not the deliverable. The chapter's exercise is a tokenizer of your own inside
your engine; this script exists so that the chapter's ids, counts and round-trip results are produced from a
real model file instead of typed, and so the reader has a second opinion when their own encoder disagrees.

It reads the two arrays that decide everything - `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` - plus the
three metadata keys that say what to do with them (`model`, `pre`, `token_type`), and implements the two halves
of byte-level BPE:

  * the pre-tokenizer: one regular expression, selected by `tokenizer.ggml.pre`, that cuts the text into
    pieces no merge may cross;
  * the merge loop: repeatedly join the adjacent pair with the lowest merge rank, then look each surviving
    piece up in the vocabulary.

Byte-level encoding matters before either: every byte of the pre-tokenized piece is mapped to a printable
character (`!` stays `!`, a space becomes `\u0120`, and so on), because the file's vocabulary is a list of
strings and a byte value like 0x0A has no printable form of its own.

Two further outputs are measured, not read out of the file:

  * the byte map (which of the 256 byte values is its own printable mark, and where those marks sit in the
    id space), because it is the one table a vocabulary dump makes a reader ask about;
  * `--time`: what the loop costs. A seeded corpus of 100,000 characters is encoded by this instrument and,
    with `--ref`, by the model family's own `tokenizer.json` through HuggingFace `tokenizers`, and one long
    unbroken piece is swept in length - the piece is where the O(n^2) scan of `bpe` would show.

Usage:
    python3 scripts/tok.py FILE [--out facts/tokenizer.json] [--fixtures]
    python3 scripts/tok.py FILE --time [--ref tokenizer.json] [--out facts/tok-time.json]

`--fixtures` prints one line per fixture string (the escape form, the ids, the decoded text) and is what a
reader runs when a fixture in their own engine disagrees with the table in the chapter.

Requires the `regex` module for `\\p{L}` / `\\p{N}`: Python's built-in `re` has no Unicode property classes.
`--ref` additionally needs `tokenizers`; everything else is the standard library - the GGUF is parsed here,
so no third-party GGUF reader is involved.
"""

import argparse
import hashlib
import importlib.util
import json
import pathlib
import platform
import random
import statistics
import sys
import time

import unicodedata

import deps

regex = deps.need("regex")

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The pre-tokenizer rule this book measures, as `tokenizer.json` spells it for `tokenizer.ggml.pre = "qwen2"`
# (Qwen2/Qwen2.5/Qwen3). Read it as seven alternatives, tried left to right at each position:
#   contraction suffixes | optional non-letter + letters | a single digit | optional space + symbols + newlines
#   | newline runs | whitespace not followed by more text | whitespace
# The engine keeps the same list as variants of one enum (`PreTokenizer::Qwen2` .. `Whitespace`); what differs
# between dialects is this string and nothing else.
QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def bytes_to_unicode():
    """The GPT-2 byte encoder: a printable stand-in for every one of the 256 byte values."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_CHAR = bytes_to_unicode()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}


class Reader:
    """Just enough GGUF to read the three tokenizer arrays; `scripts/gguf-inspect.py` is the full reader."""

    def __init__(self, buf, pos=0):
        self.buf, self.pos = buf, pos

    def take(self, n):
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self):
        return int.from_bytes(self.take(4), "little")

    def u64(self):
        return int.from_bytes(self.take(8), "little")

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, vtype):
        simple = {0: (1, False), 1: (1, True), 2: (2, False), 3: (2, True), 4: (4, False), 5: (4, True),
                  6: (4, None), 7: (1, False)}
        if vtype in simple:
            size, signed = simple[vtype]
            raw = self.take(size)
            if signed is None:
                import struct
                return struct.unpack("<f", raw)[0]
            return int.from_bytes(raw, "little", signed=signed)
        if vtype == 8:
            return self.string()
        if vtype == 9:  # array: element type, then count, then the elements
            etype, count = self.u32(), self.u64()
            return [self.value(etype) for _ in range(count)]
        if vtype == 10:
            return int.from_bytes(self.take(8), "little")
        if vtype == 11:
            return int.from_bytes(self.take(8), "little", signed=True)
        if vtype == 12:
            import struct
            return struct.unpack("<d", self.take(8))[0]
        raise SystemExit(f"gguf: unknown value type {vtype} at byte {self.pos}")


def read_tokenizer(path):
    """Pull the tokenizer arrays out of a GGUF, in full - the chapter quotes their counts and their first rows."""
    buf = open(path, "rb").read()
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    r.u32(), r.u64()            # version, n_tensors
    n_kv = r.u64()
    want = {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.chat_template"}
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        vtype = r.u32()
        val = r.value(vtype)
        if key in want:
            meta[key] = val
    missing = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"} - set(meta)
    if missing:
        raise SystemExit(f"{path}: no tokenizer arrays ({', '.join(sorted(missing))})")
    return meta


def load_vocab(path):
    meta = read_tokenizer(path)
    tokens = meta["tokenizer.ggml.tokens"]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    merges = {}
    for rank, line in enumerate(meta["tokenizer.ggml.merges"]):
        a, b = line.split(" ")
        merges[(a, b)] = rank
    types = meta.get("tokenizer.ggml.token_type", [])
    return {
        "tokens": tokens,
        "vocab": vocab,
        "merges": merges,
        "types": types,
        "model": meta.get("tokenizer.ggml.model"),
        "pre": meta.get("tokenizer.ggml.pre"),
    }


def pre_tokenize(text):
    """Cut the text where no merge may cross. One regex, seven alternatives, leftmost-longest per branch."""
    return [m.group(0) for m in regex.finditer(QWEN2_PATTERN, text)]


def bpe(piece, merges):
    """The merge loop: join the lowest-ranked adjacent pair, repeat until no pair is in the table."""
    word = list(piece)
    while True:
        best = None
        for i in range(len(word) - 1):
            rank = merges.get((word[i], word[i + 1]))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i)
        if best is None:
            return word
        _, i = best
        word[i:i + 2] = [word[i] + word[i + 1]]


SPECIAL_TYPE_NAMES = {2: "unknown", 3: "control", 4: "user-defined", 5: "unused", 6: "byte"}


def special_tokens(tok):
    """The tokens the engine treats as special: token_type 2 (unknown), 3 (control) or 4 (user-defined), never by spelling.

    Type 5 (`unused`) and type 6 (`byte`) are reported in the histogram but are not part of the engine's
    `special_tokens` table (see `Tokenizer::load` in `src/tokenizer.rs`).
    """
    out = []
    for i, t in enumerate(tok["types"]):
        if t in (2, 3, 4):
            out.append((tok["tokens"][i], i, SPECIAL_TYPE_NAMES[t]))
    return out


def encode(tok, text, specials=()):
    """Text to ids: the byte-level step, then the merge loop, with declared specials matched first.

    The order is the engine's (`Tokenizer::encode`): the earliest special token wins, the text before it is
    encoded normally, the special contributes its own id, and the scan resumes after it. With `specials`
    empty this is a pure BPE pass - which is how the chapter measures what "declared" is worth.
    """
    if specials:
        best = None
        for s, i in specials:
            pos = text.find(s)
            if pos >= 0 and (best is None or pos < best[0] or (pos == best[0] and len(s) > len(best[1]))):
                best = (pos, s, i)
        if best is not None:
            pos, s, i = best
            return (encode(tok, text[:pos], specials) + [i]
                    + encode(tok, text[pos + len(s):], specials))
    ids = []
    for piece in pre_tokenize(text):
        marked = "".join(BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
        for merged in bpe(marked, tok["merges"]):
            ids.append(tok["vocab"][merged])
    return ids


def decode(tok, ids):
    """Ids to bytes. Ids that name no token are kept as a placeholder rather than dropped."""
    out = bytearray()
    for i in ids:
        if i >= len(tok["tokens"]):
            out += b"?"
            continue
        for c in tok["tokens"][i]:
            out.append(CHAR_TO_BYTE.get(c, ord("?")))
    return bytes(out)


def merge_trace(tok, piece, limit=12):
    """The merge loop with its decisions kept, for the figure: the units after each round, not the string.

    The joined text never changes - only where the cuts are - so a state recorded as a string is the same six
    characters every round. The units are the thing.
    """
    marked = "".join(BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
    word = list(marked)
    trace = [{"round": 0, "pair": None, "rank": None, "units": list(word)}]
    while len(trace) <= limit:
        best = None
        for i in range(len(word) - 1):
            rank = tok["merges"].get((word[i], word[i + 1]))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i)
        if best is None:
            break
        rank, i = best
        pair = (word[i], word[i + 1])
        word[i:i + 2] = [word[i] + word[i + 1]]
        trace.append({"round": len(trace), "pair": [pair[0], pair[1]], "rank": rank, "units": list(word)})
    return trace


def complete_utf8_prefix_len(b):
    """How many leading bytes of `b` are whole UTF-8 characters - the streaming decoder's holdback rule."""
    end, i = 0, 0
    while i < len(b):
        c = b[i]
        n = 1 if c < 0x80 else 2 if c & 0xE0 == 0xC0 else 3 if c & 0xF0 == 0xE0 else 4 if c & 0xF8 == 0xF0 else 1
        if i + n > len(b):
            break
        i += n
        end = i
    return end


def holdback(tok):
    """One character split across tokens: what a streamer may print after each id, and what it must hold.

    The holdback is only interesting when a UTF-8 sequence straddles two ids, so the fixture is chosen by
    measurement - the first candidate whose bytes end mid-character after some id.
    """
    for text in ("\U0001f9cb", "\U0001d54f", "\u0e01\u0e33", "\U0001f642"):
        ids = encode(tok, text)
        rows, acc = [], bytearray()
        for i in ids:
            acc += decode(tok, [i])
            whole = complete_utf8_prefix_len(bytes(acc))
            rows.append({"id": i, "token": tok["tokens"][i] if i < len(tok["tokens"]) else None,
                         "bytes": len(acc), "whole": whole, "held_back": len(acc) - whole})
        if any(r["held_back"] > 0 for r in rows):
            return {"text": escaped(text), "ids": ids, "rows": rows, "splits": True}
    return {"text": "none", "ids": [], "rows": [], "splits": False}


# The timing corpus: a fixed word list and a fixed seed, so the same bytes are encoded on every machine
# without shipping a text file - and the corpus is not a claim about anyone's prose.
CORPUS_WORDS = (
    "the of and to in a is that for it was on with as be at by this had not are but from or have an they "
    "which one you were her all she there would their we him been has when who will more no if out so said "
    "what up its about into than them can only other new some could time these two may then do first any my "
    "now such like our over man me even most made after also did many before must through back years where "
    "much your way well down should because each just those people mr how too little state good very make "
    "world still own see men work long get here between both life being under never day same another know "
    "while last might us great old year off come since against go came right used take three"
).split()
CORPUS_SEED = 20261221
CORPUS_CHARS = 100_000
# The unbroken pieces the sweep lengthens: a letter run is one piece under the `qwen2` rule, so the merge loop
# sees all of it - which is where a rescanning loop and a heap diverge.
SWEEP_CHARS = (64, 128, 256, 512, 1024, 2048)


def byte_map(tok):
    """The GPT-2 byte map counted, and where the file keeps those marks as ids.

    The map itself is fixed - the same twenty lines since GPT-2 - so its counts are arithmetic on it. Whether
    the file carries all of the marks as entries, and where they sit, is read out of the vocabulary: a
    byte-level vocabulary that skipped one of them would have no way to encode that byte.
    """
    marks = BYTE_TO_CHAR
    identity = sum(1 for b, c in marks.items() if ord(c) == b)
    samples = []
    for b in (0x20, 0x0A, 0xE4):
        c = marks[b]
        samples.append({"byte": b, "mark": c, "codepoint": f"U+{ord(c):04X}", "identity": ord(c) == b})
    ids = sorted(tok["vocab"][c] for c in marks.values() if c in tok["vocab"])
    first_merge = (ids[-1] + 1) if ids else None
    merges, n_special, tokens = len(tok["merges"]), len(special_tokens(tok)), len(tok["tokens"])
    in_byte_order = tok["tokens"][:len(marks)] == [marks[b] for b in range(len(marks))]
    # The reserved slots the writer never filled are their own block: they are ids in the file (so a count
    # has to include them) but they are not specials, which is the distinction Lesson 4 draws.
    unused = [i for i, t in enumerate(tok["types"]) if t == 5]
    special_ids = [i for i, t in enumerate(tok["types"]) if t in (2, 3, 4)]
    tail = (first_merge + merges) if first_merge is not None else None
    return {
        "bytes": len(marks),
        "identity": identity,
        "shifted": len(marks) - identity,
        "samples": samples,
        "byte_ids": len(ids),
        "byte_ids_first": ids[0] if ids else None,
        "byte_ids_last": ids[-1] if ids else None,
        "byte_ids_are_0_to_255": ids == list(range(len(marks))),
        "byte_ids_in_byte_order": in_byte_order,
        "first_merge_id": first_merge,
        "merge_ids_last": (first_merge + merges - 1) if first_merge is not None else None,
        "special_ids_first": tail,
        "special_ids_last": (tail + n_special - 1) if tail is not None else None,
        "specials_are_contiguous": special_ids == list(range(tail, tail + n_special)) if tail is not None else False,
        "unused_ids_first": (tail + n_special) if tail is not None else None,
        "unused_ids_last": tokens - 1,
        "unused_are_contiguous": unused == list(range(tail + n_special, tokens)) if tail is not None else False,
        "merges": merges,
        "n_special": n_special,
        "n_unused": len(unused),
        "tokens": tokens,
        "closure": (tail + n_special + len(unused) == tokens) if tail is not None else False,
    }


def corpus(n_chars=CORPUS_CHARS, seed=CORPUS_SEED):
    """A seeded stream of English words cut to `n_chars` characters. Returns the text."""
    rng = random.Random(seed)
    out, size = [], 0
    while size < n_chars:
        w = CORPUS_WORDS[rng.randrange(len(CORPUS_WORDS))]
        out.append(w)
        size += len(w) + 1
    return " ".join(out)[:n_chars]


def timed(fn, runs):
    """`runs` timings of the same call, in milliseconds. No warm-up run is discarded, and every one is kept."""
    ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return {"runs": runs, "median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms)}


def shorten(path):
    """A path with the home directory shortened to `~`, so a recorded command can be published."""
    shown = str(path)
    home = str(pathlib.Path.home())
    return ("~" + shown[len(home):]) if shown.startswith(home) else shown


def invocation(model_path, extra="", out="facts/tokenizer.json"):
    """The command as it was run, with the home directory shortened."""
    return f"python3 scripts/tok.py {shorten(model_path)}{extra} --out {out}"


def collect_time(path, ref_path=None):
    """What the loop costs: a seeded corpus, one long piece swept in length, and the reference beside both.

    The timed call is `encode` with no normalizer and no declared specials - the raw pass, the same one the
    fixture table reports - so what is timed is the pre-tokenizer, the byte map, the merge loop and the
    vocabulary lookup, and nothing else.
    """
    tok = load_vocab(path)
    text = corpus()
    pieces = pre_tokenize(text)
    lengths = sorted(len(p) for p in pieces)
    ids = encode(tok, text)
    here = timed(lambda: encode(tok, text), 7)
    here.update({"tokens": len(ids), "tokens_per_s": len(ids) / (here["median_ms"] / 1e3)})
    long_piece = "a" * 200
    out = {
        "script": "scripts/tok.py",
        "machine": f"{platform.machine()}, {platform.system()} {platform.release()}",
        "compiler": f"python {platform.python_version()}, regex {regex.__version__}",
        "invocation": invocation(
            path,
            f" --time{'' if not ref_path else ' --ref ' + shorten(ref_path)}",
            out="facts/tok-time.json",
        ),
        "gguf": {"file": pathlib.Path(path).name,
                 "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()},
        "corpus": {
            "chars": len(text), "bytes": len(text.encode("utf-8")), "words": len(CORPUS_WORDS),
            "seed": CORPUS_SEED,
            "pieces": len(pieces),
            "piece_chars_median": lengths[len(lengths) // 2],
            "piece_chars_p90": lengths[int(len(lengths) * 0.9)],
            "piece_chars_max": lengths[-1],
            "tokens": len(ids),
        },
        "instrument": here,
        "long_piece": {"chars": len(long_piece), "tokens": len(encode(tok, long_piece)),
                       "instrument": timed(lambda: encode(tok, long_piece), 21)},
        "long_sweep": [],
    }
    del long_piece
    for n in SWEEP_CHARS:
        s = "a" * n
        out["long_sweep"].append({"chars": n, "tokens": len(encode(tok, s)),
                                  "instrument": timed(lambda s=s: encode(tok, s), 3)})
    if ref_path:
        tokenizers = deps.need("tokenizers")
        ref = tokenizers.Tokenizer.from_file(str(ref_path))
        ref.no_padding()
        ref.no_truncation()
        ref_ids = ref.encode(text, add_special_tokens=False).ids
        r = timed(lambda: ref.encode(text, add_special_tokens=False), 7)
        r.update({"tokens": len(ref_ids), "tokens_per_s": len(ref_ids) / (r["median_ms"] / 1e3),
                  "ids_agree_with_instrument": ref_ids == ids})
        raw = open(ref_path, "rb").read()
        out["reference"] = {
            "tool": f"tokenizers {tokenizers.__version__}",
            "source": "Qwen2.5-0.5B-Instruct tokenizer.json",
            "file": pathlib.Path(ref_path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            **r,
        }
        out["compiler"] += f", tokenizers {tokenizers.__version__}"
        lp = "a" * 200
        lp_ref = timed(lambda: ref.encode(lp, add_special_tokens=False), 21)
        lp_ref["tokens"] = len(ref.encode(lp, add_special_tokens=False).ids)
        out["long_piece"]["reference"] = lp_ref
        out["long_piece"]["ids_agree"] = lp_ref["tokens"] == out["long_piece"]["tokens"]
        for row in out["long_sweep"]:
            s = "a" * row["chars"]
            row["reference"] = timed(lambda s=s: ref.encode(s, add_special_tokens=False), 21)
    return out


# The fixture set: the awkward strings a tokenizer fails on, in the order the chapter's table lists them.
# Every entry is (a short name, the text). Escapes are printed, never the raw control characters.
FIXTURES = [
    ("empty", ""),
    ("one space", " "),
    ("plain word", "hello"),
    ("leading space", " hello"),
    ("two spaces", "hello  world"),
    ("precomposed", "H\u00e9llo"),
    ("combining mark", "He\u0301llo"),
    ("cjk", "\u4e2d\u6587"),
    ("emoji", "\U0001f642"),
    ("newlines", "line\n\nbreak"),
    ("digits", "1234567890"),
    ("contraction", "don't"),
    ("special text", "<|im_start|>system"),
    ("tab", "a\tb"),
    ("long", "a" * 200),
]


def escaped(text):
    """An ASCII form of a fixture, so a control character is visible in a table rather than invisible."""
    return text.encode("unicode_escape").decode("ascii")


def collect(path):
    tok = load_vocab(path)
    type_hist = {}
    for t in tok["types"]:
        type_hist[str(t)] = type_hist.get(str(t), 0) + 1
    specials = [(s, i) for s, i, _ in special_tokens(tok)]
    fixtures = []
    for name, text in FIXTURES:
        raw = encode(tok, text)                                  # no normalizer, no declared specials
        nfc = encode(tok, unicodedata.normalize("NFC", text))     # the file's declared normalizer
        engine = encode(tok, unicodedata.normalize("NFC", text), specials)   # what the engine does
        back = decode(tok, engine)
        try:
            roundtrip = back.decode("utf-8")
        except UnicodeDecodeError:
            roundtrip = None
        fixtures.append({
            "name": name,
            "text": escaped(text),
            "chars": len(text),
            "bytes": len(text.encode("utf-8")),
            "ids_raw": raw,
            "ids_nfc": nfc,
            "ids": engine,
            "n_ids": len(engine),
            "decoded": escaped(roundtrip) if roundtrip is not None else None,
            "decodes_as_text": roundtrip is not None,
            "roundtrip_same": roundtrip == text,
            "nfc_same": unicodedata.normalize("NFC", text) == text,
            "nfc_changes_ids": raw != nfc,
            "specials_change_ids": nfc != engine,
        })
    return {
        "script": "scripts/tok.py",
        "machine": f"{platform.machine()}, {platform.system()} {platform.release()}",
        "compiler": f"python {platform.python_version()}, regex {regex.__version__}",
        "invocation": invocation(path),
        "gguf": {
            "file": pathlib.Path(path).name,
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "tokens": len(tok["tokens"]),
            "merges": len(tok["merges"]),
            "model": tok["model"],
            "pre": tok["pre"],
            "token_type_counts": type_hist,
            "first_tokens": tok["tokens"][:8],
            "first_merges": [f"{a} {b}" for (a, b) in list(tok["merges"])[:8]],
            "byte_tokens": sum(1 for t in tok["tokens"] if len(t) == 1 and t in CHAR_TO_BYTE),
            "special_tokens": [{"token": s, "id": i, "type": ty} for s, i, ty in special_tokens(tok)][:12],
            "n_special": len(special_tokens(tok)),
            "n_unused": type_hist.get("5", 0),
        },
        "pre_pattern": QWEN2_PATTERN,
        "byte_map": byte_map(tok),
        "fixtures": fixtures,
        "merge_trace": merge_trace(tok, " hello"),
        "holdback": holdback(tok),
        "summary": {
            "fixtures": len(fixtures),
            "roundtrip_differs": [f["name"] for f in fixtures if not f["roundtrip_same"]],
            "ids_total": sum(f["n_ids"] for f in fixtures),
            "nfc_changes": [f["name"] for f in fixtures if f["nfc_changes_ids"]],
            "engine_vs_raw": [f["name"] for f in fixtures if f["ids"] != f["ids_raw"]],
            "specials_change": [f["name"] for f in fixtures if f["specials_change_ids"]],
            "bytes_total": sum(f["bytes"] for f in fixtures),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", help="path to a .gguf file")
    ap.add_argument("--out", default=str(ROOT / "facts" / "tokenizer.json"))
    ap.add_argument("--fixtures", action="store_true")
    ap.add_argument("--time", action="store_true",
                    help="measure what the loop costs; writes facts/tok-time.json")
    ap.add_argument("--ref", help="the model family's tokenizer.json, timed beside this instrument")
    args = ap.parse_args()
    if not args.model:
        ap.error("a .gguf file is required")
    if args.time:
        facts = collect_time(args.model, args.ref)
        out = pathlib.Path(args.out if args.out != str(ROOT / "facts" / "tokenizer.json")
                           else ROOT / "facts" / "tok-time.json")
        out.write_text(json.dumps(facts, indent=1, ensure_ascii=True) + "\n")
        shown = out.relative_to(ROOT) if out.is_absolute() else out
        inst = facts["instrument"]
        print(f"wrote {shown}: {facts['corpus']['chars']} chars, {facts['corpus']['pieces']} pieces, "
              f"{inst['tokens']} tokens, median {inst['median_ms']:.1f} ms")
        if "reference" in facts:
            ref = facts["reference"]
            print(f"reference {ref['tool']}: median {ref['median_ms']:.1f} ms, "
                  f"ids agree: {ref['ids_agree_with_instrument']}")
        return 0
    facts = collect(args.model)
    if args.fixtures:
        for f in facts["fixtures"]:
            print(f"{f['name']:16s} {f['text'][:30]:32s} ids={f['ids']}")
        return 0
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(facts, indent=1, ensure_ascii=True) + "\n")
    shown = out.relative_to(ROOT) if out.is_absolute() else out
    print(f"wrote {shown}: {facts['gguf']['tokens']} tokens, {facts['gguf']['merges']} merges, "
          f"{len(facts['fixtures'])} fixtures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
