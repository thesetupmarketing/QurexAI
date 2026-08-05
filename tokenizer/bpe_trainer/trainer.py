"""
Custom BPE (Byte Pair Encoding) Tokenizer Trainer
100% from scratch — no OpenAI, no HuggingFace pre-trained vocab.
Trains entirely on YOUR corpus and saves to storage/tokenizer/.
"""

import re
import json
import os
from collections import defaultdict


# ── Special Tokens ────────────────────────────────────────────────────────────
SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<EOS>": 2,
    "<BOS>": 3,
}
END_OF_WORD = "</w>"  # Marks word boundaries inside the BPE algorithm


# ── Step 1: Pre-tokenize text into words ──────────────────────────────────────
def pre_tokenize(text: str) -> list[str]:
    """Split raw text into words, handling punctuation cleanly."""
    # Keep apostrophes inside contractions (don't, I'm etc.)
    text = text.strip()
    # Split on spaces and most punctuation, but keep letter/digit sequences
    words = re.findall(r"[a-zA-Z0-9']+|[^a-zA-Z0-9'\s]", text)
    return [w for w in words if w.strip()]


# ── Step 2: Build initial character-level word frequencies ───────────────────
def build_word_freq(corpus_lines: list[str]) -> dict[str, int]:
    """
    Returns a dict mapping space-separated character sequences to frequency.
    Example: "hello" → "h e l l o </w>" : 42
    """
    freq = defaultdict(int)
    for line in corpus_lines:
        for word in pre_tokenize(line):
            # Represent word as space-separated chars with end-of-word marker
            char_seq = " ".join(list(word)) + " " + END_OF_WORD
            freq[char_seq] += 1
    return dict(freq)


# ── Step 3: Count adjacent symbol pair frequencies ───────────────────────────
def get_pair_stats(word_freq: dict[str, int]) -> dict[tuple, int]:
    """Count how often each adjacent pair of symbols appears across all words."""
    pairs = defaultdict(int)
    for word, freq in word_freq.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs


# ── Step 4: Apply a single BPE merge ─────────────────────────────────────────
def apply_merge(pair: tuple[str, str], word_freq: dict[str, int]) -> dict[str, int]:
    """Merge all occurrences of (a, b) → ab in every word."""
    new_freq = {}
    bigram = " ".join(pair)
    merged = "".join(pair)
    for word, freq in word_freq.items():
        new_word = word.replace(bigram, merged)
        new_freq[new_word] = freq
    return new_freq


# ── Main Training Function ────────────────────────────────────────────────────
def train_bpe(
    corpus_lines: list[str],
    vocab_size: int = 8000,
    min_freq: int = 2,
    save_dir: str = None,
    verbose: bool = True,
) -> tuple[dict, list]:
    """
    Train a BPE tokenizer on a list of text lines.

    Args:
        corpus_lines: List of raw text strings (your training data).
        vocab_size:   Target vocabulary size (default 8000).
        min_freq:     Minimum pair frequency to consider for merging.
        save_dir:     Directory to save vocab.json and merges.txt.
        verbose:      Print progress.

    Returns:
        vocab:  {token_string: int_id}
        merges: list of (a, b) tuples in merge order
    """
    if verbose:
        print(f"[BPE Trainer] Building word frequency table from {len(corpus_lines):,} lines...")
    word_freq = build_word_freq(corpus_lines)

    # Collect all unique base characters as initial vocab
    base_chars = set()
    for word in word_freq:
        for sym in word.split():
            base_chars.add(sym)

    # Build initial vocab: special tokens first, then base chars
    vocab = dict(SPECIAL_TOKENS)
    for char in sorted(base_chars):
        if char not in vocab:
            vocab[char] = len(vocab)

    merges = []
    num_merges_needed = vocab_size - len(vocab)

    if verbose:
        print(f"[BPE Trainer] Initial vocab size: {len(vocab)} chars | Target: {vocab_size} | Merges needed: {num_merges_needed}")

    for i in range(num_merges_needed):
        pair_stats = get_pair_stats(word_freq)

        if not pair_stats:
            if verbose:
                print("[BPE Trainer] No more pairs to merge. Stopping early.")
            break

        # Pick the most frequent pair
        best_pair = max(pair_stats, key=lambda p: pair_stats[p])
        best_freq = pair_stats[best_pair]

        if best_freq < min_freq:
            if verbose:
                print(f"[BPE Trainer] Best pair frequency ({best_freq}) below min_freq ({min_freq}). Stopping.")
            break

        # Merge
        merged_token = "".join(best_pair)
        merges.append(best_pair)
        word_freq = apply_merge(best_pair, word_freq)

        # Add merged token to vocab
        if merged_token not in vocab:
            vocab[merged_token] = len(vocab)

        if verbose and (i + 1) % 500 == 0:
            print(f"[BPE Trainer] Merge {i+1:,}/{num_merges_needed:,} — vocab size: {len(vocab):,} — best pair: {best_pair!r} (freq={best_freq:,})")

    if verbose:
        print(f"\n[BPE Trainer] ✓ Training complete! Final vocab size: {len(vocab):,} tokens, {len(merges):,} merges.")

    # Save to disk
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        vocab_path = os.path.join(save_dir, "vocab.json")
        merges_path = os.path.join(save_dir, "merges.txt")

        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)

        with open(merges_path, "w", encoding="utf-8") as f:
            for a, b in merges:
                f.write(f"{a} {b}\n")

        print(f"[BPE Trainer] ✓ Saved vocab  → {vocab_path}")
        print(f"[BPE Trainer] ✓ Saved merges → {merges_path}")

    return vocab, merges
