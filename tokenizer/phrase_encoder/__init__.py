"""
Custom BPE Tokenizer — 100% trained on YOUR data.
No tiktoken, no OpenAI vocab. Uses vocab.json + merges.txt
produced by tokenizer/bpe_trainer/trainer.py.
"""

import json
import os
import re

# Path to the trained tokenizer files
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TOKENIZER_DIR = os.path.join(_BASE_DIR, "storage", "tokenizer")
_VOCAB_PATH = os.path.join(_TOKENIZER_DIR, "vocab.json")
_MERGES_PATH = os.path.join(_TOKENIZER_DIR, "merges.txt")

END_OF_WORD = "</w>"


def _pre_tokenize(text: str) -> list[str]:
    """Split raw text into words the same way the trainer did."""
    text = text.strip()
    words = re.findall(r"[a-zA-Z0-9']+|[^a-zA-Z0-9'\s]", text)
    return [w for w in words if w.strip()]


class CustomTokenizer:
    """
    Phase 2: Custom BPE Tokenizer trained from scratch on YOUR corpus.
    Vocabulary and merges are loaded from storage/tokenizer/.
    """

    def __init__(self):
        self.vocab: dict[str, int] = {}       # token_str → id
        self.id_to_token: dict[int, str] = {} # id → token_str
        self.merges: list[tuple[str, str]] = []
        self._merge_set: dict[tuple, str] = {}  # fast lookup: (a,b) → merged
        self._merge_ranks: dict[tuple, int] = {}  # fast lookup: (a,b) → rank (lower = higher priority)
        self._word_cache: dict[str, list[int]] = {}  # word → encoded IDs cache

        # Special token IDs (must match trainer.py SPECIAL_TOKENS)
        self.pad_id = 0
        self.unk_id = 1
        self.eos_id = 2
        self.bos_id = 3

        self.load_vocab()

    def build_vocab(self, corpus: list[str]):
        """Not needed — vocab is produced by running train.py."""
        pass

    def load_vocab(self):
        """Load the custom BPE vocab and merges trained on your data."""
        if not os.path.exists(_VOCAB_PATH) or not os.path.exists(_MERGES_PATH):
            # Tokenizer not yet trained — use a minimal fallback so app can start
            self.vocab = {"<PAD>": 0, "<UNK>": 1, "<EOS>": 2, "<BOS>": 3}
            self.id_to_token = {v: k for k, v in self.vocab.items()}
            self.merges = []
            self._merge_set = {}
            self._merge_ranks = {}
            return

        with open(_VOCAB_PATH, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        self.id_to_token = {v: k for k, v in self.vocab.items()}

        self.merges = []
        self._merge_set = {}
        self._merge_ranks = {}
        with open(_MERGES_PATH, "r", encoding="utf-8") as f:
            for rank, line in enumerate(f):
                line = line.strip()
                if line:
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        pair = (parts[0], parts[1])
                        self.merges.append(pair)
                        self._merge_set[pair] = parts[0] + parts[1]
                        self._merge_ranks[pair] = rank

        # Clear word cache when vocab reloads
        self._word_cache = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ── Encoding ──────────────────────────────────────────────────────────────
    def _encode_word(self, word: str) -> list[int]:
        """
        Apply learned BPE merges to a single pre-tokenized word.

        Uses the standard efficient BPE algorithm:
          1. Start with individual characters + </w>
          2. Find the adjacent pair with the LOWEST merge rank
          3. Merge that pair everywhere in the word
          4. Repeat until no more merges can be applied

        This is O(word_len² * log) per unique word, with word-level caching
        for repeated words — making corpus encoding fast.
        """
        # Check cache first (most words in a corpus repeat many times)
        if word in self._word_cache:
            return self._word_cache[word]

        if not self.merges:
            # Fallback: character-level
            result = [self.vocab.get(ch, self.unk_id) for ch in word]
            self._word_cache[word] = result
            return result

        # Start as individual characters + end-of-word marker
        symbols = list(word) + [END_OF_WORD]

        # Iteratively merge the highest-priority (lowest-rank) pair
        while len(symbols) >= 2:
            # Find the pair with the lowest merge rank in the current word
            best_pair = None
            best_rank = float('inf')
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break  # No more merges can be applied

            # Apply this merge everywhere in the word
            merged_token = best_pair[0] + best_pair[1]
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    new_symbols.append(merged_token)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        # Convert symbols to IDs
        ids = [self.vocab.get(sym, self.unk_id) for sym in symbols]

        # Cache result for this word
        self._word_cache[word] = ids
        return ids

    def encode(self, text: str, update_vocab: bool = False) -> list[int]:
        """Encode a full text string into a list of token IDs."""
        if not text:
            return []
        words = _pre_tokenize(text)
        ids = []
        for word in words:
            ids.extend(self._encode_word(word))
        return ids

    # ── Decoding ──────────────────────────────────────────────────────────────
    def decode(self, token_ids: list[int], stop_at_eos: bool = False) -> str:
        """Convert token IDs back to a human-readable string.
        
        Args:
            token_ids: List of token IDs to decode.
            stop_at_eos: If True, stop decoding at the first EOS token (legacy
                behavior). If False (default), treat EOS as a newline separator,
                matching how the training data uses EOS to separate lines.
        """
        parts = []
        for tid in token_ids:
            if tid == self.eos_id:
                if stop_at_eos:
                    break
                # EOS is used as a newline separator during training
                parts.append("\n")
                continue
            if tid in (self.pad_id, self.bos_id):
                continue
            token = self.id_to_token.get(tid, "")
            parts.append(token)

        # Reconstruct text: </w> marks end-of-word (add a space after it)
        text = ""
        for part in parts:
            if part == "\n":
                text = text.rstrip() + "\n"
            elif part.endswith(END_OF_WORD):
                text += part.replace(END_OF_WORD, "") + " "
            else:
                text += part

        return text.strip()

