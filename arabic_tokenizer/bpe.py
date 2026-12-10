import json
import re
from collections import Counter
from pathlib import Path

from .normalize import normalize_arabic

WORD_BOUNDARY = "▁"
PRE_TOKENIZE = re.compile(r"\w+|[^\w\s]")

PAD, UNK, BOS, EOS = "[PAD]", "[UNK]", "[BOS]", "[EOS]"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]


class ArabicBPETokenizer:
    """Byte-Pair-Encoding tokenizer for Arabic text, in the style used by Transformer models."""

    def __init__(self, vocab: dict[str, int] | None = None, merges: list[tuple[str, str]] | None = None):
        self.vocab = vocab or {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.merges = merges or []
        self._rebuild()

    def _rebuild(self):
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._cache: dict[str, list[str]] = {}

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD]

    @property
    def unk_id(self) -> int:
        return self.vocab[UNK]

    @property
    def bos_id(self) -> int:
        return self.vocab[BOS]

    @property
    def eos_id(self) -> int:
        return self.vocab[EOS]

    def __len__(self) -> int:
        return len(self.vocab)

    @staticmethod
    def pre_tokenize(text: str) -> list[str]:
        return PRE_TOKENIZE.findall(normalize_arabic(text))

    def train(self, texts: list[str], vocab_size: int = 2000, min_frequency: int = 2, verbose: bool = False):
        word_freqs = Counter()
        for text in texts:
            word_freqs.update(self.pre_tokenize(text))

        splits = {word: [WORD_BOUNDARY] + list(word) for word in word_freqs}

        vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for symbols in splits.values():
            for s in symbols:
                vocab.setdefault(s, len(vocab))

        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size:
            pair_freqs = Counter()
            for word, symbols in splits.items():
                freq = word_freqs[word]
                for a, b in zip(symbols, symbols[1:]):
                    pair_freqs[(a, b)] += freq
            if not pair_freqs:
                break
            best, freq = pair_freqs.most_common(1)[0]
            if freq < min_frequency:
                break

            merged = best[0] + best[1]
            merges.append(best)
            vocab.setdefault(merged, len(vocab))
            for word, symbols in splits.items():
                splits[word] = self._merge_pair(symbols, best, merged)
            if verbose and len(merges) % 100 == 0:
                print(f"merges={len(merges)} vocab={len(vocab)} last={merged!r} freq={freq}")

        self.vocab = vocab
        self.merges = merges
        self._rebuild()
        return self

    @staticmethod
    def _merge_pair(symbols: list[str], pair: tuple[str, str], merged: str) -> list[str]:
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    def _bpe_word(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        symbols = [WORD_BOUNDARY] + list(word)
        while len(symbols) > 1:
            pairs = [(self.merge_ranks.get(p, float("inf")), i, p) for i, p in enumerate(zip(symbols, symbols[1:]))]
            rank, _, best = min(pairs)
            if rank == float("inf"):
                break
            symbols = self._merge_pair(symbols, best, best[0] + best[1])
        self._cache[word] = symbols
        return symbols

    def tokenize(self, text: str) -> list[str]:
        tokens = []
        for word in self.pre_tokenize(text):
            tokens.extend(self._bpe_word(word))
        return tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.vocab.get(tok, self.unk_id) for tok in self.tokenize(text)]
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        tokens = [self.id_to_token.get(i, UNK) for i in ids]
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        return "".join(tokens).replace(WORD_BOUNDARY, " ").strip()

    def save(self, path: str | Path):
        data = {"vocab": self.vocab, "merges": [list(m) for m in self.merges]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ArabicBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"], merges=[tuple(m) for m in data["merges"]])
