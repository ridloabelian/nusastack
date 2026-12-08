"""Pure-Python Metaspace BPE tokenizer loading Hugging Face `tokenizer.json` with character offsets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np


class MetaspaceBPE:
    """Minimal zero-C-extension Metaspace BPE tokenizer with exact offset tracking."""

    def __init__(self, tok_json_path: str | Path, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        data = json.loads(Path(tok_json_path).read_text(encoding="utf-8"))
        model = data["model"]
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
        self.unk_id: int = int(self.vocab.get("<unk>", 3))
        self.bos_id: int = int(cfg.get("bos_token_id", self.vocab.get("<bos>", 2)))
        self.eos_id: int = int(cfg.get("eos_token_id", self.vocab.get("<eos>", 1)))
        self.pad_id: int = int(cfg.get("pad_token_id", self.vocab.get("<pad>", 0)))

        self.ranks: dict[tuple[str, str], int] = {}
        for idx, pair in enumerate(model.get("merges", [])):
            if isinstance(pair, list) and len(pair) == 2:
                self.ranks[(str(pair[0]), str(pair[1]))] = idx
            elif isinstance(pair, str) and " " in pair:
                a, b = pair.split(" ", 1)
                self.ranks[(a, b)] = idx

        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, piece: str) -> list[str]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        word = list(piece)
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.ranks.get(p, 10**12))
            if best not in self.ranks:
                break
            first, second = best
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        self._bpe_cache[piece] = word
        return word

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode raw text into token IDs and `(start, end)` character offsets."""
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if not text:
            return ids, offsets

        for idx, match in enumerate(re.finditer(r" [^ ]*|[^ ]+", text)):
            m_start, m_end = match.start(), match.end()
            raw_chunk = text[m_start:m_end]
            virtual_prefix = 0
            if idx == 0 and not raw_chunk.startswith(" "):
                meta = "\u2581" + raw_chunk
                virtual_prefix = 1
            else:
                meta = raw_chunk.replace(" ", "\u2581")

            cursor = 0
            for piece in self._bpe(meta):
                nxt = cursor + len(piece)
                cs = m_start + max(0, cursor - virtual_prefix)
                ce = m_start + max(0, nxt - virtual_prefix)
                cursor = nxt
                tok_id = self.vocab.get(piece)
                if tok_id is not None:
                    ids.append(tok_id)
                    offsets.append((cs, ce))
                else:
                    for ch_i, ch in enumerate(piece):
                        c_pos = max(cs, min(ce - 1, cs + ch_i))
                        c_end = min(ce, c_pos + 1) if ce > cs else cs
                        for b in ch.encode("utf-8"):
                            ids.append(self.vocab.get(f"<0x{b:02X}>", self.unk_id))
                            offsets.append((c_pos, c_end))
        return ids, offsets

    def encode_single(self, text: str, max_length: int = 512) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode a single sequence wrapped with BOS and EOS tokens."""
        ids, offsets = self.encode_with_offsets(text)
        budget = max(0, max_length - 2)
        ids = ids[:budget]
        offsets = offsets[:budget]
        return (
            [self.bos_id] + ids + [self.eos_id],
            [(-1, -1)] + offsets + [(-1, -1)],
        )

    def encode_batch(self, texts: list[str], max_length: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Encode and right-pad a batch of single sequences to numpy int64 arrays."""
        encoded = [self.encode_single(t, max_length=max_length)[0] for t in texts]
        seq_len = max((len(x) for x in encoded), default=0)
        batch_ids = np.full((len(encoded), seq_len), self.pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(encoded), seq_len), dtype=np.int64)
        for row, seq in enumerate(encoded):
            batch_ids[row, : len(seq)] = seq
            batch_mask[row, : len(seq)] = 1
        return batch_ids, batch_mask

    def encode_pair(
        self,
        context: str,
        question: str,
        answer: str,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        """Encode `(Konteks/Pertanyaan, Answer)` pair and return answer token indices/offsets."""
        q = question.strip()
        seg_a = f"Konteks:\n{context}\n\nPertanyaan:\n{q}" if q else f"Konteks:\n{context}"
        ids_a, _ = self.encode_with_offsets(seg_a)
        ids_b, off_b = self.encode_with_offsets(answer)

        budget_b = min(len(ids_b), max_length // 2)
        ids_b = ids_b[:budget_b]
        off_b = off_b[:budget_b]

        budget_a = max(0, max_length - 3 - len(ids_b))
        ids_a = ids_a[:budget_a]

        input_ids = [self.bos_id] + ids_a + [self.eos_id] + ids_b + [self.eos_id]
        b_start_idx = 2 + len(ids_a)
        b_indices = [b_start_idx + i for i in range(len(ids_b))]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "b_indices": b_indices,
            "b_offsets": off_b,
        }
