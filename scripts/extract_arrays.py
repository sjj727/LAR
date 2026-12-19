"""Extract aligned likelihood arrays from a HuggingFace causal language model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lar.config import FIXED
from lar.extract import extract_document_array


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract aligned likelihood arrays for a JSONL text file.")
    p.add_argument("--model", required=True, help="HuggingFace model name or local path.")
    p.add_argument("--input", required=True, type=Path, help="Input JSONL file with 'text', 'label', and optional 'uid'.")
    p.add_argument("--output", required=True, type=Path, help="Output .npz path.")
    p.add_argument("--grid-size", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--anchors", type=int, default=FIXED.n_anchors, help="Anchored prefix starts for default O(T) extraction.")
    p.add_argument("--exact", action="store_true", help="Evaluate all O(T^2) prefix starts instead of O(T) extraction.")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32,
    ).to(args.device)
    model.eval()
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    tensors, masks, labels, uids = [], [], [], []
    n_anchors = None if args.exact else args.anchors

    for idx, rec in enumerate(records):
        ids = tokenizer.encode(rec["text"], add_special_tokens=False)[: args.max_tokens]
        t_arr, m_arr = extract_document_array(
            model, np.asarray(ids, dtype=np.int64), bos_id=bos_id,
            grid_size=args.grid_size, n_anchors=n_anchors, device=args.device,
        )
        tensors.append(t_arr)
        masks.append(m_arr)
        labels.append(int(rec["label"]))
        uids.append(str(rec.get("uid", idx)))

    max_len = max((t.shape[2] for t in tensors), default=0)
    n = len(tensors)
    padded_t = np.zeros((n, 4, args.grid_size, max_len), dtype=np.float32)
    padded_m = np.zeros((n, 1, args.grid_size, max_len), dtype=bool)
    for i, (t_arr, m_arr) in enumerate(zip(tensors, masks)):
        w = t_arr.shape[2]
        padded_t[i, :, :, :w] = t_arr
        padded_m[i, :, :, :w] = m_arr

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        tensor=padded_t,
        mask=padded_m,
        label=np.asarray(labels, dtype=np.int64),
        uid=np.asarray(uids),
    )
    print(f"Saved {n} documents to {args.output}")


if __name__ == "__main__":
    main()
