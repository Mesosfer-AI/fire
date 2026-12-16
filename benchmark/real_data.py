"""Bounded, reproducible next-token batches from NanoChat's ClimbMix train/val shards."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "target" / "climbmix"
URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
VOCAB, BATCH, LENGTH = 32768, 4, 512


def shard(index):
    file = ROOT / f"shard_{index:05d}.parquet"
    if not file.exists():
        tmp = file.with_suffix(".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "180",
                        f"{URL}/{file.name}", "-o", str(tmp)], check=True)
        tmp.replace(file)
    return file


def documents(file):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(file).iter_batches(batch_size=128, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if text and text.strip():
                yield text


def batches(ids, steps):
    count = steps * BATCH * LENGTH
    if len(ids) < count + 1:
        raise ValueError("Insufficient tokens")
    tokens = np.asarray(ids[:count+1], dtype=np.int64)
    if tokens.min() < 0 or tokens.max() >= VOCAB:
        raise ValueError("Out-of-range token")
    return np.stack([tokens[:-1], tokens[1:]], axis=0).reshape(2, steps, BATCH, LENGTH)


def encode(tokenizer, docs, steps):
    ids = []
    for count, text in enumerate(docs, 1):
        ids.extend(tokenizer.encode(text, add_special_tokens=False).ids)
        ids.append(0)  # end of document
        if len(ids) > steps * BATCH * LENGTH:
            return batches(ids, steps), count
    raise ValueError("Shard ended before all batches were filled")


def prepare(steps=300):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    ROOT.mkdir(parents=True, exist_ok=True)
    train, val = shard(0), shard(6542)
    docs = documents(train)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    sample = []
    chars = 0
    for text in docs:
        sample.append(text)
        chars += len(text)
        if chars >= 8_000_000:
            break
    tokenizer.train_from_iterator(sample, trainer=trainer)
    if tokenizer.get_vocab_size() != VOCAB or tokenizer.token_to_id("<|endoftext|>") != 0:
        raise ValueError("Unexpected tokenizer vocabulary")
    tokenizer.save(str(ROOT / "bpe.json"))
    train_xy, n_train = encode(tokenizer, docs, steps)
    val_xy, n_val = encode(tokenizer, documents(val), 8)
    if len({a.tobytes() for a in train_xy[0]}) != steps:
        raise ValueError("Duplicate training batch")
    np.savez(ROOT / "batches.npz", train=train_xy, val=val_xy)
    meta = dict(dataset=URL, train=train.name, validation=val.name,
                tokenizer="ByteLevel BPE", vocab=VOCAB, tokenizer_docs=len(sample),
                train_docs=n_train, val_docs=n_val, train_tokens=train_xy[0].size,
                validation_tokens=val_xy[0].size, unique_batches=steps,
                sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [train, val, ROOT / "bpe.json"]},
                batch_sha256=hashlib.sha256(train_xy.tobytes()+val_xy.tobytes()).hexdigest())
    (ROOT / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    prepare(args.steps)
