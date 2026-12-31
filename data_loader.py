import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset


class PackedTokenDataset(Dataset):
    """Each item is one packed block of tokens with labels == input_ids (no -100 masking)."""

    def __init__(self, blocks: torch.Tensor):
        self.blocks = blocks  # shape: [num_blocks, block_size]

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        block = self.blocks[idx]
        return {
            "input_ids": block,
            "labels": block.clone(),
        }


def _pack_stream_into_blocks(
    stream_iter,
    tokenizer,
    num_blocks: int,
    block_size: int,
    min_edu_score: int,
    split_label: str,
) -> tuple[torch.Tensor, dict, list[dict]]:
    blocks: list[list[int]] = []
    buffer: list[int] = []
    raw_docs: list[dict] = []
    sample_doc: dict = {}

    while len(blocks) < num_blocks:
        row = next(stream_iter)
        if row.get("int_score", 5) < min_edu_score:
            continue

        text = row["text"].strip()
        if not text:
            continue

        doc_record = {
            "split": split_label,
            "url": str(row.get("url", "N/A")),
            "int_score": int(row.get("int_score", 0)),
            "text": text,
        }
        raw_docs.append(doc_record)

        if not sample_doc:
            sample_doc = {
                "url": doc_record["url"],
                "score": doc_record["int_score"],
                "preview": text[:240].replace("\n", " "),
            }

        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        buffer.extend(ids)
        buffer.append(tokenizer.eos_token_id)

        while len(buffer) >= block_size and len(blocks) < num_blocks:
            blocks.append(buffer[:block_size])
            buffer = buffer[block_size:]

    print(
        f"Packed {num_blocks} {split_label} blocks ({num_blocks * block_size:,} tokens) "
        f"from {len(raw_docs)} FineWeb-Edu documents."
    )
    return torch.tensor(blocks, dtype=torch.long), sample_doc, raw_docs


def _expected_meta(cfg) -> dict:
    return {
        "model_name": str(cfg.model_name),
        "dataset_name": str(cfg.dataset_name),
        "dataset_config": str(cfg.dataset_config),
        "min_edu_score": int(cfg.min_edu_score),
        "block_size": int(cfg.block_size),
        "num_val_blocks": int(cfg.num_val_blocks),
        "num_train_blocks": int(cfg.num_train_blocks),
    }


def _save_local_data(
    data_dir: Path,
    train_blocks: torch.Tensor,
    val_blocks: torch.Tensor,
    train_sample: dict,
    all_raw_docs: list[dict],
    meta: dict,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save human-readable raw documents (UTF-8 for Windows compatibility)
    raw_jsonl_path = data_dir / "raw_docs.jsonl"
    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for doc in all_raw_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 2. Save packed token tensors for fast reload
    packed_path = data_dir / "packed_blocks.pt"
    torch.save(
        {
            "meta": meta,
            "train_blocks": train_blocks,
            "val_blocks": val_blocks,
            "train_sample": train_sample,
        },
        packed_path,
    )

    raw_mb = raw_jsonl_path.stat().st_size / (1024**2)
    pt_mb = packed_path.stat().st_size / (1024**2)
    print(f"Saved raw documents  : {raw_jsonl_path.resolve()} ({raw_mb:.2f} MB, {len(all_raw_docs)} docs)")
    print(f"Saved packed tensors : {packed_path.resolve()} ({pt_mb:.2f} MB)")


def build_dataloaders(cfg, tokenizer) -> tuple[DataLoader, DataLoader, dict]:
    """Load saved local data if available; otherwise stream from FineWeb-Edu and save it."""
    meta = _expected_meta(cfg)
    packed_path = cfg.data_dir / "packed_blocks.pt"

    train_blocks = val_blocks = train_sample = None

    if packed_path.exists() and not cfg.force_redownload:
        cached = torch.load(packed_path, weights_only=True)
        if cached.get("meta") == meta:
            print(f"Loaded saved dataset from: {packed_path.resolve()}")
            train_blocks = cached["train_blocks"]
            val_blocks = cached["val_blocks"]
            train_sample = cached["train_sample"]
        else:
            print("Saved dataset config changed — re-streaming and updating local files...")

    if train_blocks is None:
        print(f"Streaming {cfg.dataset_name} ({cfg.dataset_config})...")
        ds_stream = load_dataset(
            cfg.dataset_name,
            name=cfg.dataset_config,
            split="train",
            streaming=True,
        )
        stream_iter = iter(ds_stream)

        val_blocks, _, val_docs = _pack_stream_into_blocks(
            stream_iter, tokenizer, cfg.num_val_blocks, cfg.block_size, cfg.min_edu_score, "val"
        )
        train_blocks, train_sample, train_docs = _pack_stream_into_blocks(
            stream_iter, tokenizer, cfg.num_train_blocks, cfg.block_size, cfg.min_edu_score, "train"
        )

        _save_local_data(
            cfg.data_dir,
            train_blocks,
            val_blocks,
            train_sample,
            val_docs + train_docs,
            meta,
        )

    val_loader = DataLoader(
        PackedTokenDataset(val_blocks),
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        pin_memory=True,
    )
    train_loader = DataLoader(
        PackedTokenDataset(train_blocks),
        batch_size=cfg.micro_batch_size,
        shuffle=False,   # Single-pass stream order
        drop_last=True,
        pin_memory=True,
    )
    return train_loader, val_loader, train_sample