import math
import torch
from transformers import get_cosine_schedule_with_warmup

from self_supervised_dir.config import TrainConfig
from self_supervised_dir.data_loader import build_dataloaders
from self_supervised_dir.model import load_model_and_tokenizer, save_checkpoint
from self_supervised_dir.utils import (
    count_parameters,
    evaluate_perplexity,
    get_device,
    inspect_token_mask,
    set_seed,
    verify_shifted_loss,
)


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = get_device()

    # 1. Load Base Model & Tokenizer
    print(f"Loading {cfg.model_name} on {torch.cuda.get_device_name(0)}...")
    model, tokenizer = load_model_and_tokenizer(cfg.model_name, device, for_training=True)
    print(f"Parameters : {count_parameters(model):.1f}M")
    print(f"EOS token  : {tokenizer.eos_token!r} (id={tokenizer.eos_token_id})\n")

    # 2. Stream & Pack Real FineWeb-Edu Data
    train_loader, val_loader, sample_doc = build_dataloaders(cfg, tokenizer)
    print("\n=== SAMPLE REAL DOCUMENT ===")
    print(f"URL       : {sample_doc['url']}")
    print(f"Edu Score : {sample_doc['score']} / 5")
    print(f"Preview   : {sample_doc['preview']}...")

    # 3. Inspect Mask & Verify Shifted Loss Math
    first_train_block = train_loader.dataset[0]["input_ids"]
    inspect_token_mask(first_train_block, tokenizer)

    first_val_batch = next(iter(val_loader))["input_ids"][:1]
    verify_shifted_loss(model, first_val_batch, device)

    # 4. Baseline Held-Out Evaluation
    val_loss_before, val_ppl_before = evaluate_perplexity(model, val_loader, device)
    print(f"[BEFORE] Val Loss: {val_loss_before:.4f} | Perplexity: {val_ppl_before:.2f}\n")

    # 5. Optimizer & Cosine Warmup Scheduler
    total_optim_steps = len(train_loader) // cfg.grad_accum_steps
    warmup_steps = max(1, int(total_optim_steps * cfg.warmup_ratio))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    # 6. Single-Pass Self-Supervised Training Loop
    total_tokens = cfg.num_train_blocks * cfg.block_size
    print(
        f"=== TRAINING (1 Pass | {total_tokens:,} tokens | "
        f"{total_optim_steps} optimizer steps) ==="
    )
    model.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)

    optim_step = 0
    accum_loss = 0.0

    for step_idx, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss / cfg.grad_accum_steps

        loss.backward()
        accum_loss += loss.item()

        if step_idx % cfg.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optim_step += 1

            if optim_step == 1 or optim_step % 5 == 0 or optim_step == total_optim_steps:
                cur_lr = scheduler.get_last_lr()[0]
                ppl = math.exp(min(accum_loss, 20.0))
                print(
                    f"Step {optim_step:2d}/{total_optim_steps} | "
                    f"Train Loss: {accum_loss:.4f} | "
                    f"Train PPL: {ppl:.2f} | "
                    f"LR: {cur_lr:.2e}"
                )
            accum_loss = 0.0

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"\nPeak GPU VRAM used: {peak_gb:.2f} GB")

    # 7. Post-Training Evaluation
    val_loss_after, val_ppl_after = evaluate_perplexity(model, val_loader, device)
    print(f"[BEFORE] Val Loss: {val_loss_before:.4f} | Perplexity: {val_ppl_before:.2f}")
    print(f"[AFTER ] Val Loss: {val_loss_after:.4f} | Perplexity: {val_ppl_after:.2f}\n")

    # 8. Save Checkpoint for Inference & Stage 2 (SFT)
    save_checkpoint(model, tokenizer, cfg.save_dir, save_in_bf16=cfg.save_in_bf16)


if __name__ == "__main__":
    train(TrainConfig())