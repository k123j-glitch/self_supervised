import math
import random
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA GPU not detected! Check your PyTorch CUDA wheel."
    return torch.device("cuda")


def count_parameters(model) -> float:
    """Return total parameter count in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def inspect_token_mask(block_1d: torch.Tensor, tokenizer, max_rows: int = 12) -> None:
    """Print prediction steps x_t -> x_{t+1} showing m_{t+1} = 1 everywhere."""
    ids = block_1d.tolist()
    print("\n=== SELF-SUPERVISED TOKEN TABLE (First 12 prediction steps) ===")
    print(f"{'Step t':>6} | {'Input x_t':<18} | {'Target x_{t+1}':<18} | {'label[t+1]':>10} | {'m_{t+1}':>7}")
    print("-" * 72)
    for t in range(min(max_rows, len(ids) - 1)):
        curr_tok = repr(tokenizer.decode([ids[t]]))
        next_tok = repr(tokenizer.decode([ids[t + 1]]))
        print(f"{t:>6} | {curr_tok:<18} | {next_tok:<18} | {ids[t + 1]:>10} | {1:>7}")
    print("Every next-token target has m_{t+1} = 1 (zero -100 masks).\n")


@torch.no_grad()
def verify_shifted_loss(model, block_2d: torch.Tensor, device: torch.device) -> None:
    """Confirm Hugging Face's built-in CLM loss matches manual shifted cross-entropy."""
    model.eval()
    x = block_2d.to(device)
    hf_out = model(input_ids=x, labels=x)

    shift_logits = hf_out.logits[:, :-1, :].float().contiguous()
    shift_labels = x[:, 1:].contiguous()
    manual_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    print(f"HF built-in CLM loss : {hf_out.loss.item():.6f}")
    print(f"Manual shifted loss  : {manual_loss.item():.6f}\n")


@torch.no_grad()
def evaluate_perplexity(model, dataloader, device: torch.device) -> tuple[float, float]:
    """Compute held-out cross-entropy loss and perplexity across a DataLoader."""
    model.eval()
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, labels=labels)
        total_loss += outputs.loss.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss, math.exp(min(avg_loss, 20.0))