import os
from pathlib import Path

# Disable HF Hub kernel lookups globally before/during train() and eval()
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_local_model(model_name: str, local_model_dir: Path) -> Path:
    """Download the model once into `local_model_dir`, then reuse it offline."""
    has_config = (local_model_dir / "config.json").exists()
    has_weights = any(local_model_dir.glob("*.safetensors")) or any(
        local_model_dir.glob("*.bin")
    )

    if has_config and has_weights:
        print(f"Using local model folder: {local_model_dir.resolve()}")
        return local_model_dir

    print(f"Downloading {model_name} once to {local_model_dir.resolve()}...")
    local_model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_name,
        local_dir=str(local_model_dir),
    )
    print(f"Model saved locally at: {local_model_dir.resolve()}")
    return local_model_dir


def load_model_and_tokenizer(
    model_name_or_path: str | Path,
    device: torch.device,
    for_training: bool = True,
    local_model_dir: Path | None = None,
):
    """
    Load Qwen base model and tokenizer.
    - If `local_model_dir` is given, downloads once there and loads strictly offline.
    - If `model_name_or_path` is already a local folder, loads strictly offline.
    """
    if local_model_dir is not None:
        model_path = ensure_local_model(str(model_name_or_path), local_model_dir)
        local_only = True
    else:
        candidate = Path(model_name_or_path)
        model_path = candidate if candidate.exists() else str(model_name_or_path)
        local_only = candidate.exists()

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=local_only,
    )

    load_dtype = torch.float32 if for_training else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=load_dtype,
        use_kernels=False,
        local_files_only=local_only,
    ).to(device)

    if for_training:
        model.config.use_cache = False
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
    else:
        model.config.use_cache = True
        model.eval()

    return model, tokenizer


def save_checkpoint(
    model,
    tokenizer,
    save_dir: Path,
    save_in_bf16: bool = True,
) -> None:
    """Save model and tokenizer so Stage 2 (SFT) or inference.py can load them directly."""
    save_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True

    if save_in_bf16:
        model = model.to(dtype=torch.bfloat16)

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved Stage 1 checkpoint to: {save_dir.resolve()}")