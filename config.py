from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    # Model & checkpoint paths
    model_name: str = "Qwen/Qwen2.5-0.5B"             # Base model (NOT -Instruct)
    save_dir: Path = Path("checkpoints/step1_self_supervised")

    # Local folder where streamed data will be saved
    data_dir: Path = Path("data/step1_fineweb_edu")
    force_redownload: bool = False                    # Set True to re-stream and overwrite

    # Real pre-training corpus (streamed on first run, then cached locally)
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"
    min_edu_score: int = 3

    # Sequence packing & token budget
    block_size: int = 512                              # Context length per chunk
    num_val_blocks: int = 32                           # 16,384 held-out val tokens
    num_train_blocks: int = 640                        # 327,680 training tokens (1 pass)

    # Batching & optimization (tuned for 16 GB RTX 5070 Ti)
    micro_batch_size: int = 2                          # Sequences per micro-step
    grad_accum_steps: int = 8                          # Effective batch = 16 seqs (8,192 tok)
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42

    # Save weights in bfloat16 (~1 GB) instead of float32 (~2 GB)
    save_in_bf16: bool = True