import argparse
import torch

from self_supervised_dir.config import TrainConfig
from self_supervised_dir.model import load_model_and_tokenizer
from self_supervised_dir.utils import get_device


@torch.no_grad()
def generate_completion(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 60,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=False)


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Stage 1 Base Model Text Completion")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(cfg.save_dir),
        help="Path to checkpoint or HF repo ID (e.g., Qwen/Qwen2.5-0.5B)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to complete (omit for interactive mode)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=60)
    args = parser.parse_args()

    device = get_device()
    print(f"Loading model from: {args.model_path}")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device, for_training=False)

    if args.prompt:
        completion = generate_completion(
            model, tokenizer, device, args.prompt, args.max_new_tokens
        )
        print(f"\nPrompt     : {args.prompt}")
        print(f"Completion : {completion}")
        return

    print("\nInteractive Base-Model Completion (type 'exit' to quit)")
    while True:
        prompt = input("\nPrefix > ").strip()
        if prompt.lower() in {"exit", "quit", ""}:
            break
        completion = generate_completion(
            model, tokenizer, device, prompt, args.max_new_tokens
        )
        print(f"Output > {prompt}{completion}")


if __name__ == "__main__":
    main()