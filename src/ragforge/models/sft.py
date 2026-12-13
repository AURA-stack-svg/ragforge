"""Supervised fine-tuning (SFT) with LoRA, using Hugging Face TRL + PEFT.

    ragforge model sft --base HuggingFaceTB/SmolLM2-135M-Instruct --out runs/sft

What happens:
- the base model is loaded and frozen; LoRA adapters (r=16) are added to the attention
  and MLP projections (~1-3% of parameters train)
- each example is (prompt = system + retrieved docs + question, completion = JSON answer)
- loss is computed **only on the completion tokens** (`completion_only_loss`), so the
  model learns to answer, not to reproduce the documents
- `--qlora` loads the frozen base in 4-bit NF4 (needs a CUDA GPU + bitsandbytes)

Base model choices: SmolLM2-135M/360M (laptop), Qwen2.5-0.5B/1.5B-Instruct (Colab T4),
Llama-3.2-1B/3B or Qwen2.5-7B (A100, use --qlora).
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def to_prompt_completion(rows: list[dict]) -> list[dict]:
    return [{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in rows]


def lora_config(r: int = 16, alpha: int = 32):
    from peft import LoraConfig

    return LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"
    )


def quant_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def train_sft(
    rows: list[dict],
    out_dir: str | Path,
    base: str = DEFAULT_BASE,
    epochs: float = 3,
    lr: float = 2e-4,
    batch_size: int = 4,
    max_steps: int = -1,
    qlora: bool = False,
    r: int = 16,
    seed: int = 0,
    grad_accum: int = 1,
) -> dict:
    """Effective batch = batch_size x grad_accum. On low-memory machines use batch_size=1, grad_accum=4."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=2,
        save_strategy="no",
        report_to="none",
        seed=seed,
        max_length=2048,
        completion_only_loss=True,
    )
    trainer = SFTTrainer(
        model=base,
        args=args,
        train_dataset=Dataset.from_list(to_prompt_completion(rows)),
        peft_config=lora_config(r=r, alpha=2 * r),
        quantization_config=quant_config() if qlora else None,
    )
    result = trainer.train()
    trainer.save_model(str(out_dir))  # saves only the LoRA adapter (a few MB)
    trainer.processing_class.save_pretrained(str(out_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {
        "base": base,
        "adapter": str(out_dir),
        "steps": result.global_step,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
    }
