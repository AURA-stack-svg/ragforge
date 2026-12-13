"""Direct Preference Optimization (DPO), on top of the SFT adapter.

SFT teaches *what a good answer looks like*. DPO teaches *which of two answers is
better*, from (prompt, chosen, rejected) triples, without training a separate reward
model (which is what RLHF with PPO needs). The loss pushes up the log-probability of
`chosen` relative to `rejected`, measured against a frozen reference model, with `beta`
controlling how far the policy may drift from that reference.

Our rejected answers target the exact failure modes the evals measure: missing
citations, wrong citations, hallucinating instead of refusing, refusing instead of answering,
and broken output (prose around the JSON, or JSON cut off mid-way).

What went wrong in v0.3 and what changed: with ~40 prompts, beta=0.1 and pure DPO loss, the model
learned the pairs (100% preference accuracy) but drifted off the JSON format and test accuracy fell
from 65% to 47%. Now: 3x more prompts, broken-JSON rejects, a larger beta (stay closer to the SFT
model), and an SFT term on the chosen answer mixed into the loss (as in RPO/MPO) to anchor the format.
"""

from __future__ import annotations

from pathlib import Path


def train_dpo(
    pairs: list[dict],
    out_dir: str | Path,
    base: str,
    sft_adapter: str | None = None,
    beta: float = 0.3,  # higher beta = smaller allowed drift from the SFT reference
    sft_weight: float = 0.5,  # weight of the NLL-on-chosen term; 0 = pure DPO
    epochs: float = 1,
    lr: float = 5e-5,  # LoRA needs ~10x the full-fine-tuning DPO learning rate
    batch_size: int = 4,
    grad_accum: int = 1,
    max_steps: int = -1,
    seed: int = 0,
) -> dict:
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    from .sft import lora_config

    tok = AutoTokenizer.from_pretrained(sft_adapter or base)
    model = AutoModelForCausalLM.from_pretrained(base)
    if sft_adapter:
        # Merge the SFT adapter so DPO starts from the fine-tuned model, then add a fresh adapter.
        # The frozen reference model is then the SFT model, which is what you want.
        model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
    args = DPOConfig(
        output_dir=str(out_dir),
        beta=beta,
        loss_type=["sigmoid", "sft"] if sft_weight else ["sigmoid"],
        loss_weights=[1.0, sft_weight] if sft_weight else None,
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        logging_steps=2,
        save_strategy="no",
        report_to="none",
        seed=seed,
        max_length=2048,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(pairs),
        processing_class=tok,
        peft_config=lora_config(),
    )
    result = trainer.train()
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    logs = [h for h in trainer.state.log_history if "rewards/accuracies" in h]
    keys = ("loss", "rewards/accuracies", "rewards/margins")
    return {
        "adapter": str(out_dir),
        "steps": result.global_step,
        "merged_sft": bool(sft_adapter),
        "first": {k: logs[0].get(k) for k in keys} if logs else None,
        "final": {k: logs[-1].get(k) for k in keys} if logs else None,
    }
