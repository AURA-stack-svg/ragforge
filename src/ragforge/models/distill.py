"""Knowledge distillation for open models: a big *teacher* trains a small *student*.

Three flavours, all in this repo:

1. **Logit distillation** (`gpt.distill_loss`, from scratch): the student matches the
   teacher's softened next-token distribution on fixed text (Hinton et al.).
2. **Sequence-level distillation** (`data.synthesize` -> `sft.train_sft`): the teacher
   (Claude) *writes* the training answers; the student is fine-tuned on them. Works
   across vocabularies and with API-only teachers. The most common approach in industry.
3. **On-policy distillation** (this file, TRL `DistillationTrainer`): the student
   generates its own completions and the teacher scores every token (generalized JSD).
   Fixes the train/test mismatch of (1) and (2): the student learns from its *own*
   mistakes. Teacher and student must share a tokenizer (e.g. SmolLM2-360M -> 135M).

Lesson from v0.3: distilling from a teacher that was never fine-tuned on this task taught the
student nothing (6% answer accuracy): the teacher didn't know the JSON format either. The recipe
now is SFT both models first, then distill the SFT'd teacher into the SFT'd student, so the
student gets the bigger model's judgement on top of the format it already knows.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_TEACHER = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEFAULT_STUDENT = "HuggingFaceTB/SmolLM2-135M-Instruct"


def train_on_policy(
    rows: list[dict],
    out_dir: str | Path,
    teacher: str = DEFAULT_TEACHER,
    student: str = DEFAULT_STUDENT,
    max_steps: int = 50,
    lr: float = 1e-4,
    batch_size: int = 2,
    beta: float = 0.5,
    temperature: float = 0.9,
    max_completion_length: int = 160,  # our answers are ~100 tokens; caps teacher/student logit memory
    teacher_adapter: str | None = None,
    student_adapter: str | None = None,
) -> dict:
    from datasets import Dataset
    from trl import DistillationConfig, DistillationTrainer

    from .sft import lora_config

    prompts = [{"prompt": r["messages"][:-1]} for r in rows]
    teacher_model = _merged(teacher, teacher_adapter) if teacher_adapter else teacher
    student_model = _merged(student, student_adapter) if student_adapter else student
    args = DistillationConfig(
        output_dir=str(out_dir),
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        beta=beta,
        temperature=temperature,
        max_completion_length=max_completion_length,
        gradient_checkpointing=True,
    )
    trainer = DistillationTrainer(
        model=student_model,
        teacher_model=teacher_model,
        args=args,
        train_dataset=Dataset.from_list(prompts),
        peft_config=lora_config(),
    )
    result = trainer.train()
    trainer.save_model(str(out_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {
        "teacher": teacher + (f"+{teacher_adapter}" if teacher_adapter else ""),
        "student": student + (f"+{student_adapter}" if student_adapter else ""),
        "steps": result.global_step,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
    }


def _merged(base: str, adapter: str):
    """Load a base model with a LoRA adapter merged in (a fine-tuned teacher or student)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    return PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), adapter).merge_and_unload()
