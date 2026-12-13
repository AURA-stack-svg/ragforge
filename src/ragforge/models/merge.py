"""Merge a LoRA adapter into its base model and export it for serving.

Adapters are tiny (MBs) and great for training or for hot-swapping many fine-tunes
on one base (vLLM `--enable-lora`). For a single production model, merging removes
the extra matmuls and makes the model loadable by any runtime (vLLM, llama.cpp, TGI).
"""

from __future__ import annotations

from pathlib import Path

from .quantize import export_instructions


def merge_adapter(base: str, adapter: str, out_dir: str | Path, name: str = "ragforge") -> dict:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out_dir)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    (out / "Modelfile").write_text(
        f"FROM ./{name}-Q4_K_M.gguf\nPARAMETER temperature 0\nPARAMETER num_ctx 4096\n"
    )
    (out / "SERVING.md").write_text(export_instructions(str(out), name))
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e6
    return {"merged": str(out), "size_mb": round(size, 1)}
