"""Quantization: store weights in fewer bits so models are smaller and faster.

A float32 weight takes 4 bytes; int8 takes 1, 4-bit takes 0.5. A 7B model goes from
28GB (fp32) to 14GB (fp16) to ~4GB (4-bit), which is the difference between "needs a
datacenter GPU" and "runs on a laptop".

This file has three levels:
1. **From scratch**: symmetric absmax int8 per output channel, so you can see exactly
   what quantization does and measure the error it introduces.
2. **PyTorch dynamic int8** (`int8_dynamic`): weights stored in int8, activations
   quantized on the fly. CPU inference, no calibration data needed.
3. **Production formats** (documented in `export_instructions`): bitsandbytes NF4
   (QLoRA training), GPTQ/AWQ (calibrated 4-bit for GPU serving with vLLM), and
   GGUF (llama.cpp / Ollama on laptops).
"""

from __future__ import annotations

import io
import time

import torch
from torch import nn

# ------------------------------------------------------------- from scratch


def quantize_absmax(w: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric quantization: q = round(w / scale), scale = max|w| / (2^(b-1) - 1).

    Per-row (per output channel) scales matter: one outlier weight in a row only
    hurts the precision of that row, not the whole matrix.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax - 1, qmax).to(torch.int8)
    return q, scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


class Int8Linear(nn.Module):
    """A Linear layer whose weight lives in int8 (4x smaller than fp32)."""

    def __init__(self, linear: nn.Linear, bits: int = 8):
        super().__init__()
        q, scale = quantize_absmax(linear.weight.data.float(), bits)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.bias = (
            None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        )

    def forward(self, x):
        return nn.functional.linear(x, dequantize(self.q, self.scale).to(x.dtype), self.bias)


def quantize_model_scratch(
    model: nn.Module, bits: int = 8, skip: tuple[str, ...] = ("head", "lm_head")
) -> nn.Module:
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name not in skip:
                setattr(module, name, Int8Linear(child, bits))
    return model


def quant_error(w: torch.Tensor, bits: int = 8) -> dict:
    q, s = quantize_absmax(w, bits)
    err = (dequantize(q, s) - w).abs()
    return {
        "bits": bits,
        "mean_abs_err": err.mean().item(),
        "max_abs_err": err.max().item(),
        "rel_err_pct": 100 * err.mean().item() / w.abs().mean().item(),
    }


# ---------------------------------------------------------------- PyTorch


def int8_dynamic(model: nn.Module) -> nn.Module:
    """PyTorch dynamic quantization of every nn.Linear (CPU only)."""
    from torch.ao.quantization import quantize_dynamic

    if "qnnpack" in torch.backends.quantized.supported_engines and torch.backends.quantized.engine == "none":
        torch.backends.quantized.engine = "qnnpack"  # ARM (Apple silicon, phones)
    return quantize_dynamic(model.to("cpu").eval(), {nn.Linear}, dtype=torch.qint8)


# --------------------------------------------------------------- measuring


def model_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def perplexity(model, tokenizer, text: str, max_tokens: int = 1024, device: str = "cpu") -> float:
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens].to(device)
    loss = model(ids, labels=ids).loss
    return float(torch.exp(loss))


@torch.no_grad()
def latency_ms(
    model,
    tokenizer,
    prompt: str = "The Growth plan costs",
    new_tokens: int = 32,
    device: str = "cpu",
    runs: int = 3,
) -> float:
    ids = tokenizer(prompt, return_tensors="pt").to(device)
    model.generate(**ids, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.eos_token_id)  # warmup
    start = time.perf_counter()
    for _ in range(runs):
        model.generate(**ids, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return (time.perf_counter() - start) * 1000 / runs


def compare(base: str, text: str, adapter: str | None = None) -> list[dict]:
    """fp32 vs from-scratch int8 vs PyTorch dynamic int8, on CPU: size, latency, perplexity."""
    import copy

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or base)
    fp32 = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        fp32 = PeftModel.from_pretrained(fp32, adapter).merge_and_unload()
    fp32.eval()
    variants = {
        "fp32": fp32,
        "int8 (from scratch)": quantize_model_scratch(copy.deepcopy(fp32)),
        "int8 (torch dynamic)": int8_dynamic(copy.deepcopy(fp32)),
    }
    rows = []
    for name, m in variants.items():
        rows.append(
            {
                "variant": name,
                "size_mb": round(model_size_mb(m), 1),
                "latency_ms_32tok": round(latency_ms(m, tok), 1),
                "perplexity": round(perplexity(m, tok, text), 3),
            }
        )
    return rows


def export_instructions(merged_dir: str, name: str = "ragforge") -> str:
    """Commands to serve a merged model with the main production runtimes."""
    return f"""# 1. vLLM (GPU server, OpenAI-compatible, continuous batching + PagedAttention)
vllm serve {merged_dir} --served-model-name {name} --max-model-len 4096
#    4-bit for GPU: quantize with AWQ/GPTQ (llm-compressor) then: vllm serve <awq_dir> --quantization awq

# 2. llama.cpp / Ollama (CPU + Apple silicon, GGUF format)
python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {name}-f16.gguf
llama.cpp/build/bin/llama-quantize {name}-f16.gguf {name}-Q4_K_M.gguf Q4_K_M
ollama create {name} -f Modelfile      # Modelfile: FROM ./{name}-Q4_K_M.gguf
ollama serve                            # OpenAI API at http://localhost:11434/v1

# 3. Point RAGForge at either one:
ragforge ask "..." --backend served --base-url http://localhost:8000/v1 --served-model {name}
"""
