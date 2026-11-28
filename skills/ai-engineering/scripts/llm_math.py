"""Back-of-envelope calculators for LLM serving and scaling.

    python scripts/llm_math.py

Hardware figures are the ones quoted in "How to Scale Your Model" (Google DeepMind)
at the time of writing. Check the vendor's current numbers before relying on them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Accelerator:
    name: str
    flops_per_s: float      # peak FLOPs per second at the working precision
    hbm_bytes_per_s: float  # memory bandwidth

    @property
    def intensity(self) -> float:
        """FLOPs the chip can do per byte it can move. Work below this is bandwidth-bound."""
        return self.flops_per_s / self.hbm_bytes_per_s


H100 = Accelerator("NVIDIA H100", 9.89e14, 3.35e12)
TPU_V5E = Accelerator("TPU v5e", 1.97e14, 8.2e11)


def kv_cache_bytes(seq_len: int, n_layers: int, n_kv_heads: int, head_dim: int, bytes_per_value: int = 2) -> int:
    """Memory one sequence's KV cache needs: keys and values for every layer, head and position."""
    return 2 * bytes_per_value * head_dim * n_kv_heads * n_layers * seq_len


def critical_batch_tokens(chip: Accelerator, weight_bytes: int = 2, compute_bytes: int = 2) -> float:
    """Tokens per replica above which a linear layer is compute-bound instead of memory-bound.

    A matmul of a [B, D] batch with [D, F] weights does about 2BDF FLOPs and, for small B,
    moves about weight_bytes * D * F bytes, so its intensity is about B * 2 / weight_bytes.
    """
    return chip.intensity * weight_bytes / compute_bytes


def roofline_time(flops: float, bytes_moved: float, chip: Accelerator) -> tuple[float, float]:
    """(lower bound, upper bound) in seconds: max and sum of compute time and transfer time."""
    compute, transfer = flops / chip.flops_per_s, bytes_moved / chip.hbm_bytes_per_s
    return max(compute, transfer), compute + transfer


def generation_step_seconds(weight_bytes_total: float, kv_bytes_total: float, chip: Accelerator) -> float:
    """Rough time per decode step when memory-bound: every step reads the weights and the whole KV cache."""
    return (weight_bytes_total + kv_bytes_total) / chip.hbm_bytes_per_s


def cost_per_million_tokens(dollars_per_hour: float, tokens_per_second: float) -> float:
    """Serving cost at a sustained throughput. Real cost is higher: add idle capacity and retries."""
    return dollars_per_hour / (tokens_per_second * 3600) * 1e6


if __name__ == "__main__":
    kv = kv_cache_bytes(seq_len=8192, n_layers=40, n_kv_heads=40, head_dim=128)
    assert abs(kv / 1e9 - 6.71) < 0.01
    print(f"KV cache, 13B-class model, one 8k sequence, 16-bit: {kv / 1e9:.1f} GB")
    assert round(critical_batch_tokens(TPU_V5E)) == 240 and 290 < critical_batch_tokens(H100) < 300
    for chip in (TPU_V5E, H100):
        print(f"{chip.name}: compute-bound above ~{critical_batch_tokens(chip):.0f} tokens per replica "
              f"(~{critical_batch_tokens(chip, weight_bytes=1):.0f} with int8 weights)")
    low, high = roofline_time(1e12, 1e9, H100)
    print(f"1e12 FLOPs + 1 GB moved on H100: {low * 1e3:.2f} to {high * 1e3:.2f} ms")
    step = generation_step_seconds(26e9, 32 * kv, H100)
    print(f"13B model, batch 32, 8k context on H100: ~{step * 1e3:.0f} ms per step, ~{32 / step:.0f} tokens/s")
    print(f"$2.50/h at 2,000 tokens/s: ${cost_per_million_tokens(2.5, 2000):.2f} per million tokens")
