"""
For every token of the input text file, find the most important previous tokens it attends to in Qwen3-30B-A3B
(official FP8 checkpoint by default: block-wise FP8 weights in the linear layers, attention itself in fp32 here) or in
Gemma 4 (e.g. --model google/gemma-4-26B-A4B, bf16), ERNIE 4.5 (e.g. --model baidu/ERNIE-4.5-21B-A3B-PT, bf16) or
DeepSeek-V2-Lite (e.g. --model deepseek-ai/DeepSeek-V2-Lite, bf16).

    score[i, j] = mean over selected layers ( mean over all heads ( softmax-prob[layer, head, i, j] ) ),  j < i
    norm_score[i, j] = score[i, j] / sum over j' < i of score[i, j']   (row renormalized over previous tokens)
Kept per token i: union of the top-K previous tokens and the top-P nucleus (smallest set of highest-scoring
previous tokens whose norm_scores sum to >= P).

Inference runs on Modal; results are pushed to a public HF dataset with configs:
    attention: one row per token        (token_idx, token_id, attended_idx, scores, norm_scores, candidate_mass)
    tokens: currently only one row, list of tokens and list of strings corresponding to them
plus run_config.json with the parameters used.

Gemma 4 mixes sliding window (local, 1024 tokens) and full attention (global) layers, 5:1. A local layer gives 0
attention to tokens further back than its window, so averaging over both kinds favours nearby tokens. When the selected
layers contain both kinds, two more configs with the same columns are saved: attention_local (local layers only) and
attention_global (global layers only); `attention` still averages over all selected layers. Gemma's tokenizer
prepends <bos>, which becomes token 0.

DeepSeek-V2-Lite's router, unlike Qwen3's and ERNIE's, does not renormalize the gate weights over the selected
experts, so pruning there removes the experts from the top-k candidates only: the surviving experts keep the gate
weight they had in the unpruned model and the MoE layer's output shrinks with the pruning level.

DeepSeek-V2-Lite uses multi-head latent attention (MLA): the keys and values of all 16 heads are read from one
compressed latent, and the key head dim (192 = 128 no-RoPE + 64 RoPE) differs from the value head dim (128). The
per-head attention probabilities are ordinary softmax probabilities over previous tokens, so they are averaged exactly
as for the other models; only the probe has to keep the two head dims apart. Every layer is full causal attention.

Expert pruning (--experts-to-prune k, Qwen3-MoE, ERNIE 4.5 and DeepSeek-V2; shared experts are never pruned): the
unpruned model is run on a C4 calibration subsample and router statistics are collected per MoE layer (--importance:
mean router probability by default). In every MoE layer the k least important experts are excluded from routing
(--reverse-pruning: the k most important instead). The importance is cached locally (--importance-file) and reused, so
runs with different k share one ranking and the pruned sets are nested.

Attention probabilities are computed by a custom causal attention backend, chunked over query rows so
that memory stays bounded for long inputs; the rest of the model runs as usual (FP8 linear layers, bf16 elsewhere).

Usage:
    python attention_topk.py --repo user/my-dataset --file a.txt --top-k 5 --top-p 0.5 --layers 24-47
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import json
import time
from torch import nn
import torch
import torch.nn.functional as F
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoePreTrainedModel, Qwen3MoeSparseMoeBlock
from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
    Ernie4_5_MoePreTrainedModel, Ernie4_5_MoeSparseMoeBlock,
)
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe, DeepseekV2PreTrainedModel
import modal


MODEL_NAME = "Qwen/Qwen3-30B-A3B-FP8"
# native context where config.max_position_embeddings is larger (Qwen3: 32k native, config allows 40,960;
# DeepSeek-V2-Lite: 32k native, config allows 163,840 through YaRN)
NATIVE_CONTEXT = {"qwen3_moe": 32768, "deepseek_v2": 32768}
ATTN_IMPL = "attn_probe"
HF_CACHE_VOL_NAME = "hf-cache"
HF_CACHE_VOL_PATH = "/hf_cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install([
        "torch",
        "transformers==5.19.0",
        "accelerate==1.12.0",
        # FP8 matmul kernels (loaded from the HF kernel hub)
        "kernels==0.17",
        "datasets",
        "huggingface_hub",
        "wandb"
    ])
    .env({"HF_HOME": HF_CACHE_VOL_PATH})
)
app = modal.App("attention-topk", image=image)


# ---------------------------------------------------------------------------------------------------------------------
# attention probing (runs remotely)
# ---------------------------------------------------------------------------------------------------------------------


class TemporaryPruningHookQwen3Moe:
    def __init__(self, indices_to_prune: List[int]):
        self.indices_to_prune = indices_to_prune


    def __call__(self, module, inp, out):
        # adapted from https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L250
        hidden_states = inp[0].reshape(-1, module.hidden_dim)
        router_logits = F.linear(hidden_states, module.weight)  # (seq_len, num_experts)
        router_logits[:, self.indices_to_prune] = -float('inf')
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, module.top_k, dim=-1)  # (seq_len, top_k)
        if module.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


class TemporaryPruningHookErnie45Moe:
    """
    ERNIE 4.5 router with the given experts removed. ERNIE selects the top-k experts by softmax probability plus a
    per-expert correction bias (moe_statics), and weights them by the softmax probability renormalized over the
    selected experts. Removing an expert = dropping its logit (softmax over the remaining experts) and its candidacy
    (its bias alone could otherwise still get it selected with weight 0). Shared experts are a separate module and are
    not affected.
    """

    def __init__(self, indices_to_prune: List[int]):
        self.indices_to_prune = indices_to_prune

    def __call__(self, module, inp, out):
        # adapted from Ernie4_5_MoeTopKRouter.forward (transformers 5.19), computed in fp32 as there
        hidden_states = inp[0]
        router_logits = F.linear(hidden_states.float(), module.weight.float())  # (seq_len, num_experts)
        router_logits[:, self.indices_to_prune] = -float("inf")
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        selection_scores = module.moe_statics(routing_weights)
        selection_scores[:, self.indices_to_prune] = -float("inf")
        _, selected_experts = torch.topk(selection_scores, module.top_k, dim=-1)
        routing_weights = torch.gather(routing_weights, dim=-1, index=selected_experts)
        routing_weights = routing_weights / torch.clamp(routing_weights.sum(dim=-1, keepdim=True), min=module.norm_min)
        return router_logits, routing_weights.to(hidden_states.dtype), selected_experts


class TemporaryPruningHookDeepseekV2:
    """
    DeepSeek-V2 router with the given experts removed. The router scores the experts with the softmax of its logits,
    selects the top-k of them (within the top groups when topk_method is "group_limited_greedy") and weights them by
    those same probabilities, scaled by routed_scaling_factor.

    Removing an expert here means dropping its candidacy only: the softmax still runs over all experts, so a surviving
    expert keeps the exact gate weight it had in the unpruned model, and the MoE layer's output shrinks as the experts
    that used to carry the mass disappear. Unlike Qwen3 and ERNIE, DeepSeek-V2 does not renormalize the weights over
    the selected top-k (norm_topk_prob is not applied by the router), so the alternative - masking the logit to -inf
    and letting the softmax renormalize over the kept experts - would instead inflate the surviving weights with the
    pruning level. Shared experts are a separate module and are not affected.
    """

    def __init__(self, indices_to_prune: List[int]):
        self.indices_to_prune = indices_to_prune

    def __call__(self, module, inp, out):
        # adapted from DeepseekV2TopkRouter.forward (transformers 5.19), reusing the fp32 logits it just computed
        router_logits = out[0]  # (seq_len, num_experts), left as the unpruned router computed them
        scores = router_logits.softmax(dim=-1, dtype=torch.float32)
        # candidates: the kept experts, ranked by their (unchanged) probability; -1 is below every probability, so a
        # pruned expert is never selected and never sets the score of its group
        candidates = scores.clone()
        candidates[:, self.indices_to_prune] = -1.0
        if module.topk_method == "group_limited_greedy":
            group_size = module.num_experts // module.num_group
            group_scores = candidates.view(-1, module.num_group, group_size).max(dim=-1).values
            group_idx = torch.topk(group_scores, k=module.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = group_mask.unsqueeze(-1).expand(-1, module.num_group, group_size).reshape(
                -1, module.num_experts)
            candidates = candidates.masked_fill(~score_mask.bool(), -1.0)
        topk_indices = torch.topk(candidates, k=module.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices) * module.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


# MoE families with expert pruning: (pretrained model class, sparse MoE block class, router hook class). All routers
# return (router_logits, routing weights, selected experts), which ExpertUsageHook relies on.
PRUNABLE_MOE = [
    (Qwen3MoePreTrainedModel, Qwen3MoeSparseMoeBlock, TemporaryPruningHookQwen3Moe),
    (Ernie4_5_MoePreTrainedModel, Ernie4_5_MoeSparseMoeBlock, TemporaryPruningHookErnie45Moe),
    (DeepseekV2PreTrainedModel, DeepseekV2Moe, TemporaryPruningHookDeepseekV2),
]


def _moe_family(model):
    for family in PRUNABLE_MOE:
        if isinstance(model, family[0]):
            return family
    raise ValueError(f"{type(model).__name__} not supported for expert pruning "
                     f"(supported: {', '.join(f[0].__name__ for f in PRUNABLE_MOE)})")


def _moe_routers(model) -> Dict[int, Any]:
    """{layer index: router module} of the routed-expert MoE layers (layer 0 of ERNIE and of DeepSeek-V2-Lite is
    dense and has none)."""
    block_cls = _moe_family(model)[1]
    return {i: layer.mlp.gate for i, layer in enumerate(model.model.layers) if isinstance(layer.mlp, block_cls)}


def add_pruning_hooks(model, ranking: Dict[int, List[int]], k: int) -> Tuple[list, Dict[int, List[int]]]:
    """
    Prunes the first k routed experts of the ranking in every MoE layer (shared experts are never pruned). ranking:
    {layer index: expert indices in pruning order}, see rank_experts. With a fixed ranking the pruned sets are nested:
    pruned(k) ⊂ pruned(k + 1). Returns hook handles and {layer index: pruned expert indices}.
    """
    hook_cls = _moe_family(model)[2]
    # every token still needs num_experts_per_tok unpruned experts to route to
    max_k = model.config.num_experts - model.config.num_experts_per_tok
    assert 0 < k <= max_k, f"experts to prune must be in [1, {max_k}]"
    handles = []
    pruned = {}
    for i, router in _moe_routers(model).items():
        experts_to_prune = sorted(ranking[i][:k])
        print("turning off experts", experts_to_prune, "on layer ", i)
        handles.append(router.register_forward_hook(hook_cls(experts_to_prune)))
        pruned[i] = experts_to_prune
    return handles, pruned


# ---------------------------------------------------------------------------------------------------------------------
# expert importance from router statistics on a calibration set
# ---------------------------------------------------------------------------------------------------------------------

IMPORTANCE_METRICS = {
    "prob": "mean router softmax probability over calibration tokens",
    "freq": "fraction of calibration tokens routed to the expert (top-k selection)",
    "weight": "mean routing weight over calibration tokens (top-k gate weight as used by the model, 0 when not selected)",
}


class ExpertUsageHook:
    """Forward hook on a Qwen3 / ERNIE 4.5 / DeepSeek-V2 MoE router; accumulates per-expert statistics (fp64)."""

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self.n_tokens = 0
        self.prob = self.freq = self.weight = None

    def __call__(self, module, inp, out):
        router_logits, router_scores, router_indices = out  # (T, E), (T, top_k), (T, top_k)
        if self.prob is None:
            dev = router_logits.device
            self.prob, self.freq, self.weight = (
                torch.zeros(self.num_experts, dtype=torch.float64, device=dev) for _ in range(3)
            )
        idx = router_indices.reshape(-1)
        self.prob += router_logits.float().softmax(dim=-1).sum(dim=0).double()
        self.freq += torch.bincount(idx, minlength=self.num_experts).double()
        self.weight.index_add_(0, idx, router_scores.reshape(-1).double())
        self.n_tokens += router_logits.shape[0]

    def means(self) -> Dict[str, List[float]]:
        return {name: (getattr(self, name) / self.n_tokens).tolist() for name in IMPORTANCE_METRICS}


def _c4_documents(tokenizer, calib: Dict[str, Any]):
    """Yields token ids (+ EOS) of C4 documents in a deterministic order, shuffled with calib['seed']."""
    import datasets

    ds = datasets.load_dataset(calib["dataset"], calib["subset"], split=calib["split"], streaming=True)
    ds = ds.shuffle(seed=calib["seed"], buffer_size=10_000)
    for doc in ds:
        yield tokenizer(doc["text"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]


def _chunk(docs, n_samples: int, seq_len: int) -> List[List[int]]:
    """Concatenates documents from the iterator and cuts the stream into n_samples chunks of seq_len tokens."""
    need = n_samples * seq_len
    buf: List[int] = []
    for ids in docs:
        buf.extend(ids)
        if len(buf) >= need:
            break
    assert len(buf) >= need, f"not enough C4 tokens: {len(buf)} < {need}"
    return [buf[i:i + seq_len] for i in range(0, need, seq_len)]


def _calibration_chunks(tokenizer, calib: Dict[str, Any]) -> List[List[int]]:
    """C4 documents (shuffled with seed), concatenated with EOS and cut into n_samples chunks of seq_len tokens."""
    return _chunk(_c4_documents(tokenizer, calib), calib["n_samples"], calib["seq_len"])


def _eval_chunks(tokenizer, calib: Dict[str, Any], n_samples: int, seq_len: int) -> List[List[int]]:
    """
    Held-out C4 chunks: the same shuffled stream as calibration, starting at the first document after those used
    by _calibration_chunks (including the one it cut), so evaluation and calibration share no documents.
    """
    docs = _c4_documents(tokenizer, calib)
    need, used = calib["n_samples"] * calib["seq_len"], 0
    for ids in docs:
        used += len(ids)
        if used >= need:
            break
    return _chunk(docs, n_samples, seq_len)


def compute_expert_importance(model, tokenizer, calib: Dict[str, Any]) -> Dict[str, Any]:
    """Runs the unpruned model on the calibration chunks. Returns {metric: {layer: [score per expert]}}."""
    num_experts = model.config.num_experts
    hooks: Dict[int, ExpertUsageHook] = {}
    handles = []
    for i, router in _moe_routers(model).items():
        hooks[i] = ExpertUsageHook(num_experts)
        handles.append(router.register_forward_hook(hooks[i]))
    try:
        t0 = time.time()
        chunks = _calibration_chunks(tokenizer, calib)
        print(f"calibration: {len(chunks)} x {calib['seq_len']} tokens, loaded in {time.time() - t0:.1f}s")
        t0 = time.time()
        for chunk in chunks:
            model.model(input_ids=torch.tensor([chunk], device="cuda"), use_cache=False)
        print(f"calibration forward passes: {time.time() - t0:.1f}s")
    finally:
        for h in handles:
            h.remove()
    per_layer = {i: h.means() for i, h in hooks.items()}
    return {m: {i: per_layer[i][m] for i in per_layer} for m in IMPORTANCE_METRICS}


def rank_experts(scores: Dict[int, List[float]], reverse: bool = False) -> Dict[int, List[int]]:
    """
    {layer: expert indices in pruning order}: by score ascending (least important first), ties broken by index;
    reverse=True gives the exact reverse (most important first).
    """
    return {i: sorted(range(len(s)), key=lambda e: (s[e], e), reverse=reverse) for i, s in scores.items()}



class AttentionRecorder:
    """
    Sums over recorded layers of head-averaged attention probabilities (fp32), per layer group:
        global (full attention):        dense [T, T], acc[i, j]
        local (sliding window of W):    band  [T, W], acc[i, d] = prob of key j = i - d
    """

    def __init__(self, layers: List[int], mem_budget_gb: float):
        self.layers = set(layers)
        self.mem_budget_bytes = mem_budget_gb * 2**30
        self.acc: Dict[str, Any] = {}
        self.seen: Dict[str, Set[int]] = {"local": set(), "global": set()}

    @property
    def seen_layers(self) -> Set[int]:
        return self.seen["local"] | self.seen["global"]

    def rows(self, groups: List[str], seq_len: int):
        """Row accessor of the attention averaged over all recorded layers of `groups`: (start, end) -> [R, T]."""
        n = sum(len(self.seen[g]) for g in groups)

        def fn(start: int, end: int):
            parts = [self.acc[g][start:end] if g == "global" else band_to_dense(self.acc[g][start:end], start, seq_len)
                     for g in groups]
            return sum(parts) / n
        return fn


RECORDER: Optional[AttentionRecorder] = None


def band_to_dense(band, start: int, seq_len: int):
    """Band rows of queries start..start+R-1 ([R, W], column d <-> key i - d) -> dense [R, seq_len]."""
    import torch

    q_pos = torch.arange(start, start + band.shape[0], device=band.device)[:, None]
    j = q_pos - torch.arange(band.shape[1], device=band.device)[None, :]
    dense = torch.zeros(band.shape[0], seq_len, dtype=band.dtype, device=band.device)
    return dense.scatter_add_(1, j.clamp(min=0), band * (j >= 0))


def probe_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """
    Drop-in replacement of HF eager causal attention, computed in fp32 and chunked over queries. Ignores
    `attention_mask` (single unpadded sequence, no KV cache) and builds the mask itself: causal, plus the sliding
    window when the layer has one (query i sees keys i - W < j <= i, as in transformers' sliding window mask).

    query, key: [1, H, T, D] / [1, Hkv, T, D]; value: [1, Hkv, T, Dv], where Dv may differ from D (multi-head latent
    attention, DeepSeek-V2). Returns (attn_output [1, T, H, Dv], None).
    """
    import torch

    rec = RECORDER
    bsz, n_heads, _, head_dim = query.shape
    v_head_dim = value.shape[-1]
    seq_len = key.shape[2]
    assert bsz == 1, "probe attention supports a single sequence"
    assert query.shape[2] == seq_len, "probe attention expects a full forward pass without KV cache"
    assert getattr(module, "is_causal", True), "probe attention supports causal attention only"
    assert kwargs.get("softcap") is None, "attention logit softcapping is not supported"
    if scaling is None:
        scaling = head_dim ** -0.5
    window = getattr(module, "sliding_window", None)
    group = "global" if window is None else "local"
    n_kv = key.shape[1]
    groups = n_heads // n_kv
    dev = query.device
    record = rec is not None and module.layer_idx in rec.layers
    if record:
        if group not in rec.acc:
            rec.acc[group] = torch.zeros(seq_len, seq_len if window is None else window, dtype=torch.float32, device=dev)
        assert module.layer_idx not in rec.seen[group]
        rec.seen[group].add(module.layer_idx)

    # head h uses kv head h // groups (same as HF repeat_kv)
    q = query[0].float().reshape(n_kv, groups, seq_len, head_dim)
    k = key[0].float().unsqueeze(1)    # [Hkv, 1, T, D]
    v = value[0].float().unsqueeze(1)  # [Hkv, 1, T, Dv]
    out = torch.empty(n_kv, groups, seq_len, v_head_dim, dtype=torch.float32, device=dev)

    # we do chunking since calculating everything at once may be infeasible; ~3 live fp32 [H, chunk, keys] tensors
    budget = rec.mem_budget_bytes if rec is not None else 4 * 2**30
    max_keys = seq_len if window is None else min(seq_len, window + 1024)
    chunk = max(1, min(seq_len, int(budget // (3 * 4 * n_heads * max_keys))))
    if window is not None:
        chunk = min(chunk, 1024)

    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        # keys before lo are outside the window of every query in the chunk
        lo = 0 if window is None else max(0, start - window + 1)
        q_pos = torch.arange(start, end, device=dev)[:, None]
        k_pos = torch.arange(lo, end, device=dev)[None, :]
        # causal mask: query i sees keys j <= i (and j > i - window for sliding window layers)
        masked = k_pos > q_pos
        if window is not None:
            masked |= k_pos <= q_pos - window
        logits = torch.matmul(q[:, :, start:end], k[:, :, lo:end].transpose(-1, -2)) * scaling
        logits.masked_fill_(masked, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        del logits
        out[:, :, start:end] = torch.matmul(probs, v[:, :, lo:end])
        if record:
            head_mean = probs.mean(dim=(0, 1))  # [chunk, end - lo]
            if window is None:
                rec.acc[group][start:end, :end] += head_mean
            else:
                # band column d <-> key j = i - d; j >= lo whenever j >= 0
                j = q_pos - torch.arange(window, device=dev)[None, :]
                rec.acc[group][start:end] += head_mean.gather(1, (j - lo).clamp(min=0)) * (j >= 0)
        del probs

    attn_output = out.view(1, n_heads, seq_len, v_head_dim).transpose(1, 2).contiguous().to(query.dtype)
    return attn_output, None


def _register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register(ATTN_IMPL, probe_attention_forward)
    # causal (and sliding window) mask is built inside probe_attention_forward
    AttentionMaskInterface.register(ATTN_IMPL, lambda *args, **kwargs: None)


def select_tokens(rows_fn, seq_len: int, top_k: int, top_p: float, row_chunk: int = 512) -> List[Dict[str, Any]]:
    """
    rows_fn(start, end) -> [R, T] rows of the layer- and head-averaged attention probabilities (lower triangular).
    Per row i: top-K previous tokens  ∪  top-P nucleus under norm_scores. Results sorted by score, descending.
    """
    import torch

    res = []
    for start in range(0, seq_len, row_chunk):
        end = min(seq_len, start + row_chunk)
        rows = rows_fn(start, end) # shape=(row_chunk, seq_len)
        q_pos = torch.arange(start, end, device=rows.device)[:, None]
        k_pos = torch.arange(seq_len, device=rows.device)[None, :]
        valid = k_pos < q_pos # shape=(row_chunk, seq_len)
        scores = torch.where(valid, rows, torch.zeros_like(rows)) # shape=(row_chunk, seq_len)
        cand_mass = scores.sum(dim=-1, keepdim=True) # shape=(row_chunk, 1)
        norm = scores / cand_mass.clamp(min=1e-30) # shape=(row_chunk, seq_len)
        vals, idx = torch.where(valid, norm, torch.full_like(norm, -1.0)).sort(dim=-1, descending=True) # shape=(row_chunk, seq_len)
        is_valid = vals >= 0 # shape=(row_chunk, seq_len)
        rank = torch.arange(seq_len, device=rows.device)[None, :] # shape=(1, seq_len)
        mass_before = torch.cumsum(vals.clamp(min=0), dim=-1) - vals.clamp(min=0) # shape=(row_chunk, seq_len)
        selected = is_valid & ((rank < top_k) | (mass_before < top_p)) # shape=(row_chunk, seq_len)
        counts = selected.sum(dim=-1).tolist() # shape=(row_chunk,)
        sel_idx = idx[selected].tolist() # shape=(sum(counts),)
        sel_raw = scores.gather(1, idx)[selected].tolist() # shape=(sum(counts),)
        sel_norm = vals[selected].tolist() # shape=(sum(counts),)
        mass = cand_mass.squeeze(-1).tolist() # shape=(row_chunk)
        offset = 0
        for r, c in enumerate(counts):
            res.append({
                "attended_idx": sel_idx[offset:offset + c],
                "scores": sel_raw[offset:offset + c],
                "norm_scores": sel_norm[offset:offset + c],
                "candidate_mass": mass[r],
            })
            offset += c
    return res


def _load_model(model_name: str, attn_impl: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="cuda",
                                                 attn_implementation=attn_impl)
    model.eval()
    torch.set_grad_enabled(False)
    return model, tokenizer


def _text_config(model):
    """Config of the text decoder (the sub-config for multimodal checkpoints such as Gemma 4)."""
    return model.config.get_text_config()


def _decoder(model):
    """
    The text decoder (module with .layers). Called directly, it skips the [T, vocab] logits and, for multimodal
    checkpoints such as Gemma 4 (Gemma4ForConditionalGeneration), the vision/audio towers.
    """
    base = model.model
    return getattr(base, "language_model", base)


def _layer_groups(model, layers: List[int]) -> Dict[str, List[int]]:
    """Selected layers split into local (sliding window) and global (full attention) layers."""
    cfg = _text_config(model)
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    return {
        "local": [l for l in layers if types[l] == "sliding_attention"],
        "global": [l for l in layers if types[l] != "sliding_attention"],
    }


def _tokenize(tokenizer, text: str) -> Dict[str, Any]:
    # tokenizer's default special tokens: nothing for Qwen3, <bos> (offsets (0, 0)) for Gemma, which needs it
    enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    ids = enc["input_ids"]
    return {
        "input_ids": ids,
        "tokens": [tokenizer.decode([t]) for t in ids],
        "offsets": [list(o) for o in enc["offset_mapping"]],
    }


def _record_attention(model, input_ids: List[int], layers: List[int], mem_budget_gb: float) -> AttentionRecorder:
    import torch

    global RECORDER
    RECORDER = AttentionRecorder(layers, mem_budget_gb)
    ids = torch.tensor([input_ids], device="cuda")
    _decoder(model)(input_ids=ids, use_cache=False)
    rec, RECORDER = RECORDER, None
    assert sorted(rec.seen_layers) == sorted(layers), (rec.seen_layers, layers)
    groups = _layer_groups(model, layers)
    assert all(sorted(rec.seen[g]) == groups[g] for g in groups), (rec.seen, groups)
    return rec


# Qwen3-30B-A3B FP8 weights are ~31 GB (bf16: ~61 GB), Gemma 4 26B-A4B bf16 ~52 GB, ERNIE 4.5 21B-A3B bf16 ~41 GB,
# DeepSeek-V2-Lite bf16 ~31 GB; the rest of the 80 GB H100 goes to the [T, T] attention accumulator
@app.function(
    gpu="H100",
    timeout=3600,
    volumes={HF_CACHE_VOL_PATH: modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    memory=65536,
)
def run_remote(
    text: str,
    repo: str,
    model_name: str,
    top_k: int,
    top_p: float,
    layers: Optional[List[int]],
    max_tokens: Optional[int],
    mem_budget_gb: float,
    k_to_prune: int,
    calib: Dict[str, Any],
    importance_metric: str,
    importance: Optional[Dict[str, Dict[int, List[float]]]],
    reverse_pruning: bool = False,
) -> Dict[str, Any]:
    """importance: precomputed {metric: {layer: scores}} for this calibration config, or None to compute it."""
    import datasets
    import torch
    from huggingface_hub import HfApi

    _register_attention()
    model, tokenizer = _load_model(model_name, ATTN_IMPL)
    pruning_handles, pruned_experts, computed_importance = None, {}, None
    if k_to_prune > 0:
        _moe_family(model)  # fails before the calibration pass if the model has no pruning support
    if k_to_prune > 0:
        if importance is None:
            importance = computed_importance = compute_expert_importance(model, tokenizer, calib)
        ranking = rank_experts(importance[importance_metric], reverse=reverse_pruning)
        pruning_handles, pruned_experts = add_pruning_hooks(model, ranking, k_to_prune)
    text_cfg = _text_config(model)
    n_layers = text_cfg.num_hidden_layers
    layers = list(range(n_layers)) if layers is None else layers
    assert all(0 <= l < n_layers for l in layers), f"layers must be in [0, {n_layers})"
    layer_groups = _layer_groups(model, layers)
    # attention: all selected layers; with both local and global layers selected also each group on its own
    configs = {"attention": [g for g in ("local", "global") if layer_groups[g]]}
    if all(layer_groups.values()):
        configs |= {"attention_local": ["local"], "attention_global": ["global"]}

    tok = _tokenize(tokenizer, text)
    if max_tokens is not None and len(tok["input_ids"]) > max_tokens:
        print(f"truncating {len(tok['input_ids'])} -> {max_tokens} tokens")
        tok = {k: v[:max_tokens] for k, v in tok.items()}
    n = len(tok["input_ids"])
    assert n > 0, "empty input"
    native = NATIVE_CONTEXT.get(text_cfg.model_type, text_cfg.max_position_embeddings)
    if n > native:
        print(f"warning: {n} tokens exceeds the native context of {native}")

    t0 = time.time()
    rec = _record_attention(model, tok["input_ids"], layers, mem_budget_gb)
    print(f"{n} tokens, forward {time.time() - t0:.1f}s, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    datasets.Dataset.from_list([{"text": text, **tok}]).push_to_hub(repo, config_name="tokens", private=False)
    for config_name, groups in configs.items():
        selected = select_tokens(rec.rows(groups, n), n, top_k, top_p)
        print(f"{config_name}: {sum(len(s['attended_idx']) for s in selected) / n:.2f} attended tokens / token")
        attn_rows = [{"token_idx": i, "token_id": tok["input_ids"][i], **sel} for i, sel in enumerate(selected)]
        del selected
        # pushed one by one: the rows of a long document with a large top-k take several GB of RAM
        datasets.Dataset.from_list(attn_rows).push_to_hub(repo, config_name=config_name, private=False)
        del attn_rows
    del rec

    run_cfg = {
        "model": model_name,
        "top_k": top_k,
        "top_p": top_p,
        "layers": layers,
        "layer_groups": layer_groups,
        "sliding_window": text_cfg.sliding_window if layer_groups["local"] else None,
        # {config name: layers averaged in it}
        "configs": {name: sorted(l for g in groups for l in layer_groups[g]) for name, groups in configs.items()},
        "max_tokens": max_tokens,
        "special_tokens": "tokenizer default: none for Qwen3, ERNIE 4.5 and DeepSeek-V2-Lite, "
                          "<bos> prepended (token 0, offsets [0, 0]) for Gemma",
        "aggregation": "mean over heads, then mean over layers",
        "norm_scores": "score / sum of scores of previous tokens",
        "selection": "top-K previous tokens ∪ top-P nucleus under norm_scores",
        "experts_to_prune": k_to_prune,
        "pruning": None if k_to_prune == 0 else {
            "method": "per layer, k {} important experts by router statistics on a calibration set".format(
                "most" if reverse_pruning else "least"),
            "reverse": reverse_pruning,
            "importance_metric": importance_metric,
            "importance_metric_description": IMPORTANCE_METRICS[importance_metric],
            "calibration": calib,
            # {layer index: score per expert}; json keys become strings
            "importance": importance[importance_metric],
        },
        # {layer index: expert indices excluded from routing}; json keys become strings
        "pruned_experts": pruned_experts,
    }
    HfApi().upload_file(
        path_or_fileobj=json.dumps(run_cfg, indent=2).encode(),
        path_in_repo="run_config.json",
        repo_id=repo,
        repo_type="dataset",
    )
    return {"n_tokens": n, "layers": layers, "configs": list(configs), "importance": computed_importance}


# ---------------------------------------------------------------------------------------------------------------------
# local entrypoint
# ---------------------------------------------------------------------------------------------------------------------

def parse_layers(spec: str) -> Optional[List[int]]:
    """'all' -> None; '0,3,10-12' -> [0, 3, 10, 11, 12]."""
    if spec.strip().lower() == "all":
        return None
    layers = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            layers.update(range(int(a), int(b) + 1))
        else:
            layers.add(int(part))
    return sorted(layers)


def load_importance(path: Path, calib: Dict[str, Any]) -> Optional[Dict[str, Dict[int, List[float]]]]:
    """Cached expert importance, or None if the file does not exist. Fails if it was made with another config."""
    if not path.exists():
        return None
    stored = json.loads(path.read_text())
    if stored["calibration"] != calib:
        raise ValueError(
            f"{path} was computed with calibration {stored['calibration']}, current is {calib}; "
            f"pass another --importance-file or delete it to recompute"
        )
    print(f"using expert importance from {path}")
    return {m: {int(i): s for i, s in per_layer.items()} for m, per_layer in stored["importance"].items()}


def main(args: Namespace):
    assert args.top_k >= 0 and 0.0 <= args.top_p <= 1.0
    path = Path(args.file)
    calib = {
        "model": args.model,
        "dataset": "allenai/c4",
        "subset": "en",
        "split": "validation",
        "n_samples": args.calib_samples,
        "seq_len": args.calib_seq_len,
        "seed": args.seed,
    }
    importance_path = Path(args.importance_file)
    importance = load_importance(importance_path, calib) if args.experts_to_prune > 0 else None
    with app.run():
        res = run_remote.remote(
            path.read_text(), args.repo, args.model, args.top_k, args.top_p, parse_layers(args.layers),
            args.max_tokens, args.mem_budget_gb, args.experts_to_prune, calib, args.importance, importance,
            args.reverse_pruning,
        )
    if res["importance"] is not None:
        # reused by later runs, so every pruning level uses the same ranking
        importance_path.write_text(json.dumps({"calibration": calib, "importance": res["importance"]}, indent=2))
        print(f"saved expert importance to {importance_path}")
    print(f"pushed {res['configs']} for {res['n_tokens']} tokens (layers {res['layers']}) "
          f"to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--file", required=True, help="path to the input text file")
    parser.add_argument("--repo", required=True, help="HF dataset repo to push to, e.g. user/name (public)")
    parser.add_argument("--model", default=MODEL_NAME, help="HF model id: Qwen3 family (bf16 original: "
                                                            "Qwen/Qwen3-30B-A3B), Gemma 4 (e.g. google/gemma-4-26B-A4B), "
                                                            "ERNIE 4.5 (e.g. baidu/ERNIE-4.5-21B-A3B-PT) or "
                                                            "DeepSeek-V2-Lite (e.g. deepseek-ai/DeepSeek-V2-Lite)")
    parser.add_argument("--experts-to-prune", type=int, default=0,
                        help="how many of the least important experts to turn off in every MoE layer")
    parser.add_argument("--reverse-pruning", action="store_true",
                        help="turn off the most important experts instead (same importance ranking, reversed)")
    parser.add_argument("--importance", default="prob", choices=sorted(IMPORTANCE_METRICS),
                        help="expert importance score: " + "; ".join(f"{k}: {v}" for k, v in IMPORTANCE_METRICS.items()))
    parser.add_argument("--importance-file", default="expert_importance.json",
                        help="local cache of expert importance; computed on the first pruned run, reused afterwards")
    parser.add_argument("--calib-samples", type=int, default=128, help="number of C4 calibration sequences")
    parser.add_argument("--calib-seq-len", type=int, default=2048, help="tokens per C4 calibration sequence")
    parser.add_argument("--seed", type=int, default=2137, help="seed for the C4 calibration subsample")
    parser.add_argument("--top-k", type=int, default=5, help="top-K previous tokens per token (0 disables)")
    parser.add_argument("--top-p", type=float, default=0.5, help="top-P nucleus of previous tokens per token (0 disables)")
    parser.add_argument("--layers", default="all", help="layers to average over: 'all' or e.g. '0,3,24-47'; for "
                                                        "models with sliding window layers (Gemma 4) local and global "
                                                        "layers are also saved separately")
    parser.add_argument("--max-tokens", type=int, default=None, help="truncate the document to this many tokens")
    parser.add_argument("--mem-budget-gb", type=float, default=4.0, help="GPU memory per attention chunk")
    with modal.enable_output():
        main(parser.parse_args())
