"""
For every token of the input text file, find the most important previous tokens it attends to in Qwen3-30B-A3B
(official FP8 checkpoint by default: block-wise FP8 weights in the linear layers, attention itself in fp32 here).

    score[i, j] = mean over selected layers ( mean over all heads ( softmax-prob[layer, head, i, j] ) ),  j < i
    norm_score[i, j] = score[i, j] / sum over j' < i of score[i, j']   (row renormalized over previous tokens)
Kept per token i: union of the top-K previous tokens and the top-P nucleus (smallest set of highest-scoring
previous tokens whose norm_scores sum to >= P).

Inference runs on Modal; results are pushed to a public HF dataset with configs:
    attention: one row per token        (token_idx, token_id, attended_idx, scores, norm_scores, candidate_mass)
    tokens: currently only one row, list of tokens and list of strings corresponding to them
plus run_config.json with the parameters used.

Expert pruning (--experts-to-prune k): the unpruned model is run on a C4 calibration subsample and router statistics
are collected per MoE layer (--importance: mean router probability by default). In every MoE layer the k least
important experts are excluded from routing. The importance is cached locally (--importance-file) and reused, so runs
with different k share one ranking and the pruned sets are nested.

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
import modal


MODEL_NAME = "Qwen/Qwen3-30B-A3B-FP8"
NATIVE_CONTEXT = 32768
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


def _add_pruning_hooks_qwen3_moe(
    model: Qwen3MoePreTrainedModel, ranking: Dict[int, List[int]], k: int
) -> Tuple[list, Dict[int, List[int]]]:
    # every token still needs num_experts_per_tok unpruned experts to route to
    max_k = model.config.num_experts - model.config.num_experts_per_tok
    assert 0 < k <= max_k, f"experts to prune must be in [1, {max_k}]"
    handles = []
    pruned = {}
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            experts_to_prune = sorted(ranking[i][:k])
            print("turning off experts", experts_to_prune, "on layer ", i)
            handles.append(layer.mlp.gate.register_forward_hook(TemporaryPruningHookQwen3Moe(experts_to_prune)))
            pruned[i] = experts_to_prune
    return handles, pruned


def add_pruning_hooks(model, ranking: Dict[int, List[int]], k: int) -> Tuple[list, Dict[int, List[int]]]:
    """
    Prunes the k least important experts of every MoE layer. ranking: {layer index: expert indices, least important
    first}. With a fixed ranking the pruned sets are nested: pruned(k) ⊂ pruned(k + 1).
    Returns hook handles and {layer index: pruned expert indices}.
    """
    if isinstance(model, Qwen3MoePreTrainedModel):
        return _add_pruning_hooks_qwen3_moe(model, ranking, k)
    raise ValueError(f"{type(model).__name__} not supported for pruning")


# ---------------------------------------------------------------------------------------------------------------------
# expert importance from router statistics on a calibration set
# ---------------------------------------------------------------------------------------------------------------------

IMPORTANCE_METRICS = {
    "prob": "mean router softmax probability over calibration tokens",
    "freq": "fraction of calibration tokens routed to the expert (top-k selection)",
    "weight": "mean routing weight over calibration tokens (top-k gate weight as used by the model, 0 when not selected)",
}


class ExpertUsageHook:
    """Forward hook on a Qwen3 MoE router; accumulates per-expert statistics (fp64)."""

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
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            hooks[i] = ExpertUsageHook(num_experts)
            handles.append(layer.mlp.gate.register_forward_hook(hooks[i]))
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


def rank_experts(scores: Dict[int, List[float]]) -> Dict[int, List[int]]:
    """{layer: expert indices sorted by score ascending (least important first), ties broken by index}."""
    return {i: sorted(range(len(s)), key=lambda e: (s[e], e)) for i, s in scores.items()}



class AttentionRecorder:
    """Accumulates the sum over recorded layers of the head-averaged attention matrix [T, T] (fp32)."""

    def __init__(self, layers: List[int], mem_budget_gb: float):
        self.layers = set(layers)
        self.mem_budget_bytes = mem_budget_gb * 2**30
        self.acc = None
        self.seen_layers: Set[int] = set()


RECORDER: Optional[AttentionRecorder] = None


def probe_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """
    Drop-in replacement of HF eager causal attention, computed in fp32 and chunked over queries. Ignores
    `attention_mask` (single unpadded sequence, no KV cache) and builds the causal mask itself.

    query: [1, H, T, D]; key, value: [1, Hkv, T, D]. Returns (attn_output [1, T, H, D], None).
    """
    import torch

    rec = RECORDER
    bsz, n_heads, _, head_dim = query.shape
    seq_len = key.shape[2]
    assert bsz == 1, "probe attention supports a single sequence"
    assert query.shape[2] == seq_len, "probe attention expects a full forward pass without KV cache"
    assert getattr(module, "sliding_window", None) is None, "sliding window attention is not supported"
    n_kv = key.shape[1]
    groups = n_heads // n_kv
    dev = query.device
    record = rec is not None and module.layer_idx in rec.layers
    if record:
        if rec.acc is None:
            rec.acc = torch.zeros(seq_len, seq_len, dtype=torch.float32, device=dev)
        assert module.layer_idx not in rec.seen_layers
        rec.seen_layers.add(module.layer_idx)

    # head h uses kv head h // groups (same as HF repeat_kv)
    q = query[0].float().view(n_kv, groups, seq_len, head_dim)
    k = key[0].float().unsqueeze(1)    # [Hkv, 1, T, D]
    v = value[0].float().unsqueeze(1)  # [Hkv, 1, T, D]
    out = torch.empty(n_kv, groups, seq_len, head_dim, dtype=torch.float32, device=dev)

    # we do chunking sice calculating everything at once may be infeasible
    budget = rec.mem_budget_bytes if rec is not None else 4 * 2**30
    chunk = max(1, min(seq_len, int(budget // (3 * 4 * n_heads * seq_len))))

    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        q_pos = torch.arange(start, end, device=dev)[:, None]
        k_pos = torch.arange(end, device=dev)[None, :]
        logits = torch.matmul(q[:, :, start:end], k[:, :, :end].transpose(-1, -2)) * scaling
        # causal mask: query i sees keys j <= i
        logits.masked_fill_(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        del logits
        out[:, :, start:end] = torch.matmul(probs, v[:, :, :end])
        if record:
            rec.acc[start:end, :end] += probs.mean(dim=(0, 1))
        del probs

    attn_output = out.view(1, n_heads, seq_len, head_dim).transpose(1, 2).contiguous().to(query.dtype)
    return attn_output, None


def _register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register(ATTN_IMPL, probe_attention_forward)
    # causal mask is built inside probe_attention_forward
    AttentionMaskInterface.register(ATTN_IMPL, lambda *args, **kwargs: None)


def select_tokens(avg, top_k: int, top_p: float, row_chunk: int = 512) -> List[Dict[str, Any]]:
    """
    avg: [T, T] layer- and head-averaged attention probabilities (lower triangular).
    Per row i: top-K previous tokens  ∪  top-P nucleus under norm_scores. Results sorted by score, descending.
    """
    import torch

    seq_len = avg.shape[0]
    res = []
    for start in range(0, seq_len, row_chunk):
        end = min(seq_len, start + row_chunk)
        q_pos = torch.arange(start, end, device=avg.device)[:, None]
        k_pos = torch.arange(seq_len, device=avg.device)[None, :]
        valid = k_pos < q_pos # shape=(row_chunk, seq_len)
        scores = torch.where(valid, avg[start:end], torch.zeros_like(avg[start:end])) # shape=(row_chunk, seq_len)
        cand_mass = scores.sum(dim=-1, keepdim=True) # shape=(row_chunk, 1)
        norm = scores / cand_mass.clamp(min=1e-30) # shape=(row_chunk, seq_len)
        vals, idx = torch.where(valid, norm, torch.full_like(norm, -1.0)).sort(dim=-1, descending=True) # shape=(row_chunk, seq_len)
        is_valid = vals >= 0 # shape=(row_chunk, seq_len)
        rank = torch.arange(seq_len, device=avg.device)[None, :] # shape=(1, seq_len)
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


def _tokenize(tokenizer, text: str) -> Dict[str, Any]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    return {
        "input_ids": ids,
        "tokens": [tokenizer.decode([t]) for t in ids],
        "offsets": [list(o) for o in enc["offset_mapping"]],
    }


def _attention_matrix(model, input_ids: List[int], layers: List[int], mem_budget_gb: float):
    import torch

    global RECORDER
    RECORDER = AttentionRecorder(layers, mem_budget_gb)
    ids = torch.tensor([input_ids], device="cuda")
    # base model only: skips the [T, vocab] logits
    model.model(input_ids=ids, use_cache=False)
    rec, RECORDER = RECORDER, None
    assert sorted(list(rec.seen_layers)) == sorted(layers), (rec.seen_layers, layers)
    return rec.acc.div_(len(layers))


# FP8 weights are ~31 GB (bf16: ~61 GB); the rest of the 80 GB H100 goes to the [T, T] attention accumulator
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
) -> Dict[str, Any]:
    """importance: precomputed {metric: {layer: scores}} for this calibration config, or None to compute it."""
    import datasets
    import torch
    from huggingface_hub import HfApi

    _register_attention()
    model, tokenizer = _load_model(model_name, ATTN_IMPL)
    pruning_handles, pruned_experts, computed_importance = None, {}, None
    if k_to_prune > 0:
        if importance is None:
            importance = computed_importance = compute_expert_importance(model, tokenizer, calib)
        ranking = rank_experts(importance[importance_metric])
        pruning_handles, pruned_experts = add_pruning_hooks(model, ranking, k_to_prune)
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers)) if layers is None else layers
    assert all(0 <= l < n_layers for l in layers), f"layers must be in [0, {n_layers})"

    tok = _tokenize(tokenizer, text)
    if max_tokens is not None and len(tok["input_ids"]) > max_tokens:
        print(f"truncating {len(tok['input_ids'])} -> {max_tokens} tokens")
        tok = {k: v[:max_tokens] for k, v in tok.items()}
    n = len(tok["input_ids"])
    assert n > 0, "empty input"
    if n > NATIVE_CONTEXT:
        print(f"warning: {n} tokens exceeds the native context of {NATIVE_CONTEXT}")

    t0 = time.time()
    avg = _attention_matrix(model, tok["input_ids"], layers, mem_budget_gb)
    selected = select_tokens(avg, top_k, top_p)
    print(f"{n} tokens, {time.time() - t0:.1f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
          f"{sum(len(s['attended_idx']) for s in selected) / n:.2f} attended tokens / token")
    del avg

    token_rows = [{"text": text, **tok}]
    attn_rows = [
        {"token_idx": i, "token_id": tok["input_ids"][i], **sel}
        for i, sel in enumerate(selected)
    ]
    run_cfg = {
        "model": model_name,
        "top_k": top_k,
        "top_p": top_p,
        "layers": layers,
        "max_tokens": max_tokens,
        "aggregation": "mean over heads, then mean over layers",
        "norm_scores": "score / sum of scores of previous tokens",
        "selection": "top-K previous tokens ∪ top-P nucleus under norm_scores",
        "experts_to_prune": k_to_prune,
        "pruning": None if k_to_prune == 0 else {
            "method": "per layer, k least important experts by router statistics on a calibration set",
            "importance_metric": importance_metric,
            "importance_metric_description": IMPORTANCE_METRICS[importance_metric],
            "calibration": calib,
            # {layer index: score per expert}; json keys become strings
            "importance": importance[importance_metric],
        },
        # {layer index: expert indices excluded from routing}; json keys become strings
        "pruned_experts": pruned_experts,
    }
    datasets.Dataset.from_list(token_rows).push_to_hub(repo, config_name="tokens", private=False)
    datasets.Dataset.from_list(attn_rows).push_to_hub(repo, config_name="attention", private=False)
    HfApi().upload_file(
        path_or_fileobj=json.dumps(run_cfg, indent=2).encode(),
        path_in_repo="run_config.json",
        repo_id=repo,
        repo_type="dataset",
    )
    return {"n_tokens": n, "layers": layers, "importance": computed_importance}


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
            args.max_tokens, args.mem_budget_gb, args.experts_to_prune, calib, args.importance, importance
        )
    if res["importance"] is not None:
        # reused by later runs, so every pruning level uses the same ranking
        importance_path.write_text(json.dumps({"calibration": calib, "importance": res["importance"]}, indent=2))
        print(f"saved expert importance to {importance_path}")
    print(f"pushed {res['n_tokens']} token rows (layers {res['layers']}) to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--file", required=True, help="path to the input text file")
    parser.add_argument("--repo", required=True, help="HF dataset repo to push to, e.g. user/name (public)")
    parser.add_argument("--model", default=MODEL_NAME, help="HF model id (full causal attention, e.g. Qwen3 family; "
                                                            "bf16 original: Qwen/Qwen3-30B-A3B)")
    parser.add_argument("--experts-to-prune", type=int, default=0,
                        help="how many of the least important experts to turn off in every MoE layer")
    parser.add_argument("--importance", default="prob", choices=sorted(IMPORTANCE_METRICS),
                        help="expert importance score: " + "; ".join(f"{k}: {v}" for k, v in IMPORTANCE_METRICS.items()))
    parser.add_argument("--importance-file", default="expert_importance.json",
                        help="local cache of expert importance; computed on the first pruned run, reused afterwards")
    parser.add_argument("--calib-samples", type=int, default=128, help="number of C4 calibration sequences")
    parser.add_argument("--calib-seq-len", type=int, default=2048, help="tokens per C4 calibration sequence")
    parser.add_argument("--seed", type=int, default=2137, help="seed for the C4 calibration subsample")
    parser.add_argument("--top-k", type=int, default=5, help="top-K previous tokens per token (0 disables)")
    parser.add_argument("--top-p", type=float, default=0.5, help="top-P nucleus of previous tokens per token (0 disables)")
    parser.add_argument("--layers", default="all", help="layers to average over: 'all' or e.g. '0,3,24-47'")
    parser.add_argument("--max-tokens", type=int, default=None, help="truncate the document to this many tokens")
    parser.add_argument("--mem-budget-gb", type=float, default=4.0, help="GPU memory per attention chunk")
    with modal.enable_output():
        main(parser.parse_args())
