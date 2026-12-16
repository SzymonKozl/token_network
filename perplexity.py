"""
Perplexity of Qwen3-30B-A3B (or ERNIE 4.5 / DeepSeek-V2-Lite via --model) with importance-pruned experts on held-out C4.

Pruning is the same as in attention_topk.py: in every MoE layer the k least important experts (by router statistics on
the C4 calibration set, cached in --importance-file) are excluded from routing; with --reverse-pruning the k most
important ones. Evaluation chunks come from the same
shuffled C4 stream, starting after the calibration documents, so the two sets are disjoint.

All pruning levels are evaluated in one Modal call (the model is loaded once); results are saved to a local CSV:
    experts_kept, experts_pruned, n_samples, seq_len, n_tokens, mean_nll, perplexity
and logged to wandb (Modal secret 'wandb-secret-2' provides WANDB_API_KEY; --no-wandb disables it).

Usage:
    python perplexity.py --experts-kept 16,32,48,64,80,96,112,128 --n-samples 256
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional
import csv
import json
import math
import time

import modal

import attention_topk as at

image = at.image.add_local_python_source("attention_topk")
app = modal.App("c4-perplexity", image=image)


def _nll(model, chunks: List[List[int]], batch_size: int) -> Dict[str, float]:
    """Summed next-token NLL over all chunks (each chunk scored on its own, first token has no prediction)."""
    import torch
    import torch.nn.functional as F

    total, n_tokens = 0.0, 0
    for start in range(0, len(chunks), batch_size):
        ids = torch.tensor(chunks[start:start + batch_size], device=model.device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:, :-1]).float()
        total += F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="sum").item()
        n_tokens += ids[:, 1:].numel()
        del hidden, logits
    return {"nll_sum": total, "n_tokens": n_tokens}


@app.function(
    gpu="H100",
    timeout=3600,
    volumes={at.HF_CACHE_VOL_PATH: modal.Volume.from_name(at.HF_CACHE_VOL_NAME, create_if_missing=True)},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("wandb-secret-2")],
    memory=65536,
)
def run_remote(
    model_name: str,
    experts_kept: List[int],
    n_samples: int,
    seq_len: int,
    batch_size: int,
    calib: Dict[str, Any],
    importance_metric: str,
    importance: Optional[Dict[str, Dict[int, List[float]]]],
    wandb_cfg: Optional[Dict[str, Any]],
    reverse_pruning: bool = False,
) -> Dict[str, Any]:
    """wandb_cfg: {project, entity, name, config} for wandb.init, or None to disable logging."""
    run = None
    if wandb_cfg is not None:
        import wandb

        run = wandb.init(**wandb_cfg)
        run.define_metric("experts_kept")
        run.define_metric("eval/*", step_metric="experts_kept")
    try:
        res = _evaluate(model_name, experts_kept, n_samples, seq_len, batch_size, calib, importance_metric,
                        importance, run, reverse_pruning)
        if run is not None:
            import wandb

            table = wandb.Table(columns=list(res["rows"][0]), data=[list(r.values()) for r in res["rows"]])
            run.log({
                "results": table,
                "perplexity_vs_experts_kept": wandb.plot.line(
                    table, "experts_kept", "perplexity", title="C4 perplexity vs experts kept"
                ),
            })
            res["wandb_url"] = run.url
        return res
    finally:
        if run is not None:
            run.finish()


def _evaluate(model_name, experts_kept, n_samples, seq_len, batch_size, calib, importance_metric, importance, run,
              reverse_pruning=False):
    model, tokenizer = at._load_model(model_name, "sdpa")
    num_experts = model.config.num_experts

    computed_importance = None
    if importance is None and any(k < num_experts for k in experts_kept):
        importance = computed_importance = at.compute_expert_importance(model, tokenizer, calib)
    ranking = at.rank_experts(importance[importance_metric], reverse=reverse_pruning) if importance is not None else None

    t0 = time.time()
    chunks = at._eval_chunks(tokenizer, calib, n_samples, seq_len)
    print(f"eval: {len(chunks)} x {seq_len} tokens, loaded in {time.time() - t0:.1f}s")

    rows = []
    for kept in experts_kept:
        k = num_experts - kept
        handles = []
        if k > 0:
            handles, _ = at.add_pruning_hooks(model, ranking, k)
        try:
            t0 = time.time()
            res = _nll(model, chunks, batch_size)
        finally:
            for h in handles:
                h.remove()
        elapsed = time.time() - t0
        mean_nll = res["nll_sum"] / res["n_tokens"]
        rows.append({
            "experts_kept": kept,
            "experts_pruned": k,
            "n_samples": n_samples,
            "seq_len": seq_len,
            "n_tokens": res["n_tokens"],
            "mean_nll": mean_nll,
            "perplexity": math.exp(mean_nll),
        })
        print(f"[{kept} experts] ppl {rows[-1]['perplexity']:.3f} (mean nll {mean_nll:.4f}), {elapsed:.1f}s")
        if run is not None:
            run.log({
                "experts_kept": kept,
                "eval/perplexity": rows[-1]["perplexity"],
                "eval/mean_nll": mean_nll,
                "eval/experts_pruned": k,
                "eval/tokens_per_s": res["n_tokens"] / elapsed,
            })
    return {"rows": rows, "importance": computed_importance}


def main(args: Namespace):
    experts_kept = sorted({int(x) for x in args.experts_kept.split(",")}, reverse=True)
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
    importance = at.load_importance(importance_path, calib)
    wandb_cfg = None if args.no_wandb else {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "name": args.wandb_name or "ppl-{}{}-n{}x{}".format(
            args.importance, "-rev" if args.reverse_pruning else "", args.n_samples, args.seq_len),
        "job_type": "perplexity",
        "config": {
            "model": args.model,
            "experts_kept": experts_kept,
            "n_samples": args.n_samples,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "importance_metric": args.importance,
            "reverse_pruning": args.reverse_pruning,
            "importance_from_cache": importance is not None,
            "calibration": calib,
            "eval_data": "held-out C4: same shuffled stream as calibration, after the calibration documents",
            "attention": "sdpa",
        },
    }
    with app.run():
        res = run_remote.remote(
            args.model, experts_kept, args.n_samples, args.seq_len, args.batch_size, calib, args.importance, importance,
            wandb_cfg, args.reverse_pruning,
        )
    if "wandb_url" in res:
        print(f"wandb run: {res['wandb_url']}")
    if res["importance"] is not None:
        importance_path.write_text(json.dumps({"calibration": calib, "importance": res["importance"]}, indent=2))
        print(f"saved expert importance to {importance_path}")

    suffix = "_rev" if args.reverse_pruning else ""
    out = Path(args.out or f"data_analysis/results/{_model_dir(args.model)}{suffix}/perplexity_c4.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(res["rows"], key=lambda r: r["experts_kept"])
    for r in rows:
        r.update(importance_metric=args.importance, reverse_pruning=args.reverse_pruning, calib_seed=args.seed)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['experts_kept']:>4} experts: ppl {r['perplexity']:.3f}")
    print(f"saved {out}")


def _model_dir(model_name: str) -> str:
    """Per-model subdirectory of data/ and data_analysis/results/, e.g. Qwen/Qwen3-30B-A3B-FP8 -> qwen."""
    name = model_name.lower()
    for short in ("qwen", "ernie", "gemma", "deepseek"):
        if short in name:
            return short
    return name.split("/")[-1]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=at.MODEL_NAME, help="HF model id")
    parser.add_argument("--experts-kept", default="16,32,48,64,80,96,112,128",
                        help="comma-separated numbers of experts kept per MoE layer (128 = unpruned)")
    parser.add_argument("--n-samples", type=int, default=256, help="number of held-out C4 sequences")
    parser.add_argument("--seq-len", type=int, default=2048, help="tokens per evaluation sequence")
    parser.add_argument("--batch-size", type=int, default=4, help="sequences per forward pass")
    parser.add_argument("--out", default=None,
                        help="output CSV (default: data_analysis/results/{qwen|ernie|...}/perplexity_c4.csv, "
                             "results/{model}_rev/ with --reverse-pruning)")
    parser.add_argument("--reverse-pruning", action="store_true",
                        help="prune the most important experts instead (same importance ranking, reversed)")
    # must match the attention runs, so the same expert ranking is used
    parser.add_argument("--importance", default="prob", choices=sorted(at.IMPORTANCE_METRICS),
                        help="expert importance score")
    parser.add_argument("--importance-file", default="expert_importance.json",
                        help="cached expert importance (computed and saved if missing)")
    parser.add_argument("--calib-samples", type=int, default=128, help="number of C4 calibration sequences")
    parser.add_argument("--calib-seq-len", type=int, default=2048, help="tokens per C4 calibration sequence")
    parser.add_argument("--seed", type=int, default=2137, help="seed of the shuffled C4 stream")
    parser.add_argument("--wandb-project", default="token-network-pruning", help="wandb project")
    parser.add_argument("--wandb-entity", default=None, help="wandb entity (default: the API key's default entity)")
    parser.add_argument("--wandb-name", default=None, help="wandb run name (default: ppl-{importance}-n{samples}x{len})")
    parser.add_argument("--no-wandb", action="store_true", help="disable wandb logging")
    with modal.enable_output():
        main(parser.parse_args())
