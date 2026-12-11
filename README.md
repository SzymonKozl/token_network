# Network science on graph formed by attention matrix
## Data collection details
Model: `Qwen/Qwen3-30B-A3B-FP8`. We use quantized version to reduce computation footprint. Inference is done on Modal cloud platform (big thanks for free 30$ credits) on H100 GPU. Current setup should work for around 30k token sequences.

Also supported: Gemma 4 (`--model google/gemma-4-26B-A4B`, MoE, 30 layers, bf16 without quantization). Its weights
take 48 GB, and a 32,768-token document peaked at 62 GB of the H100's 80 GB, so roughly 50k tokens is the limit there.
Gemma 4 mixes local layers (sliding window: each token sees only the previous 1024 tokens) and global layers (full
attention), 5:1 (global layers: 5, 11, 17, 23, 29). Gemma's tokenizer prepends `<bos>`, which becomes token 0 (offsets
`[0, 0]`); it gets about 30% of the attention in global layers. Expert pruning is not implemented for Gemma.

Also supported: ERNIE 4.5 (`--model baidu/ERNIE-4.5-21B-A3B-PT`, MoE, 28 layers, bf16), with conventional attention:
full causal attention in every layer, grouped-query (20 query / 4 key-value heads), RoPE, no sliding window or sinks.
Weights take 41 GB; a 32,768-token document peaked at 49 GB. Its tokenizer adds no special tokens (like Qwen).
Expert pruning works too: layers 1–27 are MoE (layer 0 is dense), each with 64 routed experts (6 per token) and 2
shared experts that every token uses. Only routed experts are pruned (k ≤ 58); shared experts stay untouched.
## Aggregation
We average the attention scores across attention heads, then across layers, to obtain single matrix. Other aggregation methods are also worth considering in the future (for example taking max value, or just focusing on a single layer.)

### Env setup
```bash
uv venv && uv pip install -r requirements.txt
```
Modal login
```bash
uv run modal setup
```
Requires Modal secret `huggingface-secret` (with `HF_TOKEN`, write access) and uses the `hf-cache` volume.
### Usage
```bash
uv run attention_topk.py --repo user/my-dataset --file a.txt --top-k 5 --top-p 0.5 --layers 24-47
```
#### Expert pruning
We use expert pruning to provide dynamics needed for comparing different perplexity values. The other choice would be to use actual checkpoints from training process, but due to scarcity of datasets suiting us and high cost of producing checkpoint ourselves, we use pruning. Pruning is done by establishing the experts importance by sorting them by router scores gathered on C4 dataset and removing last k experts. The procedure was designed to reduce the chance that usefull expert will be removed in less aggresive pruning run while stay in more aggresive one, which could impact desired perplexity fall. For comparable prunings, i recommend using the same C4 sample / aggregated router scores.

`--reverse-pruning` (in `attention_topk.py` and `perplexity.py`) prunes in the opposite order: the k most important
experts are removed first. It uses the same cached importance, only the ranking is reversed.

#### Scripts for all pruning levels
`scripts/get_attention.sh`, `scripts/perplexity.sh` and `scripts/download.sh` run the attention datasets, the
perplexities and the downloads for every pruning level of a model. The unpruned run is reused, so it is not
part of the levels. Settings are in `scripts/config.sh`, selected with env variables:
```bash
MODEL=ernie REVERSE=1 scripts/get_attention.sh   # MODEL=qwen|ernie, REVERSE=0|1; DRY_RUN=1 prints the commands
MODEL=ernie REVERSE=1 scripts/perplexity.sh      # EXTRA_KEPT=64 also evaluates the unpruned model
MODEL=ernie REVERSE=1 scripts/download.sh        # to data/{model}/rj_c4probrev_{kept} (reverse) or the forward dirs
```

#### Perplexity of pruned models
```bash
uv run perplexity.py --experts-kept 16,32,48,64,80,96,112,128 --n-samples 256
```
Held-out C4 (same shuffled stream as calibration, starting after the calibration documents), same expert ranking as
the attention runs. Results go to `data_analysis/results/{qwen|ernie}/perplexity_c4.csv` (`{qwen|ernie}_rev/` with `--reverse-pruning`).
### Output dataset format
- config `tokens`, one row: `text, input_ids, tokens, offsets` (char offsets into
  `text`)
- config `attention`, one row per token:
  `token_idx, token_id, attended_idx, scores, norm_scores, candidate_mass`
  (`attended_idx` sorted by score, descending; `candidate_mass` = sum of all attention scores for the token (including rejected in filtering))
- Gemma 4 only (when the selected layers include both kinds): configs `attention_local` and `attention_global`, same
  columns, averaged over only the local or only the global layers. `attention` averages over all selected layers, where
  tokens more than 1024 positions back get scores from the 5 global layers only.
- `run_config.json`: parameters of the run
### Datasets produced up to now:
####  `SzymonKozl/graph_test1` - https://huggingface.co/datasets/SzymonKozl/graph_test1
Test one, english plain text of Shakespeare "Midnight summer's dream" (credits to https://github.com/cobanov/shakespeare-dataset.git). around 27k tokens. Min. 1k connections for each token. Took around 0.2$ to generate.

Q: How to use this in R?

A: Ask chat gpt, provide him above link

## model-centered analysis
### data_analysis/compare_prunings.r
requires hf datasets downloaded under `data/{ernie|qwen}`. Download command (for single graph):
```bash
hf download --repo-type dataset --local-dir data/{model}/rj_{experts_kept} SzymonKozl/{dataset_path}
```

It requires also perplexities:
```bash
python perplexity.py <options>
```
It generates:
* perplexity, clustering coefficient and mean distance plotted against number of experts pruned
* perplexity against clustering coef and mean dist
* for each number of removed experts:
  * distribution of edge "lengths", defined as difference in tokens positions in a form of a histogram and as probability fitted with power law/exp function
  * distribution of shortest distances
Each in variant with or without attention sink removed.
Whether we treat graph as directed or undirected can be controlled with `DIRECTED` variable inside script.
The model (`MODEL`: `qwen` or `ernie`, see `MODELS` for expert counts and run dirs) and the removed attention
sink positions (`sink_tokens` in `MODELS`, 0-based; specific to the input text) are also set at the top of the script. Outputs go to
`data_analysis/results/{model}/`. `REVERSE <- TRUE` analyzes the reverse-pruned runs (`data/{model}/rj_c4probrev_*`,
plus the shared unpruned run) and saves to `data_analysis/results/{model}_rev/`.
