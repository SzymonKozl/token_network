# Preliminary report from analysis of graphs generated at pruned and baseline LLMs
## Setup
Graphs were geenrated by passing `data/romeo_juliet_en.txt` through 2 LLMs: `Qwen/Qwen3-30B-A3B-Base` and `baidu/ERNIE-4.5-21B-A3B-PT`. For now, in code, there is also infrastructure for gemma4 model for the purpose of further experiments, which i leave for now as optional since nontrivial attntion architecture in gemma - it alternates global and local attention, which mean that the graph creation procedure used on other models cannot be applied there directly, and interpretation of attention scores as edges is nontrivial due to explicit local and global scores separation.
### Attention Sinks
During analysis, so called attention sinks (see [this paper](https://arxiv.org/abs/2309.17453)) emerged. Due to their suspected nature as unwanted attention dumps, analysis was performed both with and without them, and the presented plots are the later. 
## Analysis methodology
Pruning done with disparith filter with $\alpha=0.01$. Graphs treated in directed way, undirected results also available.
## LLM Pruning
Note: Pruning here refers to the process of turning off parts of language model - not to be confused with graph filtering.

I've used pruning to provide perplexity dynamics. Pruning is one of the main approaches to reduce inference costs of the neural networks. Another option would be to use pretraining checkpoints, but due to lack of good enough datasets I currently abandoned it. Another alternative would be to used diverse dataset (like https://huggingface.co/datasets/allenai/paloma).

### Pruning Methodology
For each model, series of graphs was generated at different levels of pruning. The pruning procedure utilizes the <it>mixture of experts</it> architecture present in modern language models. Instead of standard fully connected block, it contains a group of submodules - <it>experts</it>, conceptually intended to be specialized in different tasks. For each token the simple network, called <it>router</it> assigns scores to each expert and fixed amount of experts is activated. I used commonly used approach to remove subset of experts as a pruning method. 

In the beginning, I've obtained estimated expert importance - averaged router scores (see `expert_importance.json` for qwen and `expert_importance_ernie.json` for ernie). The scores were obtained on subset of general-purpose C4 dataset coming from web crawlers.

The pruning was facilitated by switching off $k$ experts with smallest scores. 

I have tested switching off 16,32,48,64,80,96,112 of 128 experts in Qwen and 8,16,24,32,40,48,56 of 64 experts in ernie. The graphs obtained this way are available under
```
SzymonKozl/ernie_romeo_juliet_en_c4prob_{64-experts_pruned}
```
 for ernie and 
```
SzymonKozl/romeo_juliet_en_c4prob_{128-experts_pruned}
```
for qwen.
Additionally, graphs obtained on nonpruned models are available here:
```
SzymonKozl/ernie_romeo_juliet_en
```
and 
```
SzymonKozl/romeo_juliet_en
```
for qwen.
### Significant results
#### Network formation in Qwen
For Qwen, I've observed network formation process visible when going from most to least pruned models.
![](../data_analysis/results/qwen/prunings_mean_distance_no_token0_directed.png)
*mean distance in graph falls when model can use more experts in Qwen*
![](../data_analysis/results/qwen/prunings_mean_clustering_no_token0_directed.png) 
*clustering coefficient slightly falls with the number of available experts in Qwen*
![](../data_analysis/results/qwen/prunings_small_world_sigma_no_token0_directed.png)
*Small world coefficient raises sharply in Qwen*
As the perplexity was falling with the number of experts, we can look at the correlation between it and above metrics:
![](../data_analysis/results/qwen/ppl_vs_small_world_no_token0_directed.png)
*With raising small world coefficient perplexity falls.*
#### Observations on Ernie
Ernie model, on the other hand, provided less clear conclusions.
![](../data_analysis/results/ernie/prunings_mean_distance_no_token0_6_71_directed.png)
*For Ernie, mean distance in graph falls initially then oscillates*
![](../data_analysis/results/ernie/prunings_mean_clustering_no_token0_6_71_directed.png) 
*For Ernie clustering initially falls to raise afterwards, surpassing initial value*
![](../data_analysis/results/ernie/prunings_small_world_sigma_no_token0_6_71_directed.png)
*The same dynamic can be observed for small world coef*
![](../data_analysis/results/ernie/ppl_vs_small_world_no_token0_6_71_directed.png)
*Perplexity seems to fall with raise of small-wordness, however 8-expert sample remains an outlier*
#### Divergence discussion
The lack of Qwen's mononotous behaviour in Ernie may come from the fact that we might look at different phases of performance degredation. The magnitude of changes in distance and in perplexity, much smaller than in Qwen, may suggest that, contrary to large (>1000) perplexity observed in 16-expert Qwen, 8-expert Ernie still remains relatively capable. This might be the effect of additionall architecture feature present in Ernie. Being multimodal, it contains 2 "shared experts" used for both text and images. Pruning procedure did not touch them and their usefulness was not assessed.

To further investigate graphs from low-expert scenarios, edge "lengths" (differencecs in tokens' positions) distributions were compared:
![](../data_analysis/results/qwen/edge_length_distributions_directed/edge_length_pmf_no_token0_016.png)
*For 16-expert Qwen, edge length distribution is closer to exponential one than to the power law*
![](../data_analysis/results/qwen/edge_length_distributions_directed/edge_length_pmf_no_token0_032.png)
*For 32 experts, distribution approaches power law and stays the same for larger expert numbers*
![](../data_analysis/results/ernie/edge_length_distributions_directed/edge_length_pmf_no_token0_6_71_008.png)
*Even for only 8 experts edge length distribution for Ernie remains power law*

These results suggest further that Ernie model did not degrade enough to provide us interesting dynamics.
## Full model observations
In general, power law distribution of edge lengths seems to be an interesting finding in context of attention optimization. Additionally, the gamma factor for both models has close values:
![](../data_analysis/results/ernie/edge_length_distributions_directed/edge_length_pmf_no_token0_6_71_064.png)
*Edge length distr for unpruned Ernie*
![](../data_analysis/results/qwen/edge_length_distributions_directed/edge_length_pmf_no_token0_128.png)
*Edge length distr for unpruned Qwen*

The distance distribution on both models show no interesting behaviour. After removing attention sinks, it follows gaussian looking distribution:
![](../data_analysis/results/qwen/distance_distributions_directed/distance_distribution_no_token0_128.png)
*Distance distribution for unpruned Qwen*
![](../data_analysis/results/ernie/distance_distributions_directed/distance_distribution_no_token0_6_71_064.png)
*Distance distribution for unpruned Ernie*