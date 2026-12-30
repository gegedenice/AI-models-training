# Residual-stream dynamics in Monad and SmolLM2-135M

**Teacher-forced pilot • 6 inputs • 2 positions • 2 pretrained checkpoints • 4 random controls**

An embedding perturbation grew in absolute size while shrinking as a fraction of the residual in both pretrained models. At a requested relative size of 0.001, all 360 pretrained probes across injection depths and directions retained the same top prediction. Absolute expansion alone was a poor indicator of a changed decision here. These observations establish neither deterministic chaos nor the safety of any inference shortcut.

## Scope and provenance

The [source branch](https://github.com/gegedenice/AI-models-training/tree/adbcbd868e9be4464829fbfbe1c146fe2f4328f6/inference-acceleration) was `experiences-acceleration-inference`, commit `adbcbd868e9be4464829fbfbe1c146fe2f4328f6`. The branch overview records eleven earlier approaches and reports fidelity losses. The paired `deux-horloges` pipeline and `bypass-stations` scripts use Llama residual blocks, float32 and a shared WikiText check in addition to SYNTH or Cosmopedia. This pilot reuses the named base models and common evaluation corpus. The prior scripts do not pin these Hub revisions, so exact identity with historical weights is unverified. No model changes, training, generation or acceleration trials were performed.

| Checkpoint and pinned revision | Parameters | Blocks | Width / MLP | Q / KV heads | Context | Vocabulary | RoPE base |
|---|---:|---:|---:|---:|---:|---:|---:|
| [PleIAs/Monad](https://huggingface.co/PleIAs/Monad/tree/d8fce6b01ee5c5575bf00a74f6e6463ab5796112) | 56,656,128 | 64 | 256 / 768 | 4 / 4 | 2048 | 8192 | 10000 |
| [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 134,515,008 | 30 | 576 / 1536 | 9 / 3 | 8192 | 49152 | 100000 |

Both are LlamaForCausalLM with 64-dimensional heads, tied embeddings, pre-RMSNorm (epsilon 1e-5), bias-free attention and gated SiLU MLPs. The included JSON files give the full source configs. Each control was freshly initialized by Transformers from the corresponding config with seed 71 or 97, including initializer standard deviations 0.02 and 1/24 respectively. Controls test the combination of architecture and initialization. They cannot isolate the effect of any one architectural parameter.

**Execution.** The attached desktop lacked a Cloud shell. The approved Hugging Face cpu-basic sandbox ran Python 3.12.16 on Linux 6.12.113-138.209.amzn2023.x86_64, glibc 2.41, Intel Xeon Platinum 8375C, two CPU threads, Torch 2.7.1+cpu and Transformers 4.53.3. See [runtime lock](raw/packages.txt). Checkpoint configs declare bfloat16. Computation used float32 weights, activations and autodiff, eager causal attention, eval mode, no dropout, no KV cache and deterministic algorithms. Distances, directions for injection, log-softmax and geometry used float64 arithmetic on float32 observations. Probe arrays were archived in float32 after measurement. Exported ratios use those archived values. CSV export and plotting ran separately on Windows with Python 3.12.12.

**Inputs.** IDs 0–3 are two hand-written pairs about cats and trains in [pilot.json](pilot.json). IDs 4–5 are the first two stripped rows longer than 300 characters from the pinned [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Only the first 11 token IDs per text are retained, without added specials. Positions 5 and 9 (zero-based) predict tokens 6 and 10. Causal masking prevents future-token leakage. Token boundaries and observed words differ across models. There is no chat template, long-context coverage or representative benchmark sampling.

## 1 · Perturbation propagation

Depth 0 denotes the embedding output. Depth L denotes the last block output before terminal RMSNorm. Inject once at depth 0, L/2 or L−4 into one token. All token IDs are fixed. Recompute the suffix of blocks and measure at that same position. Autoregressive rollouts would mix state effects with changed subsequent inputs and remain untested.

At residual x, add ε‖x‖v for six powers of ten from 1e−6 to 0.1. Directions are the positive unit activation, normalized Gaussian draws (17, 43), and their normalized projections onto the orthogonal complement. Each seed reuses the same Gaussian array across depths, positions and magnitudes within a model. The aligned direction occurs once. This gives 180 probes per model instance per magnitude.

For clean xᵢ and perturbed yᵢ, record dᵢ = ‖yᵢ−xᵢ‖₂, rᵢ = dᵢ/‖xᵢ‖₂ and half the squared distance between unit vectors (cosine distance). Gains divide dᵢ or rᵢ by its **realized** value at injection. The model's own norm and output head yield KL(clean ‖ perturbed) in nats, top-1 equality and the fraction shared between the two top-five token sets.

![Gain profiles](results/gain.png)

*Embedding injection, isotropic ε = 0.001. Curves are medians, bands are interquartile ranges across 24 probes per condition. Vertical axes are logarithmic. Each random initialization is shown separately.*

| Pretrained model | Absolute gain, median [IQR] | Relative gain, median [IQR] | Absolute gain in random controls, medians | Position 5 / 9 absolute medians |
|---|---:|---:|---:|---:|
| Monad | 20.89 [10.63, 29.28] | 0.121 [0.061, 0.185] | 2.78 / 2.80 | 26.11 / 15.23 |
| SmolLM2 | 61.46 [20.88, 85.08] | 0.189 [0.060, 0.238] | 275.93 / 297.59 | 20.64 / 80.05 |

Resampling whole inputs 5,000 times with replacement (seed 128, keeping positions and seeds together) gave central 95% bootstrap ranges of 14.63–28.28 and 35.43–84.90 for absolute medians, and 0.084–0.206 and 0.100–0.241 for relative medians. These describe sensitivity to the six selected inputs. Topic pairs and potentially neighboring corpus rows further limit independence. They cannot establish population coverage.

At the same magnitude, aligned / orthogonal absolute medians were 4.89 / 20.94 for Monad and 48.56 / 61.74 for SmolLM2. Isotropic and orthogonal responses were similar. Random controls changed the ordering of trained versus untrained gain across architectures. Relative medians for the two controls were 0.067 / 0.070 and 1.68 / 1.74 respectively.

![Precision and output sensitivity](results/precision.png)

*Top panels use embedding injections. Shading flags the two smallest magnitudes. Lower panels pool directions at each injection depth. The sharp increase in apparent gain at the smallest scale warns against interpreting it as an infinitesimal limit.*

| Model | ε | Median KL across starts and directions | Top-1 agreement | Mean top-5 overlap |
|---|---:|---:|---:|---:|
| Monad | 0.001 | 8.49e−7 | 100% | 99.33% |
| Monad | 0.01 | 8.69e−5 | 97.78% | 98.22% |
| Monad | 0.1 | 7.67e−3 | 84.44% | 90.00% |
| SmolLM2 | 0.001 | 4.51e−7 | 100% | 100% |
| SmolLM2 | 0.01 | 4.48e−5 | 100% | 99.22% |
| SmolLM2 | 0.1 | 4.74e−3 | 97.78% | 91.89% |

At 0.1, embedding injections preserved every top-1 result. Middle / late agreement was 78.3% / 75.0% in Monad and 93.3% / 100% in SmolLM2. Equal relative injections at different depths have different absolute sizes. These comparisons do not isolate depth as a causal factor.

**Numerical checks.** All six native forward repeats matched bitwise. Replayed block logits had zero maximum absolute error against native logits. Two clean rows per probe batch matched at every measured depth. No injected norm vanished. Maximum fractional magnitude error was 2.93% at 1e−6, 0.262% at 1e−5 and 0.00186% at 0.001. Early isotropic gain at 1e−6 rose to 94.68 and 224.11, versus 21.00 and 61.78 at 1e−4. Rounding throughout the forward pass can dominate a small difference even with exact repeats. We chose 0.001 as a descriptive reference after inspecting scale dependence. No float64 model replay was performed.

## 2 · Finite-depth stability

For injection at a and observation at i > a, the directional rate is log(dᵢ/dₐ)/(i−a) in natural units per block. The one-step increment is log(dᵢ/dᵢ₋₁). They describe propagation through different learned maps over finite depth. They are not asymptotic Lyapunov exponents of a recurrent system.

| Model | Start | Median final gain | Median relative gain | Median rate | Absolute contractions / 24 |
|---|---:|---:|---:|---:|---:|
| Monad | 0 | 20.89 | 0.121 | 0.0475 | 0 |
| Monad | 32 | 1.53 | 0.423 | 0.0132 | 3 |
| Monad | 60 | 1.25 | 0.862 | 0.0548 | 0 |
| SmolLM2 | 0 | 61.46 | 0.189 | 0.1373 | 0 |
| SmolLM2 | 15 | 2.65 | 0.503 | 0.0650 | 0 |
| SmolLM2 | 26 | 1.71 | 1.006 | 0.1341 | 0 |

For these isotropic 0.001 perturbations injected at depth zero, **30.7% of Monad and 23.2% of SmolLM2 block transitions contracted** in absolute distance. A positive cumulative rate concealed substantial local reversals. These are directional samples, with no bound on the most contractive singular direction.

For input 0 position 9, we fixed preceding states at each start and applied six power updates v ← JᵀJv/‖JᵀJv‖ for one- and four-block maps. The Jacobian maps only the sampled token to itself. Torch JVP and VJP avoid dense Jacobians. Both starts of the iteration use independent Gaussian seeds. The saved right vector and unit output direction follow the last update.

| Pretrained map | Estimated gain for seeds 17 / 43 | Last logged relative residuals |
|---|---:|---:|
| Monad 0→4 | 52.72 / 46.69 | 0.056 / 0.135 |
| Monad 60→64 | 5.27 / 5.27 | 0.0024 / 0.0012 |
| SmolLM2 0→1 | 179.23 / 179.23 | 0.0005 / 0.0011 |
| SmolLM2 26→30 | 8.75 / 7.94 | 0.083 / 0.023 |

Residuals ‖JᵀJv−‖Jv‖²v‖/‖JᵀJv‖ refer to the iterate just before the last update. Across all six instances the largest was 0.242 at that step. Central differences with step 0.003‖x‖ agreed with the final JVP to within 0.60% in relative L2. This checks differentiation along the returned vector. Several runs still showed appreciable residuals or seed disagreement, so these observed gains are lower estimates of the operator norm. A unique dominant direction is unresolved.

## 3 · Trajectories and next-token difficulty

Each path has L+1 raw residual observations. Length sums Euclidean steps. Discrete curvature is summarized by the mean turning angle between consecutive increments in radians. Effective rank is the participation ratio (Σλ)²/Σλ² of the depth-centered path covariance spectrum. Prediction difficulty is the clean negative log probability of the observed next token in nats. The following medians cover 12 token paths per checkpoint.

| Model | Length | Mean turn | Effective rank | NLL | Spearman ρ with NLL for length / turn / rank |
|---|---:|---:|---:|---:|---:|
| Monad | 3743.7 | 1.480 | 2.33 | 4.63 | 0.31 / 0.08 / 0.46 |
| SmolLM2 | 2645.8 | 1.509 | 1.93 | 5.08 | 0.15 / −0.27 / 0.29 |

Length depends on model scale and block count. The difficulty associations are exploratory, with two dependent positions per text. Turning-angle correlations even differ in sign. There is too little evidence for a reliable difficulty predictor.

![Trajectory projections and full-space check](results/geometry.png)

*Position 9. PCA is fit separately per model and position on all six paths pooled across depth. Four authored paths are shown, with final points marked. Below, thin curves give original-space pair distances and thick curves give group means. Projection axes are local to each fit.*

Across both positions the two related pairs versus four cross-topic pairs averaged 0.309 versus 0.285 final cosine distance for Monad and 0.119 versus 0.433 for SmolLM2. Excluding shared token IDs leaves only two related SmolLM2 observations, mean 0.180. Word identity, position, syntax and topic remain confounded. Monad gives no related-pair advantage. In both models angular distance fell on average while raw distance grew. For example, unrelated Monad inputs moved from mean L2 6.59 to 584.17 while cosine distance fell from 0.938 to 0.285. This is metric-dependent alignment. There is no evidence here for an attractor.

## Cost and review boundary

Measured wall times from frozen-model evaluation through archive creation were 6.16, 5.74 and 5.73 seconds for Monad and 11.00, 10.48 and 10.49 seconds for SmolLM2 (trained, 71, 97). Total about 50 seconds, excluding sandbox startup, dependencies, downloads, loading, initialization and local analysis. These are short, batched ten-token probes. Longer contexts increase attention cost and memory, so linear scaling with sequence length would be misleading.

The pilot supports measuring absolute gain, relative gain and output change together. Before extending the work, review the numerical floor, spectral stopping rule and choice of token-matched text pairs. No compression or architecture intervention was attempted.

## Reproduce

Use Python 3.12 in this directory with access to the three pinned public Hub repositories. For analysis of the shipped captures alone, skip the model run. Re-execution writes to the same raw and results directories, so use a separate copy for replication.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py
python export.py
python analysis.py
python sensitivity.py
```

[run.py](run.py) computes the probe batches and path summaries. [stability.py](stability.py) implements the matrix-free iteration. The supplied probe archives were cast to float32 for transfer, a step now included directly in the writer. Raw trajectory vectors were held in memory during the run. The archive retains derived geometry, PCA coordinates and spectral vectors, so new analyses requiring every original hidden coordinate require replay. The native implementation and terminal normalization are used throughout.

The six gzip CSV files in `results/` can be read directly with pandas. Join probes by model, init, input, position, start, direction, seed and epsilon. Init is trained or a random seed. Direction seed 0 labels the deterministic aligned probe.

| Table | Rows | Interpretation |
|---|---:|---|
| depth | 167,400 | Distances, norms, gains and rates per depth. Rates undefined at injection |
| outputs | 6,480 | Realized relative size, KL, top-1 and top-five fraction |
| trajectory | 3,456 | Step ending at depth, turn at depth, PCs and repeated path descriptors. Endpoint turns undefined |
| pairs | 8,640 | Full-space pair metrics. The wiki label covers any pair involving a corpus row |
| spectral | 432 | Per-iteration diagnostics with final gain and FD error repeated |
| directions | 29,952 | Right and left coordinates for the final power update |

The JSON checks contain token IDs, configs, timings and native errors. Scripts check completeness, finite measurements and agreement bounds. Repeated rows, layers and random directions are not independent samples.

