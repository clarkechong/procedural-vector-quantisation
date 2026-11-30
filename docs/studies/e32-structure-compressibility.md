# e32: structure and compressibility

29 November 2026. **Complete. The primary operational criterion does not pass.** All frozen regional, synthetic, functional and full-projection measurements are complete; all 49,103 archived streams pass independent byte-only decoding. Changes are uncommitted.

The experiment separates statistical structure, operational compression at a complete byte budget, and efficient reconstruction. The last item is not established by weight error or by this experiment's faster offline encoder.

## Executive verdict

The frozen regional panel shows modest DCT/RHT gains on original down projections, larger gains after global shuffling, and little gain on matched Gaussian controls. Complete projections confirm that pattern. Median RHT improvement is **2.45%** on development SmolLM2, **0.68%** on held-out SmolLM2, and **0.45%** on Llama-2; neither transform reaches the required 10%. Both confirmation cohorts contain negative layers. Every complete down-projection global-shuffle interaction is negative. This does not support a new dependency-sharing structure. It is consistent with the codecs responding to marginal distributions and local scale layout.

There is a localized positive result on the complete SmolLM2 layer-0 attention output projection. With the original scale search, RHT reduces weight NMSE by 11.98%. A development-only robustness audit strengthens the local baseline with 17 scale choices and reduces that advantage to **10.11%**. The corresponding one-layer perplexity comparison is **21.21 for the stronger local baseline versus 21.07 for RHT**, with **20.84 dense**. This is not a full-model 2-bit evaluation or a native QTIP comparison.

The predeclared primary test is FFN **down projections**, at **2.10 total bpw**, with at least 10% median paired relative NMSE improvement, a positive relevant-shuffle interaction, and consistent direction across development layers, held-out SmolLM2 layers and Llama-2. Paired rates must differ by at most 0.02 bpw. The attention observation does not substitute for that test. [Frozen configuration](../../results/e32-structure-compressibility/mi300x-20261129/frozen-manifest.json), [execution settings](../../results/e32-structure-compressibility/mi300x-20261129/execution-amendment-before-pilot.json), and [confirmation freeze](../../results/e32-structure-compressibility/mi300x-20261129/confirmation-plan.json) record the contract and amendments.

| Family | H1: statistical observation | H2: charged operational evidence | H3: efficient reconstruction |
| --- | --- | --- | --- |
| Local distribution and scale | Original/shuffled gains differ; wider scale fitting strengthens the local baseline | Strong frozen local maps remain competitive; all scales/programs charged | Not measured |
| Fixed DCT/RHT | Changes accessibility and local statistics; does not remove information | Localized attention improvement; small, inconsistent down-projection gains | Byte decoding verified; inference efficiency not measured |
| Low rank | Down-region top-16 energy is 25–38% for SmolLM2 and about 24% for Llama-2 | Charged rank/residual sweeps give no qualifying regional result; exact planted rank-2 control succeeds | Full-projection low-rank confirmation not run |
| Fitted covariance/KLT | Finite-region spectra are descriptive; covariance does not capture every dependency | No qualifying regional result; correlated planted sources show a strong known-codec gain | Full-projection KLT confirmation not run |
| Causal prediction | Held-out neighboring-value linear gains on down regions are approximately zero | No qualifying regional result; copied-tile positive controls succeed | Reset/access restrictions retained; full-projection confirmation not run |
| Higher-order/shared latent state | GF(16) fixture has dependence despite pairwise independence | Exact charged synthetic oracle succeeds; no equivalent real-weight relation established | New dependency synthesis not launched |

These are bounded observations and codec tests. Statistical dependence alone does not establish a useful rate improvement, and neither establishes an inference-speed improvement.

## Inputs, coordinates and split units

The original checkpoints were read locally, without downloading another model. SmolLM2-135M is revision `d6a5589c239236d22370e2126bbe23d4843c47d9`; Llama-2-7B is revision `01c7f73d771dfac7d292323805ebc428287df4f9`. The manifest records checkpoint-shard hashes, individual tensor hashes, actual shapes, source dtypes and sampling coordinates. The source base is repository revision `e0bafcd3efb654a215090113ed42cc38144e8ada` plus the uncommitted experiment code; final source fingerprints identify that code.

| Projection | SmolLM2 observed shape | Llama-2 observed shape |
| --- | --- | --- |
| q / o | 576 × 576 | 4096 × 4096 |
| k / v | 192 × 576 | 4096 × 4096 |
| gate / up | 1536 × 576 | 11008 × 4096 |
| down | 576 × 1536 | 4096 × 11008 |

All matrices retain native `[output row, input column]` orientation. The 21 development matrices are all seven projections at SmolLM2 layers 0, 15 and 29. Confirmation contains all seven projections at SmolLM2 layers 5, 10, 20 and 25, and Llama-2 layers 1, 16 and 30. SmolLM2 layer-11 down projection is a separately labelled, previously exposed stress case. No requested matrix was dropped or replaced.

Each regional test uses the last 128 rows and a centered, 16-aligned 512-column band. Training uses the first 32 rows in the same column band. There are at least 32 guard rows: enough for the longest 64-tile predictor context at this width. The narrow GQA projections were retained. These are contiguous regional samples, not full-matrix compression claims. Previously exposed public checkpoints and text are not described as blind research.

The complete-projection panel was fixed before confirmation: all seven SmolLM2 layer-0 projections; down projections at SmolLM2 layers 15, 29, 5, 10, 20 and 25; and down projections at Llama-2 layers 1, 16 and 30. All complete down projections receive three global-shuffle controls. Other complete projections receive the original source only.

```text
W[r, c]                    output row r, input column c
flat_index = r * columns+c  native C-order flattening
tile = flat_index // 256    256 weights, possibly crossing a native row boundary
j = flat_index % 256
state_j = 16 circular bits starting at bit k*j in the tile's 256*k-bit stream
weight_j = fp16(scale_tile * F(state_j))
```

The primary trellis uses `k=2`: 64 payload bytes and a 2-byte FP16 scale per tile, before headers and any serialized program. DCT/RHT apply a known bilateral transform to 16×16 coordinate cells before flattening and invert it before scoring. These transforms are not the native QTIP global RHT/BlockLDLQ pipeline.

SmolLM2's original BF16 and Llama-2's original FP16 values are preserved exactly in FP32 representation. Regional input artifacts also preserve original 16-bit source representations. Trellis targets are normalized then cast to FP16, with FP32 path costs. Operational reconstructions are FP16; errors and energies are accumulated in FP64 against original source values.

## Verification and power

The verification ladder precedes real-weight scoring. It includes canonical packed bytes, endianness and padding, signed zero, zero and constant sources, FP16 range limits, nonfinite rejection, truncated streams, coordinate inversion, independent nearest-level checks, and exact small open/circular trellises.

| Gate | Observation |
| --- | --- |
| Official QTIP raw maps | Exact all-state parity at pinned commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0` |
| Frozen compiled maps | 12 exhaustive GPU lowering checks; strict FP32 maps match exactly |
| Independent paths | 12 CPU/packed-path checks; four payload rates checked separately |
| Fused offline encoder | 408 small GPU paths, 24 independent CPU paths, large-batch path comparisons; exact reference parity |
| Geometry | 5,964 matrix/source/geometry checks across 71 matrices; maximum relative energy change `8.60e-8`, inverse NMSE `3.24e-14` |
| Functional identity | Exact dense identity logits, maximum difference zero |

The two-pass circular encoder is a heuristic, not an exact tail-biting optimizer. On a fixed 4-state-bit, 8-output counterexample, enumerating all 256 actual circular bitstrings finds an SSE **1.97568 lower** than the two-pass result. A separate fixture attains the exact optimum. Neither result is confused with arbitrary-initial-state open DP.

Fresh Gaussian checks use five independent 256-vector draws, with length 256, 16 state bits, stride 2, and no per-vector fitted scale in this reference check:

| Frozen map | Mean Gaussian MSE |
| --- | ---: |
| QTIP 1MAD | 0.068762 |
| QTIP 3INST, RMS normalized | 0.068815 |
| QTIP 3INST, raw | 0.074473 |
| E28A selection winner | 0.068587 |
| E28B selection winner | 0.068269 |
| E28C selection winner | 0.068381 |

The raw and normalized 3INST maps are kept separate. Optimized compiled lowerings can have small rounding differences; those differences are recorded and are not silently substituted into the numerical operational codec.

Positive controls cover independent heteroscedastic Gaussian weights, AR(1) sources, fixed subspaces, exact int8-factor low-rank matrices and noisy variants, pairwise-independent GF(16) dependencies, and copied tiles with noisy/randomized layouts. Five independent source draws and three shuffle seeds are retained where applicable. Known scale-aware coding improves the heteroscedastic calibration by about 33% at its recorded rates; fitted KLT coding improves the AR(0.9) case by about 64%; the charged low-rank/residual codec nearly eliminates rank-2 error; GF and copy oracles reconstruct exactly; and a fitted causal predictor improves copied-tile distortion by about 28%. These are sensitivity calibrations, with actual rates in the measurements—not a claim that every oracle comparison has matched rates.

Every pair of GF(16) coordinates is independent in the exhaustive 256-pair population, yet eight seed bits reconstruct four values exactly. This explicitly demonstrates why a weak covariance signal cannot establish incompressibility. The generic trained VQ approaches this support but does not always learn it exactly; its charged known-support oracle is reported separately.

Initial failed test tolerances, a read-only normalization failure, and an early scalar assignment implementation are retained under validation attempts/failure logs. Scalar assignments were corrected to use nearest **rounded deployed** levels before real-weight scoring. An independent 401-point scalar scale audit found at most about 0.8% excess over its fixed-final-level grid on the Gaussian probes; it does not certify globally optimal joint table/scale fitting.

## Codecs, controls and complete rates

The pilot evaluated 44 configurations: symmetric zero-inclusive and Gaussian/fitted scalar quantizers, several scale group sizes, all six frozen computational maps, validated trellis strides 1/2/3/4, fixed DCT/RHT, transfer and matrix-adapted 4D/256-entry VQ, trained 16D KLT with integer bit allocation, rank sweeps 1/2/4/8/16/32 with quantized factors and residuals, and causal reset periods 1/4/16/64. Rank-only ablations reuse exactly the serialized factors. Rank zero is an exact baseline identity.

The primary registered trellis scale policy fits per-tile FP16 RMS times one of `0.9, 1.0, 1.1`, selecting original-domain error. This is a bounded scale search. VQ uses two initializations and 15 Lloyd iterations on at most 32,768 vectors, with dead-centroid resampling and reassignment after FP16 table quantization. Region-transfer tables, predictors and KLT are fitted on disjoint training bands. Matrix-adapted factors/tables are separately labelled, with complete costs charged.

Confirmation regions use eight frozen local configurations and one representative from each of five structural families. The full-projection suite uses those eight local configurations and the two development-selected transform codecs. Full-projection low-rank, KLT and causal-predictor confirmation is not run. Negative findings for those families are scoped to the charged regional implementations, not all possible matrix-adapted or nonlocal codecs.

All nine controls receive the same codec suite on regions: global shuffle, independent within-row and within-column shuffle, common row/column permutations, whole-flat-tile reorder, independent signs, moment-matched IID Gaussian, row/column-second-moment Gaussian, and a disjoint-training-region fitted 16D covariance Gaussian. Three fixed seeds are used. Expanded regional masks/inverses are preserved; full global permutations have deterministic NumPy-versioned recipes and hashes of both directions. Signs preserve magnitudes/energy, not the raw signed histogram. Gaussian controls preserve specified statistics in expectation, not exact empirical histograms or full-matrix covariance.

Streams include actual payloads, scales, levels/tables, means, factors/bases, bit allocations, predictor coefficients, stride descriptors, headers and padding. A mixed 1/2-bit residual is a real serialized construction, not interpolation. No target-trained floating array is available to the decoder outside those bytes. Every dictionary, basis and synthesized IR is charged in each self-contained stream; there is no uncharged shared model artifact.

The standalone VQ table costs 2,048 bytes and often excludes that method from a 2.10 cap on a small region. Larger matrices amortize it differently; full matrices are therefore measured rather than extrapolated from regional rates. Supporting 1/3/4-bit payload diagnostics are development-region measurements. A 0.5-bit trellis and 8D/65,536-entry VQ were not run. Full-projection confirmation is focused on the primary rate.

Low-rank residuals are formed against the **decoded quantized factors**, and causal prediction uses **previous rounded reconstructions**. First/reset tiles are fully encoded. Teacher-forced true-neighbor residual energies are explicitly separate uncharged diagnostics. KLT basis/mean/allocation costs are included; fixed transforms have no model-specific basis.

Primary distortion is `SSE / sum(original_weights**2)`, uncentered. Absolute MSE, centered-variance normalization, row distributions, p99/max errors, pooled sums, equal-matrix and equal-type summaries are retained. Comparison uses each source's own denominator. Layer-cluster bootstrap intervals are descriptive with only three/four layers, not population significance; individual weights are not treated as independent replications.

For each structured method, `g(X)=D_local(X)-D_structured(X)` is measured at the same total cap, with a separate rate-match flag. The reported interaction is `g(original)-mean(g(control))`. RHT gains are generally larger after global/within-column shuffles than on original down projections, and near zero for IID/covariance Gaussian controls. This is not evidence of exploiting a new dependency graph. Whole-tile reordering preserves the fixed-codebook baseline's distortion, as required.

![Synthetic achieved rate-distortion points and independent-draw intervals](../../results/e32-structure-compressibility/mi300x-20261129/analysis/synthetic-achieved-points.png)

![Regional down-projection gains across all counterfactuals](../../results/e32-structure-compressibility/mi300x-20261129/analysis/counterfactual-gains.png)

The [paired measurements](../../results/e32-structure-compressibility/mi300x-20261129/analysis/pairs.csv), [shuffle interactions](../../results/e32-structure-compressibility/mi300x-20261129/analysis/interactions.csv), [descriptive interaction intervals](../../results/e32-structure-compressibility/mi300x-20261129/analysis/interaction-summaries.json), and [finite-region diagnostics](../../results/e32-structure-compressibility/mi300x-20261129/analysis/structure-diagnostics.csv) preserve individual outcomes, denominators and rate-match flags. The [spectra plot](../../results/e32-structure-compressibility/mi300x-20261129/analysis/finite-sample-spectra.png) includes same-shaped random controls; its rank statistics are not rate bounds.

## Full-projection and functional results

All original and three-seed global-control full down-projection streams are complete. The [primary decision](../../results/e32-structure-compressibility/mi300x-20261129/analysis/primary-decision.json) is **DOES-NOT-PASS**, with no qualifying family. Positive percentages below mean lower NMSE. Every row's best local baseline is E28B; all comparisons satisfy the 0.02-bpw pairwise-rate requirement.

| Checkpoint / split | Layer | Best local NMSE | RHT improvement | DCT improvement |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 development | 0 | 0.068794 | 0.845% | 0.924% |
| SmolLM2 development | 15 | 0.070730 | 3.253% | 3.263% |
| SmolLM2 development | 29 | 0.070011 | 2.447% | 2.266% |
| SmolLM2 held-out | 5 | 0.068204 | 0.015% | −0.0004% |
| SmolLM2 held-out | 10 | 0.069247 | 1.352% | 1.323% |
| SmolLM2 held-out | 20 | 0.069787 | 2.154% | 2.085% |
| SmolLM2 held-out | 25 | 0.068096 | −0.233% | −0.177% |
| Llama-2 external | 1 | 0.068604 | 0.454% | 0.410% |
| Llama-2 external | 16 | 0.067920 | −0.418% | −0.429% |
| Llama-2 external | 30 | 0.068710 | 0.587% | 0.529% |

| Full down-projection cohort | Matrices | Median RHT improvement | Median DCT improvement |
| --- | ---: | ---: | ---: |
| SmolLM2 development | 3 | 2.447% | 2.266% |
| SmolLM2 held-out | 4 | 0.684% | 0.661% |
| Llama-2 external | 3 | 0.454% | 0.410% |

These medians are well below 10%; both confirmation cohorts also contain negative layers. The full-stream rate difference is about 0.00295 bpw on SmolLM2 and 0.000058 bpw on Llama-2.

| Full down-projection cohort | Mean RHT global-shuffle interaction | Descriptive layer-bootstrap 95% interval |
| --- | ---: | ---: |
| SmolLM2 development | −0.004005 | [−0.007508, −0.002040] |
| SmolLM2 held-out | −0.000948 | [−0.001500, −0.000409] |
| Llama-2 external | −0.000292 | [−0.000410, −0.000145] |

Interactions are absolute NMSE-gain differences, not percentage points. All ten layer-level interactions are negative for each transform; DCT has the same direction. These few-layer intervals are descriptive. The primary gain and interaction conditions both fail, so Experiment 33 dependency-structure synthesis is not launched.

![Achieved rate-distortion points: regional rate diagnostics and complete down projections](../../results/e32-structure-compressibility/mi300x-20261129/analysis/achieved-rate-distortion.png)

![Complete down-projection median and individual-layer range](../../results/e32-structure-compressibility/mi300x-20261129/analysis/full-projection-gains.png)

The original registered SmolLM2 layer-0 output-projection result and the post-freeze development-only robustness check are both retained:

| Comparison | Total bpw | Weight NMSE | Held-out output NMSE | One-layer test perplexity |
| --- | ---: | ---: | ---: | ---: |
| Dense | 16 before model/container metadata | cast reference | reference | 20.8448 |
| Registered best local, raw 3INST | 2.06532 | 0.082305 | 0.101938 | 21.9871 |
| Registered RHT + 1MAD | 2.06518 | 0.072449 | 0.016270 | 21.0615 |
| Wider-fit best local, E28B | 2.07304 | 0.080109 | 0.033786 | 21.2142 |
| Wider-fit RHT + 1MAD | 2.06518 | 0.072011 | 0.015088 | 21.0695 |

The wider audit uses 17 RMS multipliers from 0.5 through 4, including the registered choices, on this development projection only. No tile selects either endpoint. About 40.6% of the stronger local baseline's choices, and 24.3% of RHT's, lie outside the registered 0.9–1.1 range. The original perplexity gap was consequently too generous to the transform. The more conservative result is about **10.1% weight**, **55.3% output** improvement, and **21.21 → 21.07** perplexity. The primary confirmation is not retuned or replaced by this exploratory audit.

Output checks cover 13 complete SmolLM2 projections, with dense inputs from 1,024 calibration and 1,024 disjoint held-out validation tokens. The uncentered `H=X.T@X/n` trace identity is independently checked against direct FP64 output differences, both per row and in aggregate, after inverse weight transforms. Weight covariance diagnostics are distinct from this activation second moment; H is not a task Hessian. These dense-input diagnostics do not model sequential quantization error. The dense identity check matches the already-cast FP16 model, while weight distortion uses original checkpoint values.

The one-layer test uses the same FP16 model, tokenizer, 512-token windows, no BOS insertion, all-valid masks, 4,096 WikiText-2 test tokens and 4,088 scored next-token labels. Other projections stay dense. Text was exposed in earlier work. There is no full-model 2-bit quality or inference-speed claim.

## Runtime, artifacts and reproduction

| Phase | Matrices | Source contexts | Codec evaluations | Wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Development pilot | 21 | 588 | 25,872 | 1,564.45 |
| Frozen confirmation regions | 50 | 1,400 | 18,200 | 1,938.17 |
| Complete projections | 16 | 46 | 460 | 5,344.58 |
| Development rank-only supplement | 21 | 588 | 3,528 | separately logged |

The 48,060 real-weight evaluations plus 1,035 planted-source/control streams and eight wider-scale audit streams produce **49,103 complete streams**. The supplement also retains 2,352 explicitly uncharged teacher-forcing diagnostics. Each phase's matrix count is a panel count; the complete projections overlap the regional panels.

The pilot used 1,587.45 process CPU seconds, below the proposed 4 GPU-hour / 8 CPU-core-hour pilot caps. Region and full-projection jobs overlapped, so their wall times must not be summed as measured occupied GPU time. Offline encoder times are observational, not matched inference benchmarks. The final repository check ran 76 tests in 4.537 seconds: **75 passed, one unrelated SmoothQuant test skipped** because its pinned official source checkout is unavailable. The [test log](../../results/e32-structure-compressibility/mi300x-20261129/verification/repository-tests.log) preserves the run totals.

A bounded batch probe found that batching alone improved the original encoder only modestly. Fusing its unchanged DP steps raised measured throughput from about 1,434 to 14,106 tiles/second at batch 512, with exact paths and byte-identical stored examples. This is **offline encoding**, not faster inference. Strict target rounding, FP32 accumulation, tie-breaking and midpoint closure are preserved; FMA is disabled. A 2-bit payload is nominally one-eighth of FP16 weight bytes before metadata, not one-quarter; physical memory traffic or speed does not follow from that ratio.

The final run preserves stream/row artifacts in verified, lossless ZIP_STORED bundles no larger than 64 MiB: 149 stream bundles and 128 row-array bundles. These are research transport containers, not entropy coding: reported rates use the original extracted codec byte lengths. Logical paths in CSV/JSON are resolved by `experiments.structure.storage.read_stream`; the standalone decoder CLI supports the same paths. A new audited process checks payload and decoded hashes while denying checkpoint/source-array access and excluding encoder modules.

**All 49,103 streams passed** that independent audit after packaging, with both payload and reconstructed-array hashes matching. Peak process RSS was 959,884 KiB (about 0.92 GiB); this includes the Python/SciPy process and is not a GPU inference-memory measurement. The [decoder log](../../results/e32-structure-compressibility/mi300x-20261129/decoder-process.log) and [verification record](../../results/e32-structure-compressibility/mi300x-20261129/decoder-verification.json) retain the evidence. Verification/power gates pass, the primary research criterion does not pass, and the explicitly deferred branches remain NOT RUN.

The [completion record](../../results/e32-structure-compressibility/mi300x-20261129/completion.json) records gates, exact counts, software and source/test fingerprints; the final [manifest](../../results/e32-structure-compressibility/mi300x-20261129/manifest.json) hashes every retained artifact. The original freeze remains separate. [Reproduction commands](../../results/e32-structure-compressibility/mi300x-20261129/reproduction.json) and retained phase logs distinguish equivalent invocations from the manually overlapping execution and its validation attempts.

```sh
# requires local pinned checkpoints and ROCm devices visible to the process
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl-e32 \
  .venv/bin/python -m experiments.structure.run_all \
  --out results/e32-structure-compressibility/replication-run
```

The pinned [QTIP source](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0) must be at `/tmp/qtip-official`; the two checkpoint locations are recorded in the manifest. The entrypoint performs gated fixtures, frozen selection, confirmation, functional checks, analysis, tests, packing, cold decoding and final provenance. It does not commit or push.

Experiment 31's numerical portion is covered; its multi-seed random-versus-guided search-policy study is not run. Experiment 34 hardware attribution, full native QTIP pipeline parity, full-model quantization/QAT, and new dependency-structure synthesis are not part of this primary Experiment 32 execution. The final decision is scoped to the tested families and panels, not a certificate of incompressibility.
