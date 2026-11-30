# Study index

Reports live in `docs/studies/`; preserved measurements live in matching directories under `results/`. Study IDs are stable. `s` identifies the early, unnumbered studies; `e` follows the numbered experiment series. See [result layout and provenance](methods/result-layout.md) before adding a run.

| Study | Report | Artifacts |
| --- | --- | --- |
| s01 · dictionary pursuit and ordering | [historical analysis](archive/results-index-2026-11-27.md) | [results](../results/s01-dictionary-pursuit/) |
| s02 · SeedLM reproduction | [report](studies/s02-seedlm-reproduction.md) | [results](../results/s02-seedlm-reproduction/) |
| s03 · computational codebooks | [historical analysis](archive/results-index-2026-11-27.md#computational-codebook-follow-up) | [results](../results/s03-computational-codebooks/) |
| s04 · generator search | [report](studies/s04-generator-search.md) | [results](../results/s04-generator-search/) |
| s05 · generator evaluation | [report](studies/s05-generator-evaluation.md) | [results](../results/s05-generator-evaluation/) |
| s06 · hardware evaluation | [laptop](studies/s06-laptop-rtx3050.md) · [MI300X](studies/s06-mi300x-3p5.md) | [results](../results/s06-hardware-evaluation/) |
| s07 · Llama-2 reference | [report](studies/s07-llama2-reference.md) | [results](../results/s07-llama2-reference/) |
| e01 · miniature codebook | [report](studies/e01-miniature-codebook.md) | [results](../results/e01-miniature-codebook/) |
| e02 · codebook follow-up | [report](studies/e02-codebook-followup.md) | [results](../results/e02-codebook-followup/) |
| e03 · trellis | [report](studies/e03-trellis.md) | [results](../results/e03-trellis/) |
| e04–07 · reference and optimization | [report](studies/e04-07-reference-optimization.md) | [results](../results/e04-07-reference-optimization/) |
| e08–12 · low-rate training | [report](studies/e08-12-low-rate-training.md) | [results](../results/e08-12-low-rate-training/) |
| e13–18 · activation and landscape | [interim report](studies/e13-18-activation-landscape.md) | [results](../results/e13-18-activation-landscape/) |
| e19–21 · QTIP and training maps | [interim report](studies/e19-21-qtip-training.md) | [results](../results/e19-21-qtip-training/) |
| e22–26 · E-means and ProSparse | [decision report](studies/e22-26-emeans-prosparse.md) | [results](../results/e22-26-emeans-prosparse/) |
| e27–30 · generator synthesis validation | [report](studies/e27-30-generator-synthesis.md) | [results](../results/e27-30-generator-synthesis/) |
| e32 · structure and compressibility | [report](studies/e32-structure-compressibility.md) | [results](../results/e32-structure-compressibility/) |
| e32G–35 · global rate allocation and hardware attribution | [report](studies/e32g-35-global-rate-hardware.md) | [results](../results/e32g-35/) |

## Current research position

The [e32G–35 follow-up](studies/e32g-35-global-rate-hardware.md) finds no qualifying globally amortized codec gain or synthesized-map speed advantage. Locked attention improvements are small; corrected GPU kernels remain slower than the strongest measured dense path despite lower external traffic. The five-seed search pilot supplies no guided-policy benefit. Small Smol map substitution passes its NLL noninferiority check, with full-model/native-pipeline and deployment claims still outside the validated scope.

The [e32 structure study](studies/e32-structure-compressibility.md) does not meet its predeclared criterion for new dependency-structure synthesis. Full down-projection RHT gains have medians of 2.45% on development SmolLM2, 0.68% on held-out SmolLM2 and 0.45% on Llama-2; global-shuffle interactions are negative. A localized attention projection benefits from a known transform, including a small one-layer perplexity improvement against a stronger scale-fitted baseline. This does not establish full-model quantization quality, inference speed or fundamental incompressibility.

The [e27–30 synthesis validation](studies/e27-30-generator-synthesis.md) independently recovered QTIP-quality Gaussian trellis mappings in constant, family and general-program searches, with comparable generator cost in matched GPU kernels. Statistical screening remains unreliable for fine ranking, and fused inference kernels remain slower than dense FP16 multiplication. The earlier [e22–26 screen](studies/e22-26-emeans-prosparse.md) found no useful exact-grouping gain at the tested geometries. The [e19–21](studies/e19-21-qtip-training.md) and [e13–18](studies/e13-18-activation-landscape.md) reports remain interim. See each report for its completed gates and limits. The [dated status snapshot](archive/status-2026-11-27.md) is retained for historical context.

## Methods

- [Provenance and input sampling](methods/provenance.md)
- [Result layout and run manifests](methods/result-layout.md)
- [Reference implementations](methods/reference-methods.md)
- [Llama-2 evaluation](methods/llama2-7b-evaluation.md)
- [Training](methods/training.md)
- [Target geometry](methods/target-geometry.md)
