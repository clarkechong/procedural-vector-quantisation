# Experiments 27–30: validating computational generator synthesis

29 November 2026. Source base `e0bafcd`, with the uncommitted implementation and source hashes recorded in the run manifests. Measurements use the MI300X outside the workspace device sandbox: ROCm PyTorch 2.9.1, Triton 3.5.1, `gfx942`, 304 compute units and approximately 192 GB device memory.

**The synthesizer independently recovered QTIP-quality mappings in all three bounded search settings.** On a fresh 2,048-vector confirmation set, the candidates ranked first on selection data achieved MSE 0.06854 for constant search, 0.06824 for family search, and 0.06835 for general DAG search. Both QTIP references were approximately 0.0688. Compiled execution cost is comparable in the matched GPU kernels. This validates these implementations and bounded searches; it does not prove general search completeness, a novel generator family, or competitive language-model compression.

The experiment also caught and corrected a statistical-screening error and an incorrect optional GPU instruction lowering. Both would have been missed by checking only final MSE from a few candidates.

## Artifacts and executable implementation

The [pilot run](../../results/e27-30-generator-synthesis/mi300x-20261129/) preserves the first 300,000 accepted candidates and the screening failure. The [corrected run](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/) preserves the second 300,000 candidates, independent confirmation, packed payloads, compiled instruction listings, GPU timings and plots. Candidate populations are compressed JSONL; results directories contain measurements rather than executable scripts or handoff documents.

Code:

- [Typed numerical grammar and NumPy oracle](../../experiments/synthesis/computational.py).
- [Frozen benchmark and planted recovery](../../experiments/synthesis/trellis_benchmark.py).
- [Independent search and statistical screening](../../experiments/synthesis/trellis_search.py).
- [Compiled decoder and hardware measurements](../../experiments/hardware/computational_frontier.py).
- [Plotting and frontier analysis](../../experiments/reporting/plot_synthesis_27_30.py).
- [Regression tests](../../tests/test_computational_synthesis.py).

## 27: frozen benchmark and implementation validation

The target is IID standard Gaussian, dimension 256, state width 16, and two new bits per weight. Boundary handling is the existing QTIP two-pass midpoint tail-biting approximation. Every vector stores exactly 512 bits, or 64 bytes. Encoding casts targets to FP16 before FP32 path costs, as in the pinned upstream algorithm; reported MSE is against the original Gaussian FP32 target. There is no per-vector fitted scale, training, or model-dependent transformation.

The 512 bits exclude the single shared program descriptor and its constants. A canonical binary program serialization and a model-wide amortized total bitrate are not claimed here.

Information extraction **E** remains fixed to QTIP's overlapping windows. Search changes only numerical transformation **F**. The existing [batched encoder](../../experiments/reference/qtip/batched_trellis.py) gained an optional mapping per batch row; its transition, overlap and traceback rules are unchanged. Rowwise paths were checked against the independent CPU implementation.

The reference source is [QTIP `bitshift.py` at `e90c668`](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py). Decoder functions are extracted directly from that source, rather than imported through its CUDA extension.

| Reference, same 256 vectors and historical seed 20261127 | Reproduced MSE |
| --- | ---: |
| QTIP 1MAD, upstream scale | 0.068868685 |
| QTIP 3INST, one shared RMS normalization | 0.068790211 |
| QTIP 3INST, raw upstream output | 0.074772157 |
| Random Gaussian state map, one fixed draw | 0.068353761 |
| Multiplier-120, fixed RMS scaling | 0.104364149 |

The earlier 0.06879 3INST result used global RMS normalization. Its unnormalized all-state RMS is **1.2437109245**. This distinction is explicit in both the benchmark and compiled program; exact raw upstream parity is checked before appending normalization. The random Gaussian map stores a table and is a quality control, not a deployable lookup-free candidate. The proposed scalar Lloyd–Max and QuIP# figures are contextual values from the request; those codecs were not re-evaluated here.

The new typed IR supports wrapping 32-bit arithmetic and MAD; Boolean operations; masked shifts, rotation and bit extraction; popcount, byte and halfword reductions; unsigned and signed numerical conversion; FP16 field reinterpretation and horizontal FP16 addition; and FP32 arithmetic. FP16 addition rounds to binary16 before conversion to FP32. Programs distinguish packed halves, integers and floats, rejecting invalid types and forward references. Shared literal constants are part of the decoder program. A logical reduction is not counted as one compiled GPU instruction.

All validation gates passed:

| Check | Outcome |
| --- | --- |
| Raw 1MAD IR versus pinned upstream | Exact FP32 equality at all 65,536 states |
| Raw 3INST IR versus pinned upstream | Exact FP32 equality at all 65,536 states |
| Planted arithmetic | Equivalent mapping recovered; exhaustive state verification |
| Planted shift/Boolean program | Equivalent mapping recovered; exhaustive state verification |
| Planted multiplier-120 | Equivalent mapping recovered; exhaustive state verification |
| Known references inserted among 16 other candidates | Ranked first and second on selection vectors |
| Reference encoder versus independent CPU | All 10 checked paths matched exactly |
| Serialized candidate payloads | All 12 confirmation maps, eight vectors each, round-trip at 64 bytes/vector |

Planted recovery uses template enumeration and example-derived literal fitting, with 3 arithmetic templates, 96 shift/Boolean templates and 256 byte multipliers. This establishes recovery in those specified classes, rather than recovery of arbitrary DAGs from examples. Distribution-driven independent discovery is tested separately below.

## 28: independent discovery

Each level accepts 100,000 candidates, with its own random seed. These counts describe syntax candidates, not guaranteed distinct output functions. The first half is random generation; the second half uses 80% mutation from a 256-candidate statistical elite and 20% fresh random generation. Mutation changes integer literals and, outside constant-only search, compatible opcodes. General programs also enter through fresh typed DAG generation and dead-code pruning. This is bounded stochastic search, not exhaustive enumeration.

- **28A:** `ByteSum(a*s+b)`, wrapping at 32 bits, followed by fixed analytical centering and scaling. Both uint32 constants are unknown. QTIP's multiplier and offset are not supplied to this search.
- **28B:** A catalogue of LCG, xorshift, multiplicative, polynomial, reduction, Boolean, hybrid and FP16-field families. The FP16 family includes multiply/mask/XOR/half-add templates, so this level uses structural prior knowledge. It does not establish discovery without templates.
- **28C:** Typed DAGs grown directly from the instruction grammar, with 2–9 initial instructions before pruning and shared normalization. No mixer/reduction family template or QTIP program is inserted.

The independent populations do not receive QTIP reference programs or their published multiplier, offset and FP mask constants. The FP16 template generates masks from field widths and can naturally generate an exponent layout also used by QTIP. References are introduced only in isolated validation and post-selection comparison. Families and DAGs receive one shared mean and inverse standard deviation from fixed 4,096-state probes; this calibration sees no Gaussian target vectors. Constants are literal decoder operations, rather than an implicit free normalization at evaluation time.

The corrected selection funnel retains 1,000 candidates using a mixture of 500 statistical-model choices, 250 additional heuristic choices and 250 uniform exploration choices. Another 128 uniformly sampled rejected candidates are audited. All 1,128 receive eight 64-dimensional short evaluations. The best 100 short candidates and every audited reject receive 64 full-length selection vectors. Three finalists per level are fixed before fresh confirmation. Short, selection, reference and confirmation random seeds are separate.

### Fresh confirmation: corrected run

Confirmation seed **270284** was chosen after observing the pilot's different confirmation set. The screening repair was based on its diagnosed feature-scaling failure, not on new confirmation results. All nine finalists and all comparison maps are reported. The table uses the candidate ranked first on selection data, without choosing the best confirmation result.

| Representation | MSE | Normal 95% CI half-width | Paired MSE difference from 1MAD |
| --- | ---: | ---: | ---: |
| 28A: unknown constants | 0.06853698 | 0.00027175 | −0.00024911 |
| 28B: family search | 0.06824017 | 0.00026598 | −0.00054592 |
| 28C: general DAG search | 0.06835449 | 0.00027809 | −0.00043161 |
| QTIP 1MAD | 0.06878609 | 0.00028638 | 0 |
| QTIP 3INST, normalized | 0.06882944 | 0.00028128 | +0.00004335 |
| Multiplier-120 | 0.10396958 | 0.00068873 | +0.03518349 |

All nine independently discovered finalists have an upper 95% MSE confidence bound below **0.070**. Confidence intervals quantify Gaussian-vector sampling for these fixed programs, not variability over repeated search seeds. The pilot also passed all three quality gates on its separate 2,048-vector confirmation set, but its biased shortlist made rejection auditing essential.

The corrected 28A selection winner uses `a=3524752967`, `b=3694995333`. Full programs, including exact shared FP32 calibration literals, are in [confirmation/programs.json](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/confirmation/programs.json).

The 28C winner is instructive: subtract a constant, multiply, sum bytes, reinterpret that small integer as an FP16 subnormal, then apply scalar operations. For byte sums at most 1020, the reinterpretation is just a scaled numerical conversion. Its integer prefix is equivalent to `382949769*s+1365016844` modulo 2^32. An [all-state affine fit](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis/general-program-family.json) to the resulting byte sum has maximum residual 0.000000409. Thus this is independent rediscovery of a byte-reduction family, rather than evidence of a fundamentally new mixer. The low bits of multiplier-120 yield only 32 output values and ignore 11 of the 16 state bits; its poor result is consistent with this reduced effective state space.

![Fresh confirmation quality](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis/quality.png)

## 29: screening predicts broad quality, not the best constants

The screen measures Gaussian marginal distance, moments, cardinality, reachable transition and sibling correlations, branch coverage, and influence of every state bit. The regression predicts log MSE from log-transformed features. It is fitted on 384 random programs and evaluated on 128 unseen programs, each scored using the full trellis on 16 selection vectors.

The pilot trained only on normalized outputs. Its variance-error feature was almost constant; dividing by an approximately zero feature scale amplified small differences in raw constant-search maps. This created extreme predictions and selected poor constants. In the pilot's 28A full evaluations, **none** of the statistically retained candidates met 0.070, while **78/128 random rejects** did. Saving rejected candidates prevented a false conclusion that independent constant search had failed.

The correction adds raw byte-MAD candidates to calibration, floors feature scales at 0.05, clips standardized features to ±8, and uses the mixed shortlist above. A regression test covers the near-constant-feature failure. On the corrected unseen-program partition, broad-quality Spearman correlation is **0.689**; the hand-built heuristic is **0.706**. Retaining only the model's best decile recalls **4/12** members of the measured best decile. It rejects 53/61 programs under 0.070 in that partition; because only 12 programs are retained, even perfect ranking could not retain all 61 good programs. These measurements do not justify a high-recall screening claim.

| Corrected search | Full-scored shortlist candidates under 0.070 | Random rejected candidates under 0.070 | Short/full rank correlation |
| --- | ---: | ---: | ---: |
| 28A | 73 | 80/128 | 0.410 |
| 28B | 86 | 64/128 | 0.641 |
| 28C | 83 | 0/128 | 0.914 |

The rejected-good fractions estimate quality among uniformly sampled rejected programs, not the overall false-negative rate of the entire population. In particular, the corrected proxy has essentially no ranking information within the evaluated narrow constant family. Screening is useful for rejecting bad general programs and enriching the broader family search. It is not an adequate substitute for trellis scoring or exploration when optimizing already competitive constants.

Statistical map generation and screening run on CPU NumPy at approximately 700–1,100 accepted candidates/s. Short, full, confirmation and hardware-rounding trellis evaluations use the batched GPU encoder. This is not a claim that the statistical stage saturates the GPU.

![Screening reliability](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis/screening.png)

## 30: measured hardware cost

Every preselected finalist and both competitive QTIP references is compiled for the same architecture and evaluated with the same circular 2-bpw payload extraction. Saved assembly and compiler metadata provide static instruction counts, VGPR usage and spills. A dependent state-to-map-to-state chain measures effective full-program latency, including its loop; it does not isolate the intrinsic latency of every ISA instruction. Standalone decoder timings are largely bandwidth-limited.

The strict lowering is checked for exact FP32 equality over every state. Optional optimization replaces constant division with multiplication by a pre-rounded reciprocal and lowers byte sum with AMD `v_dot4_u32_u8`. An immediate dot-result-to-float consumer initially failed parity on this stack; explicit `s_nop 3` separation fixes it and is included in measured cost. This is checked by an exhaustive GPU regression. Instruction syntax follows the [official gfx942 assembler reference](https://rocm.docs.amd.com/projects/llvm-project/en/latest/reference/AMDGPU/AMDGPUAsmGFX940.html).

Fused kernels decode FP16 weights and perform FP16 matrix multiplication with FP32 accumulation. They use synthetic random circular payloads, a 4096×4096 weight matrix, and activation batches 1, 4, 16 and 64. Each map receives the same four-configuration launch search. Timings use GPU events, cache flushing, a 25 ms warmup and 100 ms repetition budget. Numerical results are checked against independent packed decoding and FP32 multiplication of the same FP16 operands. Actual compiled-map distortion is measured separately to account for reciprocal and FP16 rounding.

All **19 compiled lowering variants** retain the quality threshold after FP16 weight conversion and re-encoding on the same confirmation vectors. The largest MSE change from the numerical IR result is **0.00000169**. [Compiled quality measurements](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/hardware/compiled-quality.json) and [raw timing measurements](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/hardware/measurements.csv) preserve both objectives.

| Preselected map, fastest measured lowering | Batch 1 ms | Batch 4 ms | Batch 16 ms | Batch 64 ms |
| --- | ---: | ---: | ---: | ---: |
| 28A rank 1 | 0.14168 | 0.14048 | 0.14012 | 0.24724 |
| 28B rank 1 | 0.14633 | 0.14870 | 0.14870 | 0.25137 |
| 28C rank 1 | 0.14253 | 0.14116 | 0.14096 | 0.24768 |
| QTIP 1MAD | 0.14192 | 0.14056 | 0.14040 | 0.24732 |
| QTIP 3INST, normalized | 0.14517 | 0.14830 | 0.14850 | 0.24941 |

These are comparable costs under the same lowering and tuning budget. Sub-percent timing differences should not be treated as a robust speedup. The fused kernels report 52–56 VGPRs at batches up to 16 and 128–136 at batch 64; no spills were reported. Optimized 1MAD and the discovered constant map each use 12 static vector instructions in the standalone decode kernel, including addressing, with approximately 25 ns effective dependent-chain latency. The normalized 3INST reference uses 12 such vector instructions and approximately 19 ns. Counts are not logical operations per generated weight.

![Measured hardware frontier](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis/hardware-frontier.png)

The figure plots sample mean MSE and the fastest measured lowering of each fixed finalist. Pareto membership uses measured point estimates; it does not imply statistical separation of nearby points. All variants and mean-based frontier membership are retained in [frontier.json](../../results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis/frontier.json).

Under these point estimates, the frontier contains constant-search and FP16-family candidates. The general-DAG finalists do not add a frontier point. Their success establishes rediscovery through a less constrained search, not an additional quality/cost advantage.

**This is a preliminary hardware frontier, not a fast inference implementation.** Dense FP16 multiplication took about 0.039 ms at batch 1 and 0.018–0.025 ms at the other batches. The present fused kernels are substantially slower despite using a quarter as many weight bytes as FP16. Native kernel engineering, larger hardware-guided search, and end-to-end model throughput remain future work. The current evidence supports comparable *generator cost* to matched QTIP programs, rather than an architecture-optimal decoder or a deployable inference speed advantage.

## Reproduction and scope

Run from the repository root with ROCm devices exposed. Clone QTIP to `/tmp/qtip-official` and check out the pinned commit above first. The corrected run copied the reference-validation artifacts from the pilot; rerunning the first command creates them directly.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m experiments.synthesis.trellis_benchmark --out results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/validation --batch 128
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m experiments.synthesis.trellis_search --out results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen --candidates 100000 --batch 128 --holdout-seed 270284
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m experiments.hardware.computational_frontier --run results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen
MPLCONFIGDIR=/tmp/matplotlib-e27-30 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.reporting.plot_synthesis_27_30 --run results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen --out results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/analysis
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 QTIP_SOURCE=/tmp/qtip-official .venv/bin/python -m unittest discover -s tests
```

Use a new output directory for a new search seed or budget. Existing completed populations and selection files are resumed, not silently replaced. `--legacy-screening` reproduces the pilot's screening policy. The completed run's hardware rounding check was added with `--quality-only`, which preserves existing timings.

No further LLM fine-tuning, activation clustering, surrogate gradients or alternative-optima experiments were performed. The validated result is that a bounded synthesizer can rediscover competitive computed trellis representations. Its statistical ranking and its fused kernel throughput both need improvement before broader efficiency claims.

Validation: the GPU-enabled repository suite ran **61 tests, with 60 passing and one unrelated SmoothQuant parity test skipped** because its pinned source checkout is absent. It includes the exhaustive compiled-decoder regression and rowwise encoder parity. `git diff --check`, artifact checksums and the new report's local links were also checked. Changes remain uncommitted.
