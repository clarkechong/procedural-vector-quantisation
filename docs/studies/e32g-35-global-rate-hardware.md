# Global rate allocation, kernel attribution and map calibration

Run started 29 November 2026; completed 30 November UTC. The bounded execution is complete. Research gates below remain separate from implementation verification. No commit or push was performed.

The completed 32G development pilot does **not** justify global-factor confirmation. Three full SmolLM2 down projections lose to its strengthened fixed-rate local envelope; a full Llama-2 down projection improves weight NMSE by only 1.26% against that comparator, below the 10% continuation criterion. H subsequently measures a still stronger adaptive local point. The large planted positive control improves by 95.57%, so the implementation can exploit a useful globally shared factorization. These observations bound the tested encoders; they do not establish incompressibility or absence of structure.

The immutable [Experiment 32 result](e32-structure-compressibility.md) remains DOES-NOT-PASS. This follow-up uses a separate [artifact directory](../../results/e32g-35/20261129-mi300x/). The [frozen manifest](../../results/e32g-35/20261129-mi300x/frozen-manifest.json) records checkpoint identities, source tensors, panels, rate limits, seeds, tolerances and initial source fingerprints. Phase records preserve source fingerprints at execution, including amendments and failed attempts; the critical hardware versions also have hash-verified source snapshots.

## Scope and verification

The run started from dirty revision `e0bafcd3efb654a215090113ed42cc38144e8ada`. Existing E27–30/E32 work is retained. At freeze, all 4,216 archived E32 artifact hashes, its completion/manifest hashes and the local checkpoint hashes passed verification. Final verification will repeat the artifact check. SmolLM2 revision is `d6a5589c239236d22370e2126bbe23d4843c47d9`; Llama-2 revision is `01c7f73d771dfac7d292323805ebc428287df4f9`. Source tensors use native `[output,input]` order, BF16 and FP16 respectively, promoted to FP32 for scoring; SSE and source energy accumulate in FP64. Deployed reconstructions round to FP16.

The MI300X device is available only outside the workspace sandbox. GPU jobs are serialized, including encoding and timing. The runtime is PyTorch 2.9.1+ROCm 6.4 with Triton 3.5.1 on gfx942. Installed rocprofv3 is 1.4.1 from ROCm 10.1; its compatibility and individual counters require actual collection rather than assumptions from the runtime version.

Actual self-contained stream lengths determine rate. All factors, scales, modes, selected IR, literals, tables and headers are charged. Primary comparisons require both streams at or below 2.10 total bpw and an absolute rate gap at most 0.02 bpw. Supporting gaps are at most `min(0.02, 0.02*cap)`. A qualifying comparison is still approximate rate matching within that tolerance; tiny gains cannot automatically be attributed to structure. No padding is added to manufacture a match. Resident device layouts and diagnostic dense buffers are separate from file bytes.

The scale policy gives every competing local map the same 20 RMS choices: 17 geometric values spanning 0.5–4 plus 0.9, 1 and 1.1. Scales round to their stored format before selection. A denser development audit and endpoint check are in [scale-policy.json](../../results/e32g-35/20261129-mi300x/verification/scale-policy.json). On the fixed scale-audit samples, the expanded policy improves down-projection NMSE by about 0.32% for 1MAD and 0.66% for E28B; attention improvements are about 2.90% and 2.69%. The widened-grid sample has no endpoint winners. This verifies a stronger finite search, not globally optimal scaling.

Mathematical tests cover exact SVD tail identities, quantized-factor bounds, rank-zero byte/weight identity, zero residual, independent two-term multiplication, tiny exhaustive adjacent-mode allocation, fixed-rate fallbacks, zero-energy cases, malformed streams and deterministic charged mixed VQ. The full-size planted `4096×11008` rank-16 plus noise fixture has local scalar NMSE 0.1150197 and charged FP16-factor-plus-residual NMSE 0.0050926, a 95.57% improvement at the same 2.10-bpw cap. Three-seed smaller positive controls improve by at least 57%; IID negatives lose about 25%. A fixed-planted-factor screening audit retains useful known factors. These checks establish power for those planted dependencies, not every possible dependency family.

Portable checks against [pinned QTIP](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0) cover the full small-projection Hadamard/sign algebra, packing and native swizzle, regularized block LDL, and blockwise feedback against an independent recurrence. The feedback test uses a scalar quantizer to isolate that algebra. **The complete native lookup-free sequential encoding pipeline is not validated; CUDA parity is not run on AMD.** The prior released HYB result does not fill that gap. No full-model no-finetuning QTIP reproduction is claimed here.

## 32G: complete-matrix global amortization

The bounded pilot fits global factors at ranks 0, 4, 8, 16, 32, 64, 128 and 256 where feasible, with FP16, symmetric INT8 and INT4 factors and charged per-axis scales. Factor balancing is explicit. Residual encoding uses the remaining actual bytes. Both factors-first and two-step correction-first fits are tested. This is a simple unweighted low-rank comparator inspired by [CALDERA](https://arxiv.org/abs/2405.18886) and [LQ-LoRA](https://arxiv.org/abs/2311.12023), not a reproduction of their activation-weighted methods or a novel decomposition.

The local envelope includes all four fixed computational maps, fitted and symmetric scalar levels, group scales and charged 4D VQ. The deployed allocator chooses between fixed-rate streams and actual adjacent mixed-mode streams; the mixed container has one mode byte per 256 weights. This prototype overhead is charged and can affect conclusions. Assignment is exact within each tested adjacent-rate pair with equal-size increments, not over all encoders, factor tuples or arbitrary rate assignments.

| Full development matrix | Local NMSE | Best tested global NMSE | Local / global total bpw | Relative NMSE gain |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 down 0, 576×1536 | 0.0684900 | 0.0701440 | 2.06647 / 2.07827 | −2.415% |
| SmolLM2 down 15, 576×1536 | 0.0700720 | 0.0715495 | 2.06647 / 2.07827 | −2.108% |
| SmolLM2 down 29, 576×1536 | 0.0693350 | 0.0755414 | 2.06647 / 2.07827 | −8.951% |
| Llama-2 down 1, 4096×11008 | 0.0680186 | 0.0671634 | 2.06258 / 2.07335 | +1.257% |

All four pairs satisfy the frozen 0.02-bpw tolerance. The SmolLM2 median gain is −2.415%. Its best candidates use rank-4 INT4 factors and a mixed residual. Llama's winner uses rank-8 INT4 factors and a fixed 2-bit E28B residual. Its extra 0.01077 bpw is real; the small gain is not an exact equal-rate or dependency-attribution result. Correction-first iterations give 0.0674558 and 0.0674703 NMSE on Llama, failing to beat factors-first.

H later obtains adaptive local Llama NMSE 0.0669974 at 2.099994 bpw, lower than G's best hybrid error. Its gap from the hybrid at 2.07335 bpw is about 0.02664, outside the matching tolerance. These remain distinct achieved points: the 1.26% figure is against G's fixed-rate comparator and cannot be advertised as a gain over the complete adaptive envelope. The final achieved-envelope analysis applies the same actual-rate matching rule to the union of G/H points.

Nine global-shuffle controls, three per Smol layer, plus common row/column permutation, IID and heteroscedastic moment-matched controls were completed. Smol original-minus-shuffled absolute NMSE-gain interactions are positive: 0.0057383, 0.0063807 and 0.0017138, mean 0.0046109. Thus original weights are more favorable to these factors than their shuffled counterparts, while the overall charged codec still loses. This is distinct from the negative transform interactions in original E32. Llama controls and full global confirmation are not run: the original large-matrix gain is below the preregistered shortlist threshold. Its interaction is undefined, not zero.

The large randomized SVD remains approximate: strengthening from 10 to 16 power iterations changes captured energy by 0.5022%, just outside the frozen 0.5% stability tolerance. The achieved codecs are valid points, but there is no claim of optimal rank truncation or proof that a better factor fit cannot help. See [global-pilot.json](../../results/e32g-35/20261129-mi300x/rd/global-pilot.json), the per-matrix SVD records and per-candidate byte ledgers.

During development the first allocator always used a mixed container, even where a fixed-rate stream was cheaper. That optimization defect was corrected before the final decisions; v1 streams, logs and completed records are preserved. The corrected `fixed-or-mixed-v2` implementation also has a zero-stream option. Scale/reference and test-oracle corrections are retained in verification logs. These attempts count against the pilot reservation.

## 32H: actual low- and high-rate allocation

Four caps were evaluated on complete Smol down 0 and complete Llama down 1: 0.60, 1.10, 2.10 and 3.10 total bpw. Local baselines can adapt their rate too. Low-rate streams include real mixed 4D VQ with charged tables, packed indices and modes; a 0.5-bpw payload is not represented as a 0.60-bpw codec by interpolation. No new half-bit V=2 trellis is implemented. The candidate grid uses nearest actual factor costs to five frozen budget fractions and is finite.

The initial H local screen measures E28B, scalar and VQ; 2.10 also reuses the complete G local envelope. A putative 10% gain on both development models must survive the other three computational maps before confirmation. A failure against an already feasible local point cannot become a qualifying gain against a stronger envelope, but an initial screen does not identify the absolute best local codec at every supporting rate.

| Matrix | Cap | Local NMSE / actual bpw | Best H hybrid NMSE / actual bpw | Relative gain |
| --- | ---: | ---: | ---: | ---: |
| Smol down 0 | 0.60 | 0.463505 / 0.599980 | 0.472904 / 0.599953 | −2.028% |
| Smol down 0 | 1.10 | 0.262545 / 1.099989 | 0.264394 / 1.099971 | −0.704% |
| Smol down 0 | 2.10 | 0.067815 / 2.099989 | 0.068345 / 2.099971 | −0.782% |
| Smol down 0 | 3.10 | 0.017640 / 3.066470 | 0.018837 / 3.078270 | −6.785% |
| Llama down 1 | 0.60 | 0.585319 / 0.600000 | 0.587692 / 0.599994 | −0.405% |
| Llama down 1 | 1.10 | 0.261382 / 1.100000 | 0.259108 / 1.084082 | +0.870% |
| Llama down 1 | 2.10 | 0.066997 / 2.099994 | 0.071107 / 2.099997 | −6.134% |
| Llama down 1 | 3.10 | 0.017409 / 3.062579 | 0.021173 / 3.074576 | −21.622% |

All eight best H pairs meet the actual-rate gap criterion. Llama's small 1.10-cap improvement also uses fewer bytes, so it is an achieved Pareto improvement over that measured local point; it is not replicated and is far below the continuation criterion. Smol fails at every cap. Rate confirmation is NOT RUN because no cap has a qualifying gain on both development models.

The shared four-hour G/H reservation includes the interrupted allocator-development attempt. Actual reserved exclusive-process wall time is 14,244.93 seconds, or 3.957 hours; this is conservative occupied-process time, not a measurement of kernel-only busy time. H itself takes 3,960.55 seconds. Three Llama configurations are skipped by conservative admission: rank-64 FP16 and rank-256 FP16 at 3.10, and rank-128 INT4 at 2.10. The branch status is **INCONCLUSIVE** for the complete frozen grid, with negative completed comparisons and no qualifying gain. No partial-region substitution or silent budget extension is used. See [rates.json](../../results/e32g-35/20261129-mi300x/rd/rates.json).

## 32I: attention replication

All 60 method/source pairs completed in 2,272.66 seconds (37.88 minutes), below the one-hour reservation, with no skipped contexts. Full Smol attention output projections 0, 5, 10, 20 and 25, plus q/down controls, use the frozen scale policy. Each Smol output projection also has two global and two within-row shuffled controls. A frozen extension evaluates three complete Llama output projections, originals only. Confirmation uses exposed checkpoints and is a locked re-evaluation, not blind.

| Full original projection | RHT relative weight gain | DCT relative weight gain |
| --- | ---: | ---: |
| Smol o 0, development | +9.958% | +9.577% |
| Smol o 5 | +1.493% | +1.408% |
| Smol o 10 | +2.316% | +2.345% |
| Smol o 20 | +1.408% | +1.481% |
| Smol o 25 | −0.464% | −0.578% |
| Smol q 5, control | +1.042% | +0.919% |
| Smol down 5, control | −0.122% | −0.138% |
| Llama o 1, exploratory | +2.710% | +2.534% |
| Llama o 16, exploratory | −0.949% | −0.908% |
| Llama o 30, exploratory | −0.836% | −0.826% |

The four locked Smol output layers have median gains of 1.451% for RHT and 1.445% for DCT; no new full projection exceeds 10%. Llama median RHT gain is −0.836%. All reported original pairs meet the rate-gap limit. Every Smol original-minus-global-shuffle interaction is negative for both transforms. That control does not establish causal absence of useful structure, but it supplies no positive evidence for an original-layout dependency advantage.

The development outlier is unusual descriptively: Smol o0 kurtosis is 28.01 and weights beyond four global RMS carry 14.62% of its energy, versus kurtosis 3.72–4.47 and outlier-energy fractions 1.49–3.01% in the locked Smol output layers. Llama o1 similarly has kurtosis 26.70, while o16/o30 are about 3.96–3.99. These small-panel associations are not causal explanations. Stored per-row/column RMS, scale histograms, endpoints and sampled native 16D weight covariance are in `rd/projection-statistics/`; activation second moments and direct output checks are evaluated separately in 35. The weight criterion does not justify expanding attention-structure search. See [projection.json](../../results/e32g-35/20261129-mi300x/rd/projection.json).

## 34: kernel attribution and bounded tuning

The completed harness distinguishes warm repeated matrices from distinct-payload rings exceeding cache, uses the same mathematical operands per comparator and preserves numerical fixtures, ISA, resources and all tuning trials. Strict and optimized effective IR are serialized separately. All-state parity is mandatory before timing; optimized byte-dot lowering retains the known hazard delay. Dense FP16 vendor, dense shared skeleton, ordinary INT2/INT4, extracted-state and cheap-map diagnostics are distinct comparisons. No timing subtraction is treated as additive attribution.

The first hardware attempt stops before timing because Triton 3.5's `GPUTarget` dataclass is not JSON serializable. The fix preserves its fields as structured metadata. A subsequent partial attempt is deliberately interrupted after finding that the ordinary INT2 control reused the general overlapping trellis extractor. PATH4 is replaced by direct byte/two-bit unpacking with identical rounded reconstruction, and the entire hardware phase is rerun. Both earlier logs, timing blocks, source fingerprints and elapsed times are retained. The interrupted attempt occupies 314.40 seconds and the first metadata failure 14.70 seconds.

All 1,440 numerical cases pass again with direct INT2, including odd dimensions, circular wrap, all-zero/all-one/random codes, large finite scales, cancellation, all 65,536 states of eight strict/optimized maps, FP32 accumulation and the actual FP16 output pointer. FP32 cancellation uses the frozen absolute cap; deployed FP16 output additionally allows half an oracle ULP. No tolerance is relaxed after a kernel failure.

A subsequent full real-payload byte check exposes a compiler rounding issue missed by those original fixtures. On strict 1MAD, 632 of 45,088,768 scaled weights differ by one FP16 ULP: AMD emits `v_fma_mixlo_f16`, combining FP32 scaling and FP16 conversion into one rounding, whereas the byte decoder requires FP32 multiplication rounding followed by FP16 conversion. An independent FP64 exact-product calculation predicts precisely the same 632 mismatches and their values. The fix forces an opaque `v_mul_f32` before the separate FP16 conversion. All 4,194,304 combinations of eight maps, all 65,536 states and eight real tie-exposing FP16 scales then pass byte-exactly. The original tolerances are unchanged. The affected warm/streaming attempt is archived under `hardware/attempt3-fused-scale-rounding/` and excluded from final matched-weight timings; both phases are rerun. See [scaled-rounding-diagnosis.json](../../results/e32g-35/20261129-mi300x/verification/scaled-rounding-diagnosis.json).

Warm development measurements show the shared dense template can outperform the production vendor dispatch. The practical gate therefore uses the faster measured matched vendor/D0 envelope, with vendor-only results retained separately. The per-block minimum is a conservative measured baseline oracle, not an optimal-vendor claim. This strengthens the comparison without changing the threshold or adding tuning candidates; the amendment is preserved before streaming results. Ordinary INT2 now has its direct unpack path; ordinary INT4 is also direct packed decoding.

An installed PyTorch HIP native INT4 anchor is separately matched to BF16 dense because that operator's implementation requires BF16. Its random legal codes and group-64 scales do not establish model quality or equal rate with a 2-bit computational codec. The primary FP16 comparisons remain separate. Physical traffic and utilization are reported only where actual profiler output supports them.

Conditional hardware map search requires stable cheap-map headroom of at least 10% in two configurations after tuning and corroborating ISA/resources. A projection speedup is not an end-to-end model speedup.

The final corrected warm sweep evaluates 768 equal-budget configurations without a failure and takes 1,095.91 seconds. Its configurations are transferred unchanged to both rectangular shapes. Streaming uses five randomized timing blocks over distinct matrices: at least 1 GiB of computational/INT2 indices, 2 GiB of INT4 indices and 8 GiB of dense weights. Pre-extracted-state diagnostics have a separate 8-GiB ring. All actual field bytes are recorded. Compiled artifacts, every slow tuning choice, graph/event and eager host times, first observed template dispatch times, reduction costs, cache envelope, static register/LDS/scratch metadata and a nominal throughput model are retained. Static instruction counts and nominal byte rates are not dynamic occupancy or physical HBM traffic.

Final corrected streaming medians in microseconds:

| Shape N×K | Tokens | Faster measured dense path | 1MAD fast | Normalized 3INST fast | E28B fast | Cheap F, E28B config |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 | 1 | 14.39 | 32.79 | 30.47 | 30.60 | 29.33 |
| 11008×4096 | 1 | 32.87 | 82.01 | 75.64 | 76.97 | 72.92 |
| 4096×11008 | 1 | 30.19 | 79.44 | 79.20 | 79.74 | 70.00 |
| 4096×4096 | 64 | 22.06 | 186.49 | 188.09 | 188.49 | 186.57 |
| 11008×4096 | 64 | 38.51 | 486.75 | 488.24 | 489.79 | 485.52 |
| 4096×11008 | 64 | 39.13 | 394.41 | 390.67 | 391.69 | 388.53 |

The table takes the minimum observed median among equivalent vendor orientations and the dense shared template, using E28B's exact rounded dense operands. The gate is more conservative: a paired per-block dense envelope and best measured QTIP byte/word path. E28B is about 2.13×, 2.33× and 2.63× slower than the available dense baseline at batch one. It also fails the 10% generator advantage against tuned QTIP. The original vendor orientation alone would misleadingly suggest a gain on some cases: at 4096² it takes 50.52 µs, versus 14.39 µs for the equivalent transposed call. Warm and streaming results are retained separately; there is no end-to-end tokens/s claim.

The original E30 template is independently replayed with its original four configurations and strict maps. E28B reproduces about 146.09 µs in the original Triton timing harness, compared with the prior 146.33 µs; its graph-event median is 133.21 µs. 1MAD gives 153.19 µs in that harness and 140.05 µs under graph events. Both timing protocols and their cache handling remain labeled. The legacy contract has no tile scales and FP32 fused output, so it is a diagnostic reproduction, not a matched primary comparison. The old batch-one MFMA template pads to at least 16 columns and its best 16-row choice launches only 256 workgroups; the new GEMV/split-K and aligned-word paths change those dataflow constraints. This is shared kernel engineering, not a new synthesized-map advantage.

The controls support a packing/dataflow limitation in this implementation, with some map-dependent headroom. For example, corrected 4096² streaming E28B takes 30.60 µs, cheap F 29.33 µs, ordinary direct INT2 21.84 µs, pre-extracted states 28.31 µs and dense D0 16.62 µs. At 64 tokens, E28B and cheap F are 188.49 and 186.57 µs, while D0 is 46.72 µs and vendor dense about 22 µs. Changing these controls also changes resources and input bytes; their differences cannot be added or assigned as isolated cycle costs. The counter evidence below supplies independent corroboration. Cooperative LDS/shuffle extraction and a new offline lane swizzle are not evaluated in this bounded run, and these local kernels are not claimed optimal.

The independent real-payload audit subsequently passes all eight strict/optimized maps on the complete archived Llama down projection. GPU reconstructed FP16 weights match the byte decoder's uint16 patterns, including signed zeros. A separate exhaustive bit-pattern check covers 5,242,880 combinations of eight maps, all states and ten scales including zero/one. These checks verify the corrected runtime contract rather than accepting a small rounding tolerance.

The installed PyTorch HIP native group-64 INT4 operator also passes its independent BF16 fixture and all 240 warm/streaming timing rows. It uses 4-bit codes plus two BF16 scale/zero fields per group: 4.5 resident bpw. This is a separate BF16 comparison, not a direct latency ratio against the FP16 computational kernels, and its random legal codes establish no model quality:

| Shape | Tokens | Native HIP INT4, µs | Matched BF16 vendor dense, µs |
| --- | ---: | ---: | ---: |
| 4096×4096 | 1 | 16.58 | 14.12 |
| 11008×4096 | 1 | 36.14 | 31.16 |
| 4096×11008 | 1 | 41.46 | 28.70 |
| 4096×4096 | 64 | 52.70 | 18.87 |
| 11008×4096 | 64 | 121.56 | 39.77 |
| 4096×11008 | 64 | 130.30 | 35.24 |

Profiler collection obtains all six streaming cases for read, write and DRAM-request groups. Combined FETCH_SIZE/WRITE_SIZE requests exceed the installed hardware collection capacity (SDK error 38); separate groups work. Successful warm captures are reused, including the 1MAD D0/D5/D6 instruction controls. The overall status is **INCONCLUSIVE** for the complete metric plan: 42 warm counter groups remain unmeasured under the 900-second reservation. Recorded reservation is 891.03 seconds; it includes a conservative upper bound for an interrupted process whose actual occupied time was not measured. Unavailable groups are never treated as zero. Raw errors, counter definitions, group plans and successful CSVs are retained.

Counter normalization verifies that SQ_WAVES equals launched threads/64, including the reduction. These CSV totals already aggregate the eight XCCs; dividing them by eight would be wrong. Warm statistics omit the code's first warmup projection, and streaming statistics average the complete distinct ring. One stale retry CSV is explicitly excluded in favor of the successful capture. These dynamic counters use the canonical three-byte window extractor (`ALIGNED=False`); the fastest primary timings use the aligned-word variant. Word-path dynamic counters are NOT MEASURED. The counters corroborate the dataflow hypothesis for the tested byte path, not a quantitative cycle model of the final word path. Occupancy/utilization formulas remain per-kernel, not additively attributed to bottlenecks.

| 4096², batch one, byte-window counter replay | D0 dense | D5 cheap F | D6 1MAD target |
| --- | ---: | ---: | ---: |
| Issued VALU instructions, warm projection | 5,063,680 | 20,530,176 | 21,054,464 |
| Issued VMEM instructions, warm projection | 540,992 | 1,327,424 | 1,327,424 |
| Issued LDS instructions, warm projection | 212,992 | 212,992 | 212,992 |
| Launched waves, projection including reduction | 65,600 | 65,600 | 65,600 |
| SDK external-fetch bytes, streaming projection | 33,710,122 | 4,886,780 | 4,887,817 |
| SDK write bytes, streaming projection | 532,484 | 532,480 | 532,480 |
| Raw DRAM-destined read requests, streaming | 263,552 | 38,466 | 38,483 |

This is evidence for a representation/dataflow cost in the profiled byte path, not simply an oversized physical payload: that path reduces SDK external-fetch traffic about 6.9× and raw DRAM requests about 6.8×, yet issues about 4.2× as many VALU and 2.45× as many VMEM instructions as D0. Cheap F removes only about 2.5% of target VALU instructions. Together with D0/D3/D4/D5 timings and ISA, this implicates extraction, addressing and conversion/issue costs in the tested layout. Exact attribution among latency hiding, register pressure and scheduling remains unresolved; total wave counts do not establish occupancy.

FETCH_SIZE is converted using the installed expression's `/1024` units. Its formula includes a 128-byte bubble term; it is not equated to an independently calibrated HBM-byte count. The [AMD counter reference](https://rocmdocs.amd.com/en/develop/reference/gpu-arch/mi300-mi200-performance-counters.html) describes the DRAM counter as 32/64-byte requests, but the observed fetch/request ratio is near 128. Therefore the normalized artifact's literal 32/64-byte arithmetic is **not** used as a validated physical HBM bound. Raw request ratios and SDK-defined fetch units are the reported quantities; see [counter-byte-calibration.json](../../results/e32g-35/20261129-mi300x/verification/counter-byte-calibration.json) and [normalized.json](../../results/e32g-35/20261129-mi300x/hardware/profiler/normalized.json). No bandwidth claim combines profiled timestamps with unprofiled latencies.

The corrected cheap-map timing gate is eligible in three configurations, with ISA/resource corroboration, so the bounded 34D probe tests 20 programs. Its fixed finalist is the already known affine-byte-sum 28A rank-1 family, not a new topology; fresh Gaussian confirmation CI is [0.067928, 0.069074], below the 0.070 upper limit. Its original-domain Smol o0 weight NMSE is 0.0832293, versus 0.0801883 for E28B. The initial probe mistakenly applied the new-candidate quality cutoff to QTIP references, whose selection-sample upper CIs were just above 0.070, leaving the timing comparison incomplete. References are subsequently timed regardless of candidate eligibility, with the finalist frozen before functional evaluation. A five-block paired comparison against the faster measured common/prior-tuned QTIP envelope finds the finalist **0.757% slower**, CI 0.635–0.862% slower. It fails the 10% development speed gate; held-out speed escalation is NOT RUN. The selection, original incomplete result and corrected comparison are all preserved in [map-search/decision.json](../../results/e32g-35/20261129-mi300x/hardware/map-search/decision.json).

## 31B: search reliability

The secondary pilot completes all five paired seeds and four policies in 104.85 seconds, below the one-hour cap. Each arm has a 2,000-candidate accepted base pool, 256 short DP scores, 32 full DP scores and one fresh 256-vector finalist confirmation. Accepted random E28B/C populations are reused without their old DP scores. These include eight family labels and general DAGs. All short scores, including exploration/reject audits and mutated-candidate origins, are retained. Evolution proposes extra mutations within its fixed short-scoring slots; actual extra counts are recorded rather than calling this equal total proposal work.

| Policy | Mean fresh confirmation MSE | Successes at MSE ≤0.070 | Paired MSE difference from independent random |
| --- | ---: | ---: | ---: |
| Independent random | 0.0684979 | 5/5 | reference |
| Family-stratified | 0.0686194 | 5/5 | +0.0001216 |
| Guided screen | 0.0690089 | 5/5 | +0.0005110 |
| DP evolution | 0.0687423 | 5/5 | +0.0002444 |

Positive differences are worse. Descriptive paired search-seed bootstrap intervals are [0.0000026, 0.0002550], [0.0001434, 0.0008697] and [0.0000656, 0.0004478] respectively. With only five search seeds, these are not a general theorem that random search dominates. They provide no evidence for a guided-policy benefit in this accepted-pool pilot. All policies succeed at the loose quality threshold; independent random has the best average. Use the simpler policy for future bounded probes if another gate warrants them.

DP-call counts are matched, not wall/CPU costs. Fixed arm ordering, shared feature caches and first-use JIT affect times: the first independent-random arm takes 17.75 seconds, while most later arms take about 4–5 seconds. Do not interpret those times as a fair policy-speed comparison. Finalists have all-state compiled parity and exact/rounded-sign-symmetry map hashes; this does not classify every state-graph automorphism. Search-seed intervals are distinct from a fixed map's Gaussian-vector CI. See [search/summary.json](../../results/e32g-35/20261129-mi300x/search/summary.json).

## 35 and 33: functional scope and continuation

The authorized small Smol calibration completes with exact dense-path logit identity, direct-output/second-moment trace agreement, a positive INT8 anchor, and byte-only decoded weights. One attention output projection changes at a time; all other weights stay dense. The model is FP16, with no fine-tuning. Validation token offsets 2048:3072 supply calibration diagnostics, 3072:4096 supply held-out output diagnostics, and test offsets 16384:24576 supply NLL: 8,192 tokens, 16 windows of length 512, 8,176 predicted labels, no BOS or padding. These public data/checkpoints were previously exposed; the evaluation is locked, not blind.

| Layer-0 replacement | Pooled NLL | Perplexity | Held-out dense-input output NMSE |
| --- | ---: | ---: | ---: |
| Dense | 3.016085 | 20.4112 | 0 |
| INT8 per output channel | 3.016186 | 20.4133 | 0.0000194 |
| QTIP 1MAD | 3.040088 | 20.9071 | 0.052449 |
| Raw 3INST | 3.042557 | 20.9588 | 0.055454 |
| Normalized 3INST | 3.034329 | 20.7870 | 0.043337 |
| E28B | 3.034904 | 20.7990 | 0.047339 |
| RHT + 1MAD | 3.027617 | 20.6480 | 0.016123 |
| DCT + 1MAD | 3.029838 | 20.6939 | 0.015190 |
| Fitted scalar | 3.664958 | 39.0545 | 0.374155 |
| Frozen hardware finalist, 28A rank 1 | 3.045347 | 21.0173 | 0.060662 |

E28B's NLL difference from 1MAD is −0.005184 nats/token, with descriptive paired-window bootstrap CI [−0.009153, −0.001089]. It passes the frozen noninferiority margin of +0.02. Normalized 3INST is also competitive and has slightly lower point NLL than E28B. The hardware finalist is +0.005259 relative to 1MAD, CI [+0.000430, +0.009926]: within the noninferiority margin, but worse in this sample. None of this establishes full-model compressed quality, superiority to the best QTIP pipeline or an end-to-end speedup.

The development RHT gain survives the stronger scale policy: relative held-out output NMSE improves by about 65.9% against E28B, with NLL −0.007287. This is not merely an obsolete weak-scale baseline artifact. It does not replicate at that magnitude on locked layers:

| Locked Smol layer | RHT output NMSE improvement | RHT NLL difference from local baseline | DCT output NMSE improvement |
| --- | ---: | ---: | ---: |
| 5 | +0.375% | +0.001049 | +2.249% |
| 10 | +2.684% | +0.000861 | +3.766% |
| 20 | +4.619% | +0.002125 | +0.876% |
| 25 | −3.547% | +0.001579 | −7.899% |

RHT's locked median output gain is 1.53%; DCT's is 1.56%. There is no repeated >10% weight gain or substantial replicated output advantage. Archive the isolated development observation and stop broad attention-structure expansion. See [functional/summary.json](../../results/e32g-35/20261129-mi300x/functional/summary.json), including per-window NLL, logit KL/max errors, calibration hashes and all output SSE/energy measurements.

Full Llama encoding, full native lookup-free QTIP quality reproduction, full-model feedback and actual packed model inference are **NOT RUN**. The portable component audit is explicitly partial; none of the structural or practical speed gates warrants that escalation.

E33 remains NOT RUN without a separately justified replicated dependency or hardware hypothesis. No broad synthesis expansion is authorized to rescue a failed gate.

## Decisions against the six research questions

| Branch | Execution/verification | Scientific decision |
| --- | --- | --- |
| 32G global amortization | Complete; planted power and byte checks pass | FAIL continuation; confirmation NOT RUN |
| 32H actual rate allocation | Eight points complete; three tuples budget-skipped | INCONCLUSIVE full grid; no qualifying cross-model gain |
| 32I attention replication | Complete, including functional calibration | FAIL repeated-benefit criterion; retain isolated development result |
| 34A–C numerical/runtime attribution | PASS after diagnosed fixes; all final timing blocks retained | FAIL practical and generator-specific speed gates |
| 34D bounded hardware map probe | 20 programs; frozen finalist and corrected tuned references | FAIL development speed gate; held-out timing NOT RUN |
| 31B search reliability | All 20 arms complete | No guided-policy benefit in this five-seed pilot |
| 35 small functional calibration | PASS identity/trace/bytes; E28B passes NLL noninferiority | Single-projection calibration only; full-model escalation NOT RUN |
| 33 dependency structures | NOT RUN | No qualifying replicated dependency hypothesis |

1. **Complete-matrix global sharing:** no confirmed advantage over the strongest measured local envelope. G's small Llama gain is against its fixed-rate comparator, not H's stronger adaptive envelope; Smol loses. Positive planted controls establish implementation sensitivity for the tested dependencies, not completeness of the hypothesis class.
2. **Rate allocation:** actual charged low-rate codecs work, but the tested global/local split supplies no qualifying repeated frontier improvement. The 0.87% Llama gain at the 1.10 cap is a valid achieved point, with no replication. The missing H tuples keep the full-grid conclusion inconclusive.
3. **Attention:** the development effect persists after strong scale fitting, but its magnitude does not repeat in the locked weight or output panels. Keep it as projection-specific engineering evidence, not a broad attention or dependency-structure result.
4. **Runtime limitation:** dataflow/extraction/conversion instruction costs remain after reducing external traffic. D0/D3/D4/D5 controls, dynamic instructions and traffic corroborate this coarse attribution. Exact latency/occupancy/cache-level attribution remains incomplete; no claim of maximal utilization or optimal kernels is justified.
5. **Synthesis and search:** no ≥10% quality-matched hardware benefit over tuned QTIP. E28B is a competitive small-map quality substitution, not an established new topology or full-model frontier. Independent random matches the success rate and has the best mean search result; this pilot does not support guided-policy superiority.
6. **Continuation:** stop broad global-factor, attention-structure and arbitrary dependency synthesis under these gates. No full-model training/encoding or E33 expansion follows automatically. A separately bounded packed-load/wave-dataflow engineering proposal could address the measured runtime gap; it would be kernel work, not evidence that a new generator or dependency graph is useful.

## Figures

The global bar uses G's fixed-rate local comparator; the rate plot shows the achieved G/H envelope without interpolation. Hardware plots compare actual streaming medians and retain the stronger observed dense baseline.

![Global development pilot](../../results/e32g-35/20261129-mi300x/analysis/global-development.png)

![Achieved rate-distortion points](../../results/e32g-35/20261129-mi300x/analysis/achieved-rates.png)

![Locked attention weight replication](../../results/e32g-35/20261129-mi300x/analysis/attention-replication.png)

![Streaming projection latency](../../results/e32g-35/20261129-mi300x/analysis/streaming-latency.png)

## Reproduction and final provenance

The source entry point is `experiments.global_rate.run_all`; the completed scale, planted and native-component preflights are separately recorded. Resume only against the same frozen sources and artifact tree, since successful phase markers are skipped:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl-e32g \
  .venv/bin/python -m experiments.global_rate.run_all --wait-global
```

GPU commands require host device access outside the workspace sandbox. No GPU work may overlap timing. `execution/*.json` supplies exact per-phase commands, return codes, elapsed times and source hashes. The final independent cold decoder verifies **1,188 streams**, denying source checkpoint access and encoder imports. Peak reported process RSS is 1,159,000 KiB. All **86 repository tests** complete successfully; one is skipped: `test_smoothquant_shared_input`, because the pinned official SmoothQuant source is unavailable. This skip does not validate that reference. The final test run records 5.487 seconds inside unittest; enclosing process time and exact final source fingerprints are separately preserved.

Read-only verification/analysis commands, using the local frozen inputs and installed environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.global_rate.decoder \
  results/e32g-35/20261129-mi300x/verification/decoder-jobs.json
MPLCONFIGDIR=/tmp/mpl-e32g .venv/bin/python -m experiments.global_rate.analyze
```

The original setup additionally called `common.freeze(OUT)`, `study scale`, `study fixtures`, `reference` and `screen_audit` before G. A fresh run needs a new output directory, the same checkpoint/pinned-source inputs and the frozen amendments; do not overwrite this completed run. Caches and recorded interrupted attempts affect resource admission, so a fresh bounded run can admit a different subset. Exact executed phase commands and hashes are in `execution/*.json`, including the supplemental fixed-finalist reference comparison. Decoder hashes validate the actual preserved streams directly.

[completion.json](../../results/e32g-35/20261129-mi300x/completion.json) and [manifest.json](../../results/e32g-35/20261129-mi300x/manifest.json) record final source/report/artifact hashes, old-run re-verification and completion status. Unmeasured individual encoder times are null rather than zero; enclosing phase wall times remain available. Over-budget diagnostic points and failed/invalid hardware attempts are retained with scope, not promoted to feasible or matched results. No result proves fundamental incompressibility, exact circular optimality, native full-pipeline QTIP parity, state-of-the-art compressed inference or an end-to-end model speedup.
