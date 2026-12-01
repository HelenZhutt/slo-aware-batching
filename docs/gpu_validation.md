# AWS GPU validation and scheduler handoff

The scheduler PR is [#10](https://github.com/siqiwu3-cmu-F26/slo-aware-batching/pull/10),
branch `feat/slo-aware-scheduler`. Stage 4 already exists: adaptive budget,
TTFT-slack ordering, waiting-request rejection, mean/token TPOT targets, and
component ablations. The current engine also contains device-resident KV and
one-forward ragged execution. The next gate is real GPU validation and timing,
followed by calibration; mock results do not establish real-engine goodput.

## Machine and access

Use one NVIDIA GPU for the initial run. `g5.xlarge` has one A10G, four vCPUs,
and 16 GiB host RAM; `g5.2xlarge` keeps one GPU and gives more host RAM if
checkpoint/reference loading needs it. Do not launch an eight-GPU machine for
this single-GPU scheduler. Availability and price depend on region.

For the approved region `us-west-1` (Northern California), the live EC2
offerings read on 2026-11-30 returned `g4dn.xlarge` and `g4dn.2xlarge` in
`us-west-1a` and `us-west-1c`, and no G5 offering. `g4dn.2xlarge` has one
NVIDIA T4 (16 GiB VRAM), eight vCPUs, and 32 GiB host RAM. The public regional
Linux On-Demand catalog quoted $0.902/hour, excluding storage/public IPv4.
Recheck offerings and price before a later run; an offering is not a capacity
guarantee.

The account also needs a **Paid account plan**, not just a GPU quota increase.
A Free account plan can reject a GPU launch with `InvalidParameterCombination:
The specified instance type is not eligible for Free Tier`, even when the G/VT
quota is already 8. Read `aws freetier get-account-plan-state --region us-east-1`
to confirm. Upgrading the account changes its billing protections and requires
the account owner's explicit authorization. Remaining Free Tier credits can
still cover eligible usage after the upgrade; usage beyond applicable credits
is billed at standard rates.

Check the quota's actual name and units. EC2's **Running On-Demand G and VT
instances** quota counts regional vCPUs, not GPUs. A value of 8 can cover one
8-vCPU instance or two 4-vCPU instances, subject to existing use and capacity.
Spot has a separate quota.

Use an AWS Deep Learning AMI with an NVIDIA driver and CUDA development
toolkit, and a Python 3.11 environment. Both `nvidia-smi` and `nvcc --version`
must work. Some DLAMIs put CUDA inside the PyTorch environment instead of
`/usr/local/cuda`; activate the image's environment and set `PATH` and
`LD_LIBRARY_PATH` according to that image's documentation. A driver alone
cannot compile these kernels. No inbound serving ports are needed; SSH access
is sufficient. Keep benchmark runs on the same instance/GPU/software stack.

Sources: [G5 instance specifications](https://aws.amazon.com/blogs/aws/new-ec2-instances-g5-with-nvidia-a10g-tensor-core-gpus/),
[On-Demand quotas](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-on-demand-instances.html),
[DLAMI features](https://docs.aws.amazon.com/dlami/latest/devguide/features.html),
[DLAMI support policy](https://docs.aws.amazon.com/dlami/latest/devguide/dlami-support-policy-table.html).

Additional sources: [regional EC2 Linux price catalog](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20West%20%28N.%20California%29/Linux/index.json),
[Free and Paid account plans](https://docs.aws.amazon.com/us_en/awsaccountbilling/latest/aboutv2/free-tier-plans.html).

## Prepare this checkout on the GPU host

The new validation files must also reach the host. If they have been committed
and pushed, clone the repository and check out `feat/slo-aware-scheduler`.
Otherwise, copy the current local checkout (for example with `rsync`), excluding
`.git`, `.venv`, `__pycache__`, `minitorch/cuda_kernels`, and `benchmark-results`.
Do not copy macOS-built libraries or a macOS virtual environment to Linux.

Run from the repository root, after CUDA and Python 3.11 are available:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-engine-gpu.txt
nvidia-smi
nvcc --version
```

PyCUDA may build from source; it needs the toolkit headers and a C++ compiler.
The first pretrained test downloads public GPT-2 weights/tokenizer from
HuggingFace. Keep that cache for later runs. Model loading/downloads are outside
the measured profile.

## One invocation

```bash
NUMBA_NUM_THREADS=1 python -u -m experiments.gpu_validate \
  --output-dir benchmark-results/gpu-check-01 --repeats 5
```

Use a new output directory each time. The invocation fails at the first gate
that fails and writes `SUCCESS.json` only when every stage completes:

1. Save `nvidia-smi` and `nvcc` details; compile all four CUDA shared libraries.
2. Run `tests.test_ragged_attention`, `tests.test_gpt2`, scheduler, Stage 4,
   and wall-clock tests. `MINITORCH_TEST_BACKEND=cuda` selects `CudaKernelOps`
   for model math. **Any skipped test fails this gate**, including unavailable
   pretrained weights and unavailable ragged kernels.
3. Compare actual pretrained/device-KV engine outputs with HuggingFace under
   static, Orca, Sarathi budgets 2/3/7/64, SLO-aware, and its three component
   ablations. Check terminal states, released slots, ordered token events,
   one forward per plan, and repeat Sarathi-3 on identical inputs. These are
   short correctness fixtures with loose SLOs, not performance comparisons.
4. Reuse the factory's loaded GPT-2 model for all profile shapes: decode batch
   sizes 1–8, prefill chunks 1/2/4/8/16/32/64/128/256, and mixed steps with
   1 or 7 decoding rows. Repeat at cached prefixes 0 and 128. Decode at prefix
   0 means a one-token prefill has already occurred. Global warmup uses 20
   steps; each shape also gets an excluded warmup trial. Prefix priming,
   weight loading, and KV allocation are excluded from samples.

Artifacts:

| Path under output directory | Meaning |
|---|---|
| `hardware.txt`, `compile.log` | Hardware and compiler/build evidence |
| `correctness.log`, `correctness.json` | Actual GPU test outcomes, including skips |
| `baselines/*.json`, `*.events.jsonl` | Oracle outputs, metadata, event checks, host scheduler timings |
| `profile/steps.csv` | Every measured step with token count, shape, prefix, and duration |
| `profile/metadata.json` | Seeds, software, model/weight checksum, source-file hashes, UTC timestamp, git revision/dirty flag, timing scope |
| `profile/fits.json` | Scheduler-compatible `a + b*tokens` fit plus R², RMSE, maximum underprediction; global and by kind/prefix |
| `profile/step_time.png` | Decode/prefill/mixed scatter plots |
| `SUCCESS.json` | All stages actually finished successfully |

The test stages load their own fixtures. Baseline checks and the profile reuse
one factory-loaded model; each engine gets a fresh cache and warmup.

## Profile interpretation

`seconds` measures synchronized `engine.execute`, including model execution,
host work, and copies. `forward_seconds` is nested inside that measurement.
`attention_cache_seconds` is nested inside forward time and includes attention,
KV writes, scratch allocation, and H2D/D2H copies; it is **not** pure GPU
compute or a standalone transfer measurement. `engine_other_seconds` is the
remaining engine time. Scheduler method time is recorded separately by the
baseline fixtures. These coarse scopes do not fulfill a pure compute/transfer
breakdown; use Nsight or CUDA-event instrumentation if that deeper attribution
is needed for RQ4.

Check whether equal token counts cost different amounts at different prefix
lengths or batch compositions, whether `b` is nearly zero, and how large the
underprediction is. A single global line may be inadequate for the real engine.
Do not transplant the mock cost of 10 ms + 1 ms/token or the mock SLOs to AWS.
The rejection rule uses a fitted estimate: on noisy real timings it can reject
a request that could actually succeed. It is not a guaranteed infeasibility
proof. Inspect fitting error and keep the no-rejection ablation.

To rerun profiling alone after correctness has passed:

```bash
python -u -m experiments.profile_step_time --model gpt2 --backend cuda \
  --attention cuda --max-slots 8 --prefixes 0 128 512 \
  --repeats 10 --plot --output-dir benchmark-results/step-profile-02
```

Harness-only CPU smoke (no pretrained weights; no GPU performance claims):

```bash
NUMBA_NUM_THREADS=1 python -m experiments.profile_step_time \
  --model tiny --backend cpu --attention padded --max-slots 2 \
  --prefixes 0 4 --chunks 1 3 7 --repeats 2 --warmup-steps 2 \
  --plot --output-dir benchmark-results/profile-cpu-smoke
```

## Handoff to benchmarking

After GPU gates pass, the remaining scheduler-side decision is whether the
timing model needs context/batch features or an uncertainty margin. Evaluate
that with calibration seed 99, before choosing policy parameters.

The benchmarking owner then supplies real ShareGPT token IDs, measures unloaded
latency and saturation capacity, freezes GPU-specific SLOs/rates/fixed Sarathi
budget on seed 99, and runs the matrix, bursts, and ablations on seeds 0–2 as
specified in `experiment_plan.md`. Include the SLO-aware `token` target for
P99-TPOT goodput. Archive this GPU-check directory alongside calibration and
final benchmark configs. The full matrix is not part of this correctness run.

## Verified AWS run: 2026-11-30

The clean checkout was missing the four CUDA support headers required by
softmax/layernorm. These are restored under `kernels/includes` from the local
homework source used for the vendored runtime; compiler preflight checks them.

The complete workflow passed on `g4dn.2xlarge` in `us-west-1a`: NVIDIA T4,
GPT-2 small, float32, CUDA 13.2, driver 595.112.07, Python 3.11.18,
PyCUDA 2026.1, Torch 2.15.0, and Transformers 4.57.6. The GPU timing sweep used
eight resident slots, calibration seed 99, 20 global warmup iterations, and one
excluded warmup trial per shape.

- All four CUDA libraries compiled successfully.
- The strict suite passed **62 checks, zero errors/failures/skips**, including
  the actual CUDA ragged-attention and pretrained GPT-2 reference tests.
- All **11 real-engine scheduler correctness gates** matched HuggingFace,
  including fixed-budget variants, SLO components, and a repeatability check.
  These used loose SLOs and establish correctness, not comparative goodput.
- The step profile contains **70 shapes and 350 measured samples**, with five
  unique trials per shape. Both cached-prefix settings and all requested
  decode/prefill/mixed shapes are present. Source hashes match the archived
  checkout for all 59 code/build files recorded by the profiler.

The scheduler's global linear fit over the measured engine durations is:

```text
seconds = 1.140332449 + 0.005079379 * tokens
R² = 0.995145
RMSE = 0.026416 seconds
maximum observed underprediction = 0.221983 seconds
```

These are in-sample diagnostics, not a deadline guarantee. The signed residual's
95th and 99th percentiles were approximately +35 ms and +80 ms. Tight deadline
experiments must account for noise; rejection remains a model-based heuristic.
The real scheduler continues fitting online; this profile is not automatically
loaded as a fixed scheduler model.

Selected medians at profile prefix 0 (decode rows have one cached token):

| Shape | Planned tokens | Median step (seconds) |
|---|---:|---:|
| Decode, 1 row | 1 | 1.1544 |
| Decode, 8 rows | 8 | 1.1794 |
| Prefill, 1 row | 1 | 1.1340 |
| Prefill, 1 row | 64 | 1.4341 |
| Prefill, 1 row | 128 | 1.8501 |
| Prefill, 1 row | 256 | 2.3755 |
| 7 decodes + 128-token prefill | 135 | 1.8076 |

The profile supports a token-dependent step-time model on this engine while
also showing a large fixed cost. Do not reuse the mock engine's 10 ms fixed
cost, 1 ms/token slope, or 22 ms TPOT target for these GPU runs.

### Separate overhead diagnostic

After the timing sweep, one additional mixed step was captured with Nsight
Systems 2026.5.2 and cProfile: seven decodes plus a 128-token prefill chunk,
each after 128 cached tokens. Its instrumented wall time was 1.986 seconds;
it is not included among the 350 clean timing samples.

| Scope in that diagnostic | Time |
|---|---:|
| All GPU kernels | 231.1 ms |
| GPU H2D copies | 277.0 ms |
| GPU D2H copies | 156.8 ms |
| NumPy `astype`, `zeros`, and `flatten` on the host | 690 ms |
| Attention + KV append kernels (subset of all GPU kernels) | 8.54 ms |

The captured step transferred about 2347 MB and issued 7509 memory-copy calls,
7437 allocations, and 7437 frees. The current generic CUDA operator path
allocates and copies data for each operation; host tensor constructors also
perform repeated array conversions and copies. cProfile attributed about
402 ms to NumPy `astype`, 171 ms to `zeros`, and 117 ms to `flatten`.
These are concrete engine optimization candidates if faster experiments are
needed. The device KV kernel is already a small portion of this step.

CUDA API host durations include blocking GPU waits and overlap with GPU
activity; do not add API time to kernel/copy time. cProfile cumulative times
also overlap. This is a single diagnostic shape under instrumentation, not an
unloaded P99 or a serving benchmark.

In the short scheduler fixtures, summed scheduler method time averaged about
43–52 microseconds/step for the baselines and 88–94 microseconds/step for SLO
variants (including amortized submission time). Long queues still need their
own benchmark measurements.

### Evidence and next work

Local artifacts are under
`benchmark-results/aws-gpu-validation-20261130/`: the complete result archive,
`artifact_validation.json`, dependency freeze, original checkout manifest,
`aws-gpu-check-01/profile/steps.csv`, `fits.json`, `step_time.png`, and the
`nsight/` trace, SQLite export, CSV summaries, Python profile, and capture script.
Artifacts remain outside git; preserve the archive for the benchmarking owner.

Scheduler implementation and the requested real-engine correctness/profile
gates are now checked. Remaining experimental work is real ShareGPT prompt
IDs, unloaded latency/capacity calibration on seed 99, frozen SLO/rate/budget
settings, then the reported matrix and plots. Use the same `--backend cuda
--attention cuda --execution-mode ragged` path as the profile. GPT-2 medium
still needs its own model-specific calibration. Start with a short pilot to
estimate runtime before the 1000-request matrix; keep any revised experiment
scale identical across compared systems.
