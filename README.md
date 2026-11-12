# Matched Cora GCN on H100

This repository runs the **same frozen inference problem** as the compact
C8/R64/T16 grouped-CSR CSL baseline: bias-free FP32, sparse 1433→16 projection,
normalized graph aggregation, ReLU, dense 16→7 projection and graph aggregation.
It consumes an exported bundle; it never downloads Cora, retrains weights,
changes the split, or chooses a new checkpoint.

The supplied baseline uses 2,708 nodes, 13,264 directed adjacency entries
including self loops, row-normalized features and symmetric
`D^(-1/2)(A+I)D^(-1/2)` normalization. The existing seed-11 final-epoch-200
checkpoint has 402/500 (80.4%) custom-validation accuracy. That is a historical
CSL result, not a GPU result or a standard Planetoid test score.

## Inputs and numerical gate

Export with `models/hierarchical_gnn/grouped_csr/native_cora_appliance/comparison/`
in `gnn-csl`. Copy the resulting `manifest.json` and `tensors.npz` together to
a shared Pegasus directory. The bundle contains FP32 original X/weights/edge
occurrences, destination CSR, split indices, source identities and FP64 outputs
for both projections, first aggregation, ReLU and logits.

`gcn_baseline.contract` checks the archive and every tensor digest, verifies
CSR against original occurrences, and independently recomputes all FP64 outputs.
Every measured resident invocation checks every intermediate against those
references (`atol=2e-5`, `rtol=2e-4`, as fixed in the manifest), records maximum
absolute error, maximum relative error with a `1e-12` denominator floor, relative
L2 error, all-node argmax disagreements and the custom validation score.
A matching accuracy does not override a tensor failure. Synthetic/subset inputs
never receive a full-Cora accuracy claim.

X becomes CSR during CPU preparation. Graph duplicates, if present in an
adversarial fixture, are explicitly coalesced in FP32 before CSR construction;
the FP64 oracle retains original occurrences. Native Cora has unique adjacency
entries, so this does not change its coefficients. PyTorch/cuSPARSE arithmetic
can sum in a different order from CSL; numerical tolerance is checked explicitly.
TF32 and autocast are disabled, and no `torch.compile` or CUDA graph is used.
This is an eager sparse baseline, not a claim of optimal H100 performance.

## Prepare the environment

Use a shared Python environment with NumPy and a CUDA-enabled PyTorch build
appropriate for Pegasus. An existing compatible `gnn-modelzoo/.venv/bin/python`
can be supplied directly; this repository imports no ModelZoo package. No
installation happens inside submitted jobs. `requirements.txt` lists the direct
Python dependencies. The result records the actual PyTorch and CUDA versions,
precision policy and device identity; the PBS payload requires an H100.

A local CPU validation run is:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /path/to/python -m gcn_baseline.run --device cpu \
  --bundle /path/to/bundle --output runs/cpu-check --warmup 1 --repeats 2
```

From `gnn-csl`, wrap validation in `tools/run_with_budget.py`; see its observation experiment record
for the actual local validation. CPU timings never become H100 timings.

## Submit manually on Pegasus

Place this repository, the exported bundle, the Python environment and the output
parent on paths visible to both login and compute nodes. Then run:

```bash
./submit_pegasus.sh --account AC2 \
  --python /shared/gnn-modelzoo/.venv/bin/python \
  --bundle /shared/cora-bundle --output /shared/results/cora-h100-001 --dry-run

./submit_pegasus.sh --account AC2 \
  --python /shared/gnn-modelzoo/.venv/bin/python \
  --bundle /shared/cora-bundle --output /shared/results/cora-h100-001
```

Replace `AC2` with your allocation. The second invocation submits three independent
jobs, each with 10 warmups, 30 same-input repetitions and five separate stage-profile
repetitions. Override `--jobs`, `--warmup`, `--repeats` or `--profile-repeats` as needed.
`--queue gpu`, `--walltime 00:15:00` and `--cuda-module cuda` follow the existing
Pegasus pattern; use `--cuda-module none` for a preconfigured environment.

The submitter calls `qsub` directly using argument arrays, with `-A`, `-q`, `-b 1`
and `elapstim_req`. It creates one small source snapshot, records input hashes,
then submits each job once. There is no scheduler monitor, daemon, automatic
resubmission or remote access. `--dry-run` prints exact commands without writing
or submitting. A rejected/unknown submission remains in `submission.json`; inspect
scheduler state before deciding whether to issue another manual submission.

This minimal submission pattern was read from `gnn-modelzoo` revision
`1bd62eb50443b4fcc70cc11906931fce012de5ec`, particularly
`benchmark_scripts/pegasus/run_fixed_shape_gpu_nqsv.pbs`, `gpu_env.sh`,
`run_fixed_shape_gpu.sh`, and `src/cerebras/modelzoo/tools/job_plan.py`.
Its orchestration framework is not a dependency.

## Measurement boundaries and output

Each completed job saves `result.json` and `outputs.npz`. Failed runs save a
failure record and exit nonzero. Numerical failure prevents admission of timing
results. Keep `submission.json` beside the independent run directories.

| Field | Boundary |
| --- | --- |
| `setup_host_ms` | Import, bundle/oracle load, CPU sparse preparation, CUDA initialization, one initial upload and warmup; separate host intervals |
| `whole_device_ms` | CUDA start event before projection 1 to synchronized end event after aggregation 2, with input/weights/graph resident |
| `resident_host_completion_ms` | Host forward call through end-event completion; includes eager launch/control overhead |
| `output_complete_host_ms` | Separate repetitions from host forward call through full logits copied to CPU; input already resident |
| `stages_device_ms` | Five adjacent CUDA-event intervals during a separate diagnostic pass; projections, aggregations and ReLU |
| `synchronization_wait_host_ms` | Host waiting for the end event; overlaps device work and is already inside the host completion interval |
| `diagnostic_d2h_host_ms` | Post-completion readback of all five tensors for audit; outside resident timing |
| `memory` | PyTorch allocator resident baseline and peak allocated/reserved bytes during repeated inference; excludes driver allocations |

CUDA event timing includes stream gaps caused by eager launches. Diagnostic stage
events perturb execution, so their total is recorded separately from whole-model
samples. Host wait, device processing and readback windows must not be stacked
when they overlap. No link traffic or GPU memory-bandwidth counters are inferred
from these elapsed times. No CPU/WSE/GPU speedup is computed here: the plotter
must join identical bundle identities and matching completion scopes first.

CUDA event semantics follow the [PyTorch Event documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html).
FP32 configuration follows the [PyTorch CUDA numerical-precision guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html).

## Checks

```bash
/path/to/python -m unittest discover -s tests -v
```

NumPy tests cover duplicate/zero/signed edges, an empty graph row, tail features,
original-occurrence reference agreement, tensor corruption, accuracy-only false
acceptance, non-finite outputs and literal qsub argument handling. If PyTorch is
installed, they also check all CPU intermediates across three repeated forwards.
The scheduler tests use a stand-in; they never submit a real job.
