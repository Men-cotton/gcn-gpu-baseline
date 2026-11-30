# Matched Cora GCN and ogbn-arxiv GraphSAGE on H100

Choose `cora` for the resident two-layer GCN or `arxiv` for full-graph
mean GraphSAGE. Both use frozen CS-3 comparison inputs and weights.

This repository runs the **same frozen inference problem** as the compact
C8/R64/T16 grouped-CSR CSL baseline: bias-free FP32, sparse 1433→16 projection,
normalized graph aggregation, ReLU, dense 16→7 projection and graph aggregation.
The preparation script downloads Cora and reconstructs the input bundle using
the frozen weights, split and FP64 references included in this repository.

The supplied baseline uses 2,708 nodes, 13,264 directed adjacency entries
including self loops, row-normalized features and symmetric
`D^(-1/2)(A+I)D^(-1/2)` normalization. The existing seed-11 final-epoch-200
checkpoint has 402/500 (80.4%) custom-validation accuracy. That is a historical
CSL result, not a GPU result or a standard Planetoid test score.

## Cora inputs and numerical gate

The preparation script downloads `cora.content` and `cora.cites` from the
[public Cora mirror](https://github.com/tkipf/pygcn/tree/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora)
and checks both SHA-256 digests. It reconstructs the original node order,
row-normalized features and symmetric adjacency. The checked-in
`fixtures/cora/frozen.npz` supplies the seed-11 checkpoint weights, the original
split indices and the five FP64 reference tensors from the CS-3 comparison.
Preparation verifies the complete tensor archive against the original manifest
before installing it under `data/cora/`. Subsequent runs verify and reuse it.

`gcn_baseline.contract` checks the archive and every tensor digest, verifies
CSR against original occurrences, and independently recomputes all FP64 outputs.
In the single-node latency benchmark, every measured resident invocation checks every intermediate against those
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

## ogbn-arxiv GraphSAGE

Preparation downloads the [official OGB archive](https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip)
and checks its SHA-256. It preserves the original node IDs, FP32 features and
official time split, constructs the sorted unweighted undirected CSR used in
the CS-3 experiment, and installs the frozen epoch-24 weights under
`data/arxiv/`. The manifest pins every prepared array and the checkpoint.
The full graph has 169,343 nodes, 2,315,598 directed CSR entries and layer
dimensions 128 → 16 → 40.

Each job runs two eager FP32 implementations with TF32 disabled. The PyG
variant uses two mean `SAGEConv` layers and ReLU after the first. The
projection-first variant applies the first neighbor weight matrix before sparse
aggregation, reducing that aggregation from 128 channels to 16. Both variants
use the same root weights, neighbor weights and biases. The job alternates
their order across measured repetitions.

The runner builds a separate SciPy/NumPy FP64 reference from the verified
inputs. Each repetition checks the full hidden tensor and logits, all 169,343
predictions, and correct counts on each official split. The frozen model
scores 19,585/29,799 on validation and 31,544/48,603 on test. An invalid run
exits with a failure record. Successful jobs save the last hidden tensor and
logits for each variant in `pyg-outputs.npz` and `projection_first-outputs.npz`.

In `result.json`, each variant records resident host completion through a
synchronized final event and the CUDA event interval for both layers. A separate
profiling pass times layer 1 including ReLU and layer 2. FP64 checks and output
copies follow the timing window. The H100 processes the whole resident graph;
the CS-3 whole-arxiv experiment passed intermediate results between windows via
the host. Its sum of per-window PE cycles has a different timing boundary.

## Prepare the environment

From the repository root, create its own `.venv` on the shared filesystem.

```bash
uv sync --locked
uv run --locked prepare_graph.py cora
```

The lockfile selects Python 3.11, NumPy 1.25.0 and PyTorch 2.4.0. On Pegasus
(Linux x86-64), the PyTorch wheel includes CUDA 12.1 support. The job records
the PyTorch and CUDA versions and the device identity.

To validate the bundle on CPU, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked -m gcn_baseline.run --device cpu \
  --bundle data/cora --output runs/cpu-check --warmup 1 --repeats 2
```

## Submit manually on Pegasus

Run the setup on the login node. The submitter uses `data/<graph>/` in this checkout. Omitting `--graph` selects Cora. The compute nodes need access to the same
checkout, `.venv` and its base interpreter, uv executable, bundle and output
directory. The job runs the source snapshot with the prepared environment in
offline mode. Preview the jobs with `--dry-run`, then submit them.

```bash
./submit_pegasus.sh --account AC2 \
  --output runs/cora-h100-001 --dry-run

./submit_pegasus.sh --account AC2 \
  --output runs/cora-h100-001
```

For ogbn-arxiv, run these commands in the checkout on the login node:

```bash
uv run --locked prepare_graph.py arxiv
./submit_pegasus.sh --graph arxiv --account AC2 --output runs/arxiv-h100-001 --dry-run
./submit_pegasus.sh --graph arxiv --account AC2 --output runs/arxiv-h100-001
```

To check both GraphSAGE variants locally, use
`OPENBLAS_NUM_THREADS=1 uv run --locked -m gcn_baseline.run --graph arxiv --bundle data/arxiv --output runs/arxiv-cpu --device cpu --warmup 1 --repeats 2`.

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

## Cora measurement boundaries and output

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
uv run --locked -m unittest discover -s tests -v
```

NumPy tests cover duplicate/zero/signed edges, an empty graph row, tail features,
original-occurrence reference agreement, tensor corruption, accuracy-only false
acceptance, non-finite outputs and literal qsub argument handling. If PyTorch is
installed, they also check all CPU intermediates across three repeated forwards.
The scheduler tests use a stand-in; they never submit a real job.

## Replicated Cora throughput on 1, 2, 4 and 8 Pegasus nodes

One request recomputes the complete frozen 2,708-vertex Cora graph. Each node
keeps its own graph and weights on one H100 and starts its next request as soon
as its previous request completes. Batch size and outstanding requests per GPU
are both one. Choose one p95 limit for all four jobs before submitting.
For example, to test a 200 µs resident latency limit on the login node, run

```bash
uv run --locked prepare_graph.py cora
./submit_pegasus.sh --throughput --account AC2 --p95-limit-us 200 \
  --output runs/cora-scale-001 --dry-run
./submit_pegasus.sh --throughput --account AC2 --p95-limit-us 200 \
  --output runs/cora-scale-001
```

This submits four allocations with one process on each distinct node. Each GPU
performs 10 warmups and 10,000 timed requests by default. Set `--warmup` and
`--requests-per-node` to change them for all sizes. To repeat the campaign,
choose a fresh output directory. Throughput jobs default to the same `gpu`
queue used by the completed AC2 single-node jobs. The Open MPI selection
(`5.0.10/gcc11.4.0-cuda12.6.3`) follows the
[Pegasus multi-node example](https://www.hpci-office.jp/for_users/appli_software/appli_genesis/genesis_ccs_tsukuba-3).
Use `--queue` and `--mpi-version` for your allocation. The throughput launcher
lets the Open MPI module load the matching CUDA and UCX dependencies. For a
CUDA-versioned MPI module it unloads a conflicting inherited CUDA module in
the batch shell first. An explicit `--cuda-module` overrides this automatic
selection. Gloo uses shared storage
for rendezvous and needs an IP interface reachable between the allocated hosts.

To verify MPI launch on Pegasus before measuring inference, submit a two-node
hostname probe from the checkout on the login node. It runs the same batch
launcher and placement options as the benchmark.

```bash
qsub -A AC2 -q gpu -b 2 -T openmpi -l elapstim_req=00:03:00 \
  -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda12.6.3,GCN_NODES=2,GCN_MPI_PROBE=1 \
  -o mpi-probe.out -e mpi-probe.err pegasus/run.pbs
```

After the job ends, `mpi-probe.err` should identify the launcher path and
Open MPI version, and `mpi-probe.out` should contain two distinct compute
hostnames. The probe requires neither a prepared Cora bundle nor a GPU kernel.

After collecting the campaign directory, print one row per allocation size with

```bash
uv run --locked -m gcn_baseline.throughput report runs/cora-scale-001
```

* **req/s** divides the total number of completed requests by a single
  rank-zero monotonic time interval. It starts before releasing the warmed
  workers and ends after the slowest worker finishes. It includes coordination
  at those two boundaries. No cross-host clock alignment is needed.
* **p50_us / p95_us** pool individual resident latencies from all workers.
  Each latency starts before the forward call and ends when the host observes
  the final CUDA event. Device setup, input transfers, logits readback,
  correctness checks and client/network queueing are outside this boundary.
* **qualified_req/s** shows the measured req/s when the pooled p95 and every
  worker's p95 meet the common limit. A miss leaves this column empty (`-`).
  The rate describes closed-loop throughput at this concurrency. Node count
  alone does not establish physical rack placement.
* Each `nodes-NN/result.json` also records the number and rate of requests
  finishing within the limit. Each worker saves its raw latencies in nanoseconds
  (`rank-NN.npy`), host/device metadata and FP64 checks (`rank-NN.json`).
  Throughput runs audit all five tensors before warmup and on the final timed
  request of each worker. A failed check prevents publication of the aggregate.
  Missing results are shown with their dispatch status or recorded worker error.

## Batched resident throughput with complete Cora outputs

Use `--resident-throughput` to run 1, 2, 4 and 8 Pegasus nodes, one H100 per
node. Each GPU receives `batch-size` full graphs per batch and enqueues
`queued-batches` batches on one CUDA stream before waiting. The graph, weights
and request-specific inputs are resident before timing. Within a batch the
feature CSR matrices are stacked by row and the adjacency is block diagonal.
The existing FP32 forward evaluates both layers and stores every request's
2,708 × 7 logits in its own device slot. A batch of eight therefore counts
as eight complete graph inferences.

```bash
./submit_pegasus.sh --resident-throughput --account AC2 \
  --batch-size 8 --queued-batches 4 --windows 3 \
  --output runs/cora-resident-b8-q4 --dry-run
```

Omit `--dry-run` on Pegasus to submit the four allocations. Use a fresh output
directory per batch size or queue depth. Compare several depths and batch
sizes before reporting peak throughput. Larger windows retain more inputs
and results on each GPU. Each request in the default key range writes 86,656
uncompressed bytes of keys and FP32 logits to the shared filesystem. After
the results have returned, run

```bash
uv run --locked python -m gcn_baseline.resident_throughput report runs/cora-resident-b8-q4
```

For request `r` and feature column `f`, the input is
`X[r, v, f] = X[v, f] * (1 + ((r >> (f & 31)) & 1))` for every original
vertex `v`. Request zero has the frozen Cora features. The factor of one or
two keeps FP32 input scaling exact and preserves the graph, checkpoint, shape
and sparsity pattern. These are controlled Cora feature variants. The
launcher assigns globally unique request IDs across ranks and windows.

After all workers finish a window, each rank retrieves every logit. The
fixed device slot identifies the request and its row identifies the vertex.
The saved `rank-*-window-*.npz` files hold `packed_keys` and `logits`;
`(request_id << 12) | original_vertex` labels one seven-class row. Keys fit
in uint32 through request ID 1,048,575 and widen to uint64 above it.
The audit checks the entire set of keys, every logit against a separately
computed FP64 reference and every vertex prediction. Each rank records the
hash of each saved output file. The campaign report checks the worker records,
the per-window validation counts and the hashes of all retained output files.
A failed audit or a missing output prevents reporting a complete result.

- Each rank reports its own CUDA event time from the first batch through the
  final device result stores. This interval includes stream gaps while the
  host enqueues eager operations.
- The measured multi-node rate divides the total validated graph count by
  the sum of rank-zero wall-time windows. Each window begins before releasing
  the workers and ends once all workers have waited for their final CUDA
  events and reached the finish barrier. This common clock includes release
  and drain coordination. Transfers of inputs to the GPU, warmup, result
  readback, FP64 verification and file I/O are outside both measurements.
- For each window, the longest CUDA interval on any GPU is a lower bound on
  the common device span from the first GPU start to the last GPU finish.
  `device_span_rate_upper_bound` divides the total count by the sum of these
  per-window maxima. The slowest GPU can change between windows. Together
  with the common host rate this brackets the effective device-span throughput
  of this run despite unknown start skew. The upper bound describes the
  measured batch configuration and makes no assumption about peak H100 speed.
- `--throughput` continues to measure the existing one-request-per-GPU
  host-observed p95 and rate. Its denominator and offered concurrency differ
  from the batched measurements above.
