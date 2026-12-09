---
title: Attention runtime
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/v1/worker/attention_metadata.py"
  - "afd_plugin/v1/worker/attention_model_runner_v2.py"
  - "afd_plugin/v1/worker/attention_worker.py"
  - "afd_plugin/v1/worker/ubatch_wrapper.py"
  - "afd_plugin/v1/worker/npu/attention_model_runner_v2.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_ubatch_runner.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_execution.py"
  - "afd_plugin/v1/worker/npu/dspark_pd_runner.py"
  - "afd_plugin/v1/worker/npu/dsv41_native_worker.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_eager.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_eager_bootstrap.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_diagnostics.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_control.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_execution.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_session.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_coordinator.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_eager.py"
  - "afd_plugin/v1/worker/npu/hccl_v41_graph_bootstrap.py"
  - "afd_plugin/v1/worker/npu/attention_worker.py"
related_code_paths:
  - "afd_plugin/connectors/**"
  - "afd_plugin/model_executor/**"
  - "afd_plugin/v1/worker/npu/{ubatch_runner,mla_graph}.py"
depends_on:
  - "plugin_boundary.md"
  - "connector_contracts.md"
  - "model_integration.md"
  - "execution_platforms.md"
  - "compatibility_and_patches.md"
validation_paths:
  - "tests/unit/v1/worker/test_attention_model_runner.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/test_npu_model_runner_v2.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_ubatch_runner.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_execution.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_eager.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_eager_bootstrap.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_diagnostics.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_control.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_execution.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_session.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_coordinator.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_eager.py"
  - "tests/unit/v1/worker/npu/test_hccl_v41_graph_bootstrap.py"
  - "tests/unit/v1/worker/npu/test_attention_model_runner_v2.py"
  - "tests/unit/v1/worker/npu/test_attention_worker.py"
  - "tests/unit/v1/worker/npu/test_dsv41_native_worker.py"
  - "tests/unit/model_executor/test_async_cam_dbo.py"
  - "tests/npu/test_mrv2_dbo.py"
  - "tests/npu/v41_ubatch_constructor_probe.py"
  - "tests/npu/dsv41_pd_report_probe.py"
  - "tests/npu/dsv41_dspark_a5_validation.py"
  - "tests/npu/dsv41_dspark_a5_runtime.py"
    - "tests/npu/dsv41_functional_worker_probe.py"
    - "tests/npu/dsv41_a5_functional_validation.py"
  - "tests/npu/dsv41_normal_worker_probe.py"
  - "tests/npu/dsv41_normal_model_probe.py"
  - "tests/npu/dsv41_normal_c2_probe.py"
  - "tests/npu/dsv41_normal_execute_probe.py"
  - "tests/npu/dsv41_normal_native_probe.py"
  - "tests/npu/hccl_native_attention_probe.py"
  - "tests/npu/hccl_native_attention_lifecycle_probe.py"
  - "tests/npu/hccl_native_attention_profile_probe.py"
  - "tests/npu/hccl_native_attention_pd_probe.py"
  - "tests/npu/hccl_native_attention_pd_scheduler_probe.py"
  - "tests/npu/hccl_native_attention_pd_model_probe.py"
  - "tests/npu/hccl_native_attention_pd_reuse_probe.py"
  - "tests/npu/hccl_native_attention_pd_graph_probe.py"
  - "tests/npu/hccl_native_attention_pd_engine_args_probe.py"
  - "tests/npu/hccl_native_attention_pd_graph_lifecycle_probe.py"
  - "tests/npu/hccl_native_attention_pd_producer_probe.py"
  - "tests/npu/hccl_native_attention_pd_aux_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_owner_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_run_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_ready_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_decode_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_graph_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_u2_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_lifecycle_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_overlap_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_cross_layer_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_eager_probe.py"
  - "tests/npu/hccl_native_attention_pd_dspark_failure_probe.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/accuracy/**"
  - "tests/e2e/models/deepseek_v2_lite/test_async_cam_npu.py"
upstream_refs:
  - "vLLM 0.30.0 ced6857afa0ea7b2e3f0846a62e1394e90f15607"
  - "vLLM vllm.v1.worker.gpu_worker.Worker"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner"
  - "vLLM-Ascend vllm_ascend.worker.worker.NPUWorker (tested environment evidence only)"
  - "vLLM-Ascend vllm_ascend.worker.model_runner_v1.NPUModelRunner (tested environment evidence only)"
  - "vLLM-Ascend vllm_ascend.worker.v2.model_runner.NPUModelRunner at 8d4409d6"
verified_platform_refs:
  - "CUDA paths marked gpu in tests/e2e"
  - "CUDA ModelRunnerV2 DP2/TP2 eager and graph scenarios in tests/e2e"
  - "Ascend E2E environment recorded in the installation and NPU guides"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#129"
last_reviewed: 2026-10-13
---

# Attention runtime

The opt-in native Attention graph component constructs the actual Ascend
ModelState, request/input/block storage, V4.1 metadata builders and
ModelAclGraphManager. Its coordinator invokes the native capture factory and
NPUGraph replay, using controlled NPU Attention/HC leaves and constructor-free
AFD model/runner carriers. The frozen A3 run covers four U1/U2 graphs and twelve
same-key replays with changed IDs/positions and then changed contents at the
same KV address. A separate standard-library oracle recomputes request/KV
coordinates, BF16 outputs and KV digests. Public native execute/sampling, the
KV allocator, SparseFA, checkpoint equivalence and normal serving admission
remain separate. See the [component evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/native-attention-graph-design-20261114.md).

The additional explicit lifecycle mode uses the same captured owner for real
native execute/sample and AsyncOutput, including request retirement, prefill
eager execution, cached FULL replay and cancellation followed by replacement.
The controlled native LMHead produces a unique greedy token; the native Sampler
and history updates execute normally. Its A3 component verifies six additional
parents and request-slot reuse with a different KV block. The KV arithmetic
remains read-only and does not qualify native SparseFA writes or full serving.
See the [lifecycle evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/native-attention-lifecycle-design-20261114.md).

Its additional A profiler mode records the actual six public executes and four
native sampling/head operations using the production deferred session. The A3
trace and kernel CSV match four MatMul and 32 HCCL tasks by full task identity
and time. A seventh active interval retains the last sample; normal STOP
precedes explicit export on the execution owner. F profiling is independent in
this run, so these results do not establish a combined timeline or overlap.
See the [profile evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/native-attention-profile-design-20261114.md).

The optional original-Attention-error case retains the actual native owner after
25 completed parents and an accepted 26th parent. Public execute retry and
runner shutdown reject before further control traffic or resource release.
Both-direction codec observations contain no failed COMPLETE or STOP; the peer
requires supervised termination. A separate process with identical source then
finishes all 27 parents normally. This verifies a component boundary, not failed
owner recovery or Worker shutdown. See the [failure and recovery evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/native-attention-failure-design-20261114.md).

The V4.1 staged HCCL path supports explicit binding before `load_model`.
The binding checks model dimensions, layers, capacity, native TP rank and NPU
device before initializing its v3 session. Native execution submits actual
per-rank counts before model work, then selects a common stage executor for
U1/profile or the native microbatch runner for U2. KV/request preparation,
sampling and the sole Engram retirement hook remain with native Ascend.
This path requires eager DP1/PP1/CP1, non-SP and one native TP world per role.
Normal NPU construction now selects and binds the staged adapter for a V4.1
HCCL target configured for U2, including that session's native U1 fallback.
Default U1 and DSpark/U1 retain their existing v2 connector. The V4.1 model
admission guard and full-checkpoint qualification remain unchanged.

Normal Graph configuration selects the staged Graph protocol on both roles,
including U1. After loading, Attention installs its pre-KV eager bridge; the
complete native KV initialization then binds the same session/cache to its
native manager. The headless FFN start RPC initializes the wire and installs
the matching lazy Graph service before starting its receiving thread. Settings
come from one immutable environment snapshot per role; diagnostics default to
off. This automatic assembly retains the closed model qualification guard.
One load and one KV allocation own generation zero; reload, KV reinitialization,
sleep and weight-transfer modes do not enter this fixed storage lifetime.

The exact plugin DSpark PD consumer can now declare a target-only
`FULL_DECODE_ONLY` HCCL session with an eager fixed-width draft and
`stage_serial` exchange. Producer execution stays eager; all existing
cache, topology, sleep, weight-update and offload restrictions still apply.
The [PD Graph CPU evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/pd-consumer-graph-design-20261114.md)
checks native handoff, first eager target, later cached FULL parent sampling
and terminal replay ownership for U1/U2. Its prerecorded outputs and inert
graph handle do not establish startup capture or new-input device arithmetic.

U2 metadata now forwards native `full_graph_mode` independently from
`for_cudagraph_capture`, matching the pinned Ascend ModelState contract.
Actual native compressed-cache builders preserve their FULL lower bound
during both capture and live replay, while eager metadata retains its native
zero bound for short sequences. The
[metadata RED/GREEN evidence](../../../openspec/changes/afd-hccl-full-parity/evidence/u2-full-metadata-design-20261114.md)
qualifies that CPU metadata behavior; NPU computation and full-model
qualification remain separate.

## Purpose and boundary

This document is the primary design for Attention-side request and lifecycle
orchestration. Attention owns the external API request, vLLM scheduler
execution, KV cache, sampling/output path, AFD metadata installation, and the
handoff to FFN. Backend graph, stream, profiler, native-op, and build
mechanisms belong to [execution platforms](execution_platforms.md). Connector
wire semantics and process-group ownership belong to
[connector contracts](connector_contracts.md).

## Ownership and dependency direction

Attention consumes plugin configuration, connector transport, model-side AFD
execution, platform mechanisms, and upstream compatibility. Connector and
model modules must not depend on the Attention worker implementation.

## Runtime selection

The explicit [V4.1 staged HCCL runner](../../../afd_plugin/v1/worker/npu/hccl_v41_ubatch_runner.py)
reuses native child preparation and runs one parent Engram producer before
typed stage execution. U1 consumes the kwargs prepared by the native module
pre-hook; U2 consumes its pending producer once in the parent context. A-only
child contexts have no local-MoE DP sidecar. The accepted HCCL plan owns actual
peer counts, which every Attention rank checks against its own report.
`bind_hccl_v41_transport` connects this execution scope to native load, KV
initialization, execute/dummy and idle shutdown. The backend constructor
automatically binds a staged adapter to its own transport. Full-model U2
qualification remains separate from this software wiring.

Explicit Graph assembly adds a pre-KV eager bridge and a later real-KV
coordinator. `bind_hccl_v41_graph_eager` binds the owning transport, cache,
generation source and U2 session after model loading; native profiling then
reserves eager mode before preparing inputs. KV initialization gives the same
session to the native U2 factory. `bind_hccl_v41_graph_coordinator` retains
those identities after the actual native manager and KV buffers exist.
Native `execute_model` selects the appropriate scope, and `capture_model`
uses all-peer preflight and the coordinator's owned native capture call.
Normal connector construction keeps its eager policy; the explicit graph
binding requires FULL_DECODE_ONLY, compilation NONE and speculation off.
Production V4.1 Graph admission and full-model hardware acceptance remain
separate. After acknowledged STOP, graph reset precedes native KV/state
release and process-group closure; failed reset retains those owners.

The explicit coordinator can additionally bind a fixed
`HcclGraphPipelinePolicy`. Each native warmup/capture factory allocates a fresh
compute pipeline before recording. The frozen cache bundle retains its exact
pipeline with the bank and native storage; replay reuses those stream/event
owners. Scheduling changes require a fresh session/cache/manager, since a
storage-generation miss does not permit recapturing an existing key. The
pipeline keeps HCCL on the parent stream and joins all final continuations
before native parent output consumption. The default remains synchronous.

The independent [Graph geometry helper](../../../afd_plugin/v1/worker/npu/hccl_v41_graph.py)
previews request and token bounds from the actual ordered native `BatchReqState`.
It uses native threshold selection and dispatches the manager with the selected
U value; it never renames a U1 cache hit to U2. An all-peer miss uses a fresh
eager descriptor before input/Engram preparation. Captured dummy geometry is
limited to FULL uniform decode at the session's fixed target query width
(one by default, or a validated DSpark N+1 with eager local draft). Native U2
may split one request between stages. Equal parent token buckets alone do
not establish matching child request/metadata shapes. Native Graph model
execution and state preparation require their own integration and acceptance.

AFD does not add an AFD-specific CLI flag. Configuration is read from vLLM
`additional_config["afd"]`, and config normalization selects the role-specific
worker for the active platform when `worker_cls="auto"`.

| Platform | Worker | Model runner | Current connectors |
| --- | --- | --- | --- |
| CUDA | `afd_plugin.v1.worker.AFDAttentionWorker` | `AFDAttentionModelRunnerV2` (native V2 only) | `P2pNcclAFDConnector` |
| NPU | `afd_plugin.v1.worker.npu.AFDNPUAttentionWorker` | `AFDNPUAttentionModelRunnerV2` (native V2 only) | `CAMP2pAFDConnector`, `CAMAsyncAFDConnector` |

CUDA launch shape:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"afd":{"role":"attention","connector":"P2pNcclAFDConnector","host":"127.0.0.1","port":1239,"num_attention_ranks":1,"num_ffn_ranks":1}}'
```

Ascend launch shape:

```bash
VLLM_PLUGINS=ascend,afd VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"afd":{"role":"attention","connector":"CAMP2pAFDConnector","host":"127.0.0.1","port":1239,"num_attention_ranks":1,"num_ffn_ranks":1}}'
```

Operational connector options and complete launch recipes remain in the
[NCCL P2P](../../gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md),
[CAM P2P](../../npu/CAM_P2P_CONNECTOR_USER_GUIDE.md), and
[CAM async](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md) guides. Requests are
sent only to the Attention API process.

## Initialization and ownership

The common Attention initialization sequence is:

```text
vLLM worker construction
  -> validate AFD config, role, connector, and selected worker class
  -> require and validate native ModelRunnerV2 on CUDA or Ascend
  -> initialize the matching upstream device worker
  -> construct the AFD Attention model runner
  -> derive the role-local AFD rank from DP/TP ranks when needed
  -> create the configured connector (no communication resources yet)
  -> load the role-aware model
  -> initialize the connector (collective rendezvous with FFN ranks)
```

The connector rendezvous is deferred to the end of Attention `load_model()`,
after backend-specific model setup, so Attention and FFN weight loading
overlap across roles. FFN initializes its connector later from
`initialize_from_config()`; the cross-role rendezvous completes before
Attention memory profiling or the first model forward.

The worker retains upstream ownership of device/distributed initialization,
model loading entry points, KV-cache allocation, memory profiling, request
execution, sleep/wake, and normal output handling. The model runner owns its
connector, AFD profiler, pending request metadata, and graph/ubatch
coordination state. It closes the connector and profiler during shutdown.

CUDA scopes a native runner-class substitution around `Worker.init_device()`
and requires the upstream `use_v2_model_runner` setting to construct
`AFDAttentionModelRunnerV2`; there is no GPU V1 fallback. NPU applies the
AFD-scoped vLLM-Ascend patches, fixes the all-to-all backend when required, initializes
the vLLM workspace manager, and directly constructs the NPU V2 runner. Their exact inheritance and device mechanisms are specified in
[execution platforms](execution_platforms.md).

## ModelRunnerV2 boundary

ModelRunnerV2 is an upstream runtime selection, not an AFD configuration key.
On Attention, the V2 runners are thin subclasses of the native CUDA or Ascend
runner: native V2 retains request state, input preparation, Attention/KV
execution, sampling, and output ownership. `AFDMetadataProviderMixin` adds the
connector-facing sidecar, DP control payload, transaction IDs, and capture
metadata without porting V1 execution methods.

On Ascend, native V2 KV maintenance may create a context with neither
Attention metadata nor a batch descriptor. With KV transfer configured, the
AFD metadata installer leaves this control-only context unchanged and publishes
no A/F transaction. Real compute, dummy and ubatch contexts retain their native
descriptor and metadata requirements. The CPU regression lives in
[`test_npu_model_runner_v2.py`](../../../tests/unit/v1/worker/test_npu_model_runner_v2.py).

Both platforms require V2. The paired deployment constraints are:

| Constraint | CUDA V2 | Ascend V2 synchronous | Ascend V2 Async CAM |
| --- | --- | --- | --- |
| Connector | Synchronous `P2pNcclAFDConnector` | Synchronous `CAMP2pAFDConnector` | `CAMAsyncAFDConnector`; `async=true` |
| Gate placement | Model-specific; Qwen requires `compute_gate_on_attention=false` | `compute_gate_on_attention=false` | `compute_gate_on_attention=true` |
| Parallelism | PP=PCP=DCP=1; configured role ranks equal DP x TP; static EP enabled | Same | Same; `attn_ranks_per_dp` equals Attention TP |
| Excluded features | Elastic EP, EPLB, sequence-parallel MoE, and compile SP | Elastic EP and EPLB; model-specific SP restrictions | Elastic EP, EPLB, native draft models/MTP, finegrained TP, and shared-expert DP |
| Sequence parallelism | Unsupported | Model-specific; synchronous DeepSeek-V2/V3 SP is rejected | Attention-local FlashComm1/SP supported; disabled on FFN; no PCP/DCP |
| Native DBO | Exactly two microbatches, Attention DP1 or DP > 1 | Eager or graph; exactly two microbatches, Attention DP > 1 | Eager only; exactly two microbatches at Attention DP1 or DP > 1 |
| AFD async MoE ubatching | Not applicable | Not applicable | Legacy alias for native DBO; split selector is ignored |
| Graph execution | Eager or `FULL_DECODE_ONLY` | Eager, `FULL`, or `FULL_DECODE_ONLY`; plain MLA graph DBO requires `FULL_DECODE_ONLY` | Eager Attention; independent FFN also supports the narrow W4A8 FULL contract |
| Model | Must resolve to a registered AFD architecture | Same | Registered DeepSeek-V2/V3 MLA or DeepSeek-V4; V4 requires `dynamicQuant=1` |

Both roles validate the paired V2 topology, but only Attention uses the native
V2 model runner. FFN remains connector-driven and uses its existing AFD runner
surface. CUDA V2 has DP2/TP2 eager and graph E2E evidence. Qwen3.5/3.6 GDN
DBO is unsupported; native hybrid/multimodal DBO validation applies. Qwen3 MoE
DBO remains supported.
The GPU DP1 path has H20 DeepSeek-V2-Lite DP1/TP2 Graph + DBO validation:
128 GSM8K samples and live two-stage/full-replay assertions.
Ascend V2 has V2-Lite 2A1F eager/graph functional checks and a 2A2F FULL 300-question run;
see the [NPU validation record](https://github.com/vllm-project/afd-plugin/pull/425#issuecomment-6063910923).
The generic V2 E2E harness remains CUDA-only.

For Ascend V2 Async CAM, the supported contract and launch settings are in the
[CAM async guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).
V2 Async CAM model and SP topology qualification requires dedicated device tests.

## Request and forward flow

```text
OpenAI request
  -> vLLM scheduler and Attention worker
  -> AFD Attention model runner builds native attention inputs/metadata
  -> install plugin-owned AFD metadata in ForwardContext
  -> optionally send an AFD control payload to FFN
  -> role-aware model executes one Attention layer
  -> model sends Attention output through the connector
  -> FFN computes and returns its output
  -> model continues with the returned hidden states
  -> native vLLM sampling and output path
```

```mermaid
sequenceDiagram
    participant Client
    participant Scheduler as vLLM scheduler
    participant Attention as Attention worker/runner
    participant Model as Role-aware model
    participant ControlPlane as Optional AFDControlPlane
    participant Connector
    participant FFN as FFN daemon/runner

    Client->>Scheduler: API request
    Scheduler->>Attention: Scheduled batch
    Attention->>Attention: Build native and AFD metadata
    opt connector.control_plane is not None
        Attention->>ControlPlane: AFDControlPayload
        ControlPlane->>FFN: Stage shapes and graph flags
    end
    Attention->>Model: Forward with afd_metadata
    loop Each split layer and stage
        Model->>Connector: Attention output and transfer metadata
        Connector->>FFN: FFN work
        FFN->>FFN: Role-aware FFN compute
        FFN->>Connector: FFN result
        Connector-->>Model: Matching hidden states
    end
    Model-->>Attention: Final hidden states
    Attention-->>Scheduler: Sampling/output data
    Scheduler-->>Client: Response
```

Attention remains request-driven even when the selected connector makes FFN
connector-driven. Idle DP ranks use the upstream dummy-batch path; the CUDA
runner installs AFD metadata lazily for that path because native dummy
execution bypasses `_model_forward()`.

## Forward-context metadata

The canonical metadata location on both CUDA and Ascend is:

```python
forward_context.additional_kwargs["afd_metadata"]
```

The installed object is `AFDForwardContextMetadata`. For the current model
path it carries stage token/request starts, padded and unpadded token lengths,
stage count/index, a transaction id, and the connector reference consumed by
plugin-owned model code. These fields describe the current implementation;
the open metadata issues prevent the object shape and live connector reference
from becoming a long-term API.

Ascend V1 creates pending AFD metadata while native Attention metadata is
built and installs it immediately before model forward. V2 temporarily installs a
provider at the native `ForwardContext` creation seam and attaches the same
sidecar to the context created by the upstream runner. The shared metadata
mixin supplies the ordinary single-stage and graph-control behavior. Ascend V1
native ubatching still gives each child context stage-local metadata.

Ascend V2 Async CAM uses `NPUUBatchRunner` to adapt native DBO child inputs to
Ascend attention builders. Native slicing, execution threads and output merge
are reused at DP1 and DP > 1. Each child context carries its real token count
separately from TP/SP padding and starts with `dp_metadata=None`.

When vLLM does not produce `DPMetadata` for DP size 1, the shared provider
creates `AFDDPMetadata` from the pending stage token count. DP greater than 1
requires native DP metadata for synchronous control-plane connectors. Async
CAM children skip model-side DP coordination; FFN consumes connector work items.

## Control-plane coordination

When `connector.control_plane` is not `None`, the runner sends an
`AFDControlPayload` through that `AFDControlPlane` before model/data-plane
transfer. The payload contains a stage-indexed DP metadata map plus
`is_warmup`, `is_graph_capturing`, `is_graph_replaying`, and `is_profile` flags.

- A non-ubatched request sends stage `0` and uses native or fallback DP
  metadata.
- Native ubatching sends one DP metadata item per stage.
- A padded full-graph request sends metadata for the padded capture token
  count.
- An NPU V2 profile forward marks `is_profile` so FFN recreates the matching
  Ascend profile context and balanced dummy-MoE state.
- The control plane updates its owning connector's local state before sending
  the payload.

`P2pNcclAFDConnector` and `CAMP2pAFDConnector` install
`P2pNcclAFDControlPlane` and `CAMP2pAFDControlPlane`, respectively.
`CAMAsyncAFDConnector.control_plane` remains `None`, so the Attention runner
skips DP metadata coordination; CAM dispatch payloads carry the routing and
token metadata required to drive FFN work.

## Model handoff paths

### Control-plane-driven path

The standard model path iterates layers and stages. After Attention compute,
the plugin-owned model creates transfer metadata, sends hidden states, and
receives FFN output before continuing. Role-aware construction loads the
Attention modules and the shared components required by the vLLM lifecycle,
without loading FFN expert/MLP components on this role.

### CAM asynchronous path

The documented `CAMAsyncAFDConnector` configuration uses
`compute_gate_on_attention=true`. Attention computes MoE routing data and sends
hidden states together with `topk_weights`, `topk_ids`, and optional
`router_logits`. Native DBO receive hooks reclaim CAM's single window before a
peer dispatch and let the resumed owner consume its result. Dense layers remain local to the
Attention model path.

Enable vLLM native DBO with `--enable-dbo` on Attention. It:

- requires `compute_gate_on_attention=true`;
- uses exactly two native microbatches, including Attention DP1;
- keeps real token ranges separate from child-local TP/SP padding;
- runs ordinary model forwards, including dense layers, on native children;
- coordinates CAM send/receive through native peer receive hooks;
- merges child outputs through the existing DBO runner;
- does not synchronize stage eligibility across asynchronous DP replicas;
- does not support prefill or decode context parallel metadata.

Native DBO owns request/token boundaries. Enable DBO on Attention only; Async FFN rejects native DBO flags and
continues its work-item loop. For DeepSeek-V2/V3, enable chunked prefill so a
request crossing a native microbatch boundary can attend to its prefix KV.
`models/npu/async_cam_layout.py` retains only communication layout
conversion, and `models/npu/async_cam_dbo.py` supplies the single-window receive
hook. FlashComm1/SP is Attention-local and
FFN topology validation is independent. See the CAM async user guide for the
supported topology and environment matrix.

CAM async requires eager execution. Its
feature limits are recorded in the
[platform matrix](execution_platforms.md#tested-runtime-matrix).

## Ubatching and graph orchestration

On Ascend V1, when native ubatching is enabled, AFD accepts exactly two
ubatches. The Attention runner chooses or normalizes slices, creates
stage-local AFD/DP metadata, and installs the platform wrapper during model
load. The role-level contract is that control-plane side effects complete
before replayable model work enters formal graph capture.

During graph warmup/capture, the Attention runner marks control payloads so the
FFN daemon can warm or capture the matching shape. A non-ubatched capture sends
the control payload explicitly before formal capture; an ubatched capture lets
the platform wrapper send the exact per-stage shape. CUDA Graph, ACL Graph,
stream, and wrapper implementation details are owned by
[execution platforms](execution_platforms.md).

CUDA V2 accepts exactly two native microbatches with Attention DP1 or DP > 1.
Ascend V2 supports exactly two native microbatches in eager execution:
synchronous CAMP2P requires Attention DP > 1, while Async CAM also supports
Attention DP1. Ascend V2 DBO graph capture and replay remain unsupported.

For full-graph capture, the V2 runner
wraps native input preparation and publishes one warmup and one capture
payload per descriptor. CUDA two-stage preparation installs separate AFD
metadata on both native stage contexts and sends their complete layout before
eager execution or FULL replay. Single-stage FULL replay publishes its padded
control shape through an execute-scoped manager hook; two-stage replay reuses
the control already sent during preparation. All temporary hooks and pending
metadata state are restored in `finally`.

## Failure and cleanup behavior

Initialization fails early for a missing or role-mismatched AFD config, an
unsupported connector/feature combination, an implicit or incorrect worker
class, invalid V2 topology, invalid native ubatch count, or unsupported graph
mode.
Missing DP metadata for DP greater than 1 and missing pending metadata for a
fallback are runtime errors rather than silently guessed shapes.

Connector initialization failures remain visible from the end of model
loading, before memory profiling. Shutdown stops the platform profiler and
closes connector-owned resources; closing an uninitialized connector is safe
and leaves it closeable after partial startup failures. The Ascend runner also
delegates to upstream shutdown.

## Candidate invariants

The following RFC candidate remains non-normative while this document is
draft:

- `ROLE-INV-001` (Attention part): Attention owns external requests,
  scheduler execution, and KV cache.

The canonical metadata location is tracked by `MODEL-INV-001` in
[model integration](model_integration.md); the long-term metadata payload shape
is not fixed here.

## Upstream relationship and validation requirements

Changes must be compared with the pinned vLLM worker and model-runner symbols.
Ascend claims must cite the tested environment and existing NPU
evidence. Run the role-specific unit tests plus the affected serving, model,
and accuracy E2E paths. Control-plane, graph, DBO, or async-CAM changes require
the matching platform and connector tests as well.

## Limitations and open issues

The explicit `HcclV41EagerSession` owns fixed parent/compute/send/receive
streams for paired native TP1/TP2. Both roles initialize the matched stage
groups while idle. After native KV/U2 construction, Attention binds that warmed
session through `bind_hccl_v41_eager_session`; FFN binds before its receiver
starts. Target U2 uses transport-owned loans and delays each native HC
continuation until its next stage consumer. U1/profile/warmup retain serial
execution. The parent Engram producer, final MTP/collapse and native retirement
remain outside the stage loans. Graph owners use a separate session family.
CPU seams and the controlled eager ticket probe establish their recorded
boundaries; ordinary model admission and full-checkpoint acceptance stay gated.

Normal staged construction now freezes the connector's overlap settings before
HELLO. `HcclV41EagerBootstrap` prepares matched streams after model loading and
before serial memory profiling, then binds that same session after native KV
initialization has fully returned. The first KV guard runs before native writes;
failed preparation/allocation/binding retains terminal resources for supervision.
Explicit zero keeps serial execution without allocating stream resources, while
diagnostics remain independent. Graph keeps its separate owner and consumes the
same constructor snapshot. Manual legacy bindings retain their explicit APIs.
The FFN receive/execute/STOP scope selects and restores both native and vLLM TLS
parent streams, including a receiver created on another thread. Source review,
CPU native lifecycle seams, and real connector/bootstrap/ticket components are
recorded separately in the C7 evidence; they do not establish checkpoint parity.

After successful staged HELLO and preparation/binding, A load and F service
start each emit the connector's frozen session configuration through their
existing native INFO logger, including all eight explicit false settings when
both diagnostic switches are disabled. The record precedes native A KV
allocation and F thread creation; it proves the prepared session's identity
and configured values, not model readiness or execution on particular streams.
Failed HELLO/preparation emits no configuration record. Missing manual
snapshots remain unknown, and later environment changes do not alter the
record. Per-parent diagnostics separately describe actual execution.
An explicit v3 transport bound through the retained legacy connector API does
not initialize that legacy pair. A load therefore skips its configuration
record rather than asking that unrelated unstarted pair to attest the live
staged transport. Normal legacy and staged connector records are unchanged.

Current shared limits are the supported vLLM release and registered role-aware
model integrations. Ascend V1 native ubatching accepts exactly two ubatches. V2
requires static EP and no PP/CP. CUDA V2 requires a synchronous control-plane
connector and supports the two-microbatch path above. Ascend V2 supports eager
native DBO with exactly two microbatches: synchronous CAMP2P requires Attention
DP > 1, while Async CAM supports Attention DP1 or DP > 1. Ascend V2 DBO graphs
remain unsupported. Hardware evidence remains limited to the recorded model and
configuration cells.
Platform/connector limits are intentionally centralized in
[execution platforms](execution_platforms.md#tested-runtime-matrix).

Async CAM DBO has local contract coverage. The next hardware gate needs
DP1/DP > 1, plain TP/model SP, uneven
prefill lengths, and requests crossing a child boundary, with live two-child
execution evidence and baseline output comparison.

This document does not decide the runtime refactor, connector metadata
ownership, or transfer metadata/state shape. See
[#86](https://github.com/JiusiServe/afd-plugin/issues/86),
[#88](https://github.com/JiusiServe/afd-plugin/issues/88), and
[#105](https://github.com/JiusiServe/afd-plugin/issues/105).
