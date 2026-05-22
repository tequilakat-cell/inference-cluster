from collections.abc import Mapping
from copy import deepcopy
from typing import Sequence

from exo.master.placement_utils import (
    Cycle,
    filter_cycles_by_memory,
    find_ip_prioritised,
    get_mlx_jaccl_coordinators,
    get_mlx_jaccl_devices_matrix,
    get_mlx_ring_hosts_by_node,
    get_shard_assignments,
    get_smallest_cycles,
)
from exo.shared.models.model_cards import ModelCard, ModelId
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.commands import (
    CancelDownload,
    CreateInstance,
    DeleteInstance,
    DownloadCommand,
    PlaceInstance,
)
from exo.shared.types.common import NodeId
from exo.shared.types.events import (
    Event,
    InstanceCreated,
    InstanceDeleted,
    TaskStatusUpdated,
)
from exo.shared.types.memory import Memory
from exo.shared.types.profiling import MemoryUsage, NodeNetworkInfo, NodeRdmaCtlStatus
from exo.shared.types.tasks import Task, TaskId, TaskStatus
from exo.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceMeta,
    MlxJacclInstance,
    MlxRingInstance,
    VulkanInstance,
    VulkanRpcInstance,
)
from exo.shared.types.worker.runners import ShardAssignments
from exo.shared.types.worker.shards import Sharding
from exo.utils.ports import random_ephemeral_port

INSTANCE_META_BACKENDS: dict[InstanceMeta, list[Backend]] = {
    InstanceMeta.MlxRing: [Backend.MlxMetal, Backend.MlxCuda, Backend.MlxCpu],
    InstanceMeta.MlxJaccl: [Backend.MlxMetal],
    InstanceMeta.Vulkan: [Backend.Vulkan],
    # VulkanRpc allows any mix of llama.cpp-capable backends in the same pipeline
    InstanceMeta.VulkanRpc: [Backend.Vulkan, Backend.LlamaCppMetal, Backend.LlamaCppCuda],
}

# All backends that can participate in llama.cpp RPC clusters
_LLAMACPP_BACKENDS: frozenset[Backend] = frozenset(
    INSTANCE_META_BACKENDS[InstanceMeta.VulkanRpc]
)

# Preference order when a node supports multiple backends from the allowed set.
# GPU-accelerated native runtimes first, then cross-backend llama.cpp, then CPU.
_BACKEND_SELECTION_PRIORITY: list[Backend] = [
    Backend.MlxMetal,
    Backend.MlxCuda,
    Backend.Vulkan,
    Backend.LlamaCppCuda,
    Backend.LlamaCppMetal,
    Backend.Vllm,
    Backend.MlxCpu,
]


def _assign_node_backends(
    cycle: Cycle,
    node_backends: Mapping[NodeId, list[Backend]],
    supported_backends: set[Backend],
) -> dict[NodeId, Backend]:
    """Select the highest-priority supported backend for each node in the cycle.

    Intersects each node's advertised capabilities with the instance's allowed
    backend set, then picks the first match in _BACKEND_SELECTION_PRIORITY.
    Nodes with no matching backend are omitted (placement already guarantees
    every node has at least one match).
    """
    assignments: dict[NodeId, Backend] = {}
    for node_id in cycle:
        node_caps = set(node_backends.get(node_id, []))
        candidates = node_caps & supported_backends
        for backend in _BACKEND_SELECTION_PRIORITY:
            if backend in candidates:
                assignments[node_id] = backend
                break
    return assignments


# VulkanRpc coordinator preference: prefer Apple Silicon (Metal) over CUDA over Vulkan.
# The coordinator loads the full model locally, so the most memory-rich / best-runtime
# node should coordinate.
_VULKAN_RPC_COORDINATOR_PRIORITY: dict[Backend, int] = {
    Backend.LlamaCppMetal: 0,
    Backend.LlamaCppCuda: 1,
    Backend.Vulkan: 2,
}


def _prioritize_vulkan_rpc_coordinator(
    cycle: Cycle,
    node_backends: Mapping[NodeId, list[Backend]],
) -> Cycle:
    """Rotate the cycle so the best VulkanRpc coordinator is first (device_rank=0).

    LlamaCppMetal (Apple Silicon) > LlamaCppCuda (NVIDIA) > Vulkan (ARM/AMD/Intel).
    Ties broken by original cycle order. The ring topology is preserved as a rotation.
    """

    def _node_score(node_id: NodeId) -> int:
        caps = set(node_backends.get(node_id, []))
        for backend, priority in sorted(
            _VULKAN_RPC_COORDINATOR_PRIORITY.items(), key=lambda kv: kv[1]
        ):
            if backend in caps:
                return priority
        return len(_VULKAN_RPC_COORDINATOR_PRIORITY)

    best_idx = min(range(len(cycle.node_ids)), key=lambda i: _node_score(cycle.node_ids[i]))
    rotated = cycle.node_ids[best_idx:] + cycle.node_ids[:best_idx]
    return Cycle(node_ids=rotated)


# llama.cpp-capable backends (any of these can join a VulkanRpc cluster)
_GGUF_BACKENDS: frozenset[Backend] = frozenset(INSTANCE_META_BACKENDS[InstanceMeta.VulkanRpc])

# Native MLX backends (safetensors-format models only)
_MLX_BACKENDS: frozenset[Backend] = frozenset(
    b for b in INSTANCE_META_BACKENDS[InstanceMeta.MlxRing] if b != Backend.MlxCpu
)


def select_instance_meta(
    model_card: ModelCard,
    node_backends: Mapping[NodeId, list[Backend]],
) -> InstanceMeta:
    """Choose the best InstanceMeta for the given model and cluster composition.

    Rules (in priority order):
    1. VulkanRpc  — any Vulkan node present AND model is GGUF-capable.
                    This spans Mac (LlamaCppMetal) + ARM SBC (Vulkan) clusters.
    2. MlxRing    — pure-MLX cluster or MLX-only model.
    3. Vulkan     — single GGUF node with no peers.
    4. MlxRing    — fallback (single node, CPU-only).
    """
    model_bs = set(model_card.backends)

    is_gguf = bool(model_bs & _GGUF_BACKENDS)
    is_mlx = bool(model_bs & _MLX_BACKENDS)

    all_node_bs: set[Backend] = {b for bs in node_backends.values() for b in bs}

    has_vulkan_node = Backend.Vulkan in all_node_bs
    has_llamacpp_node = bool(all_node_bs & {Backend.LlamaCppMetal, Backend.LlamaCppCuda})

    # Count nodes that can participate in each instance type
    def _capable_count(meta: InstanceMeta) -> int:
        allowed = set(INSTANCE_META_BACKENDS[meta]) & model_bs
        return sum(1 for bs in node_backends.values() if set(bs) & allowed)

    # VulkanRpc: spans Vulkan SBCs + Mac (LlamaCppMetal) + CUDA (LlamaCppCuda)
    if is_gguf and (has_vulkan_node or has_llamacpp_node):
        if _capable_count(InstanceMeta.VulkanRpc) >= 2:
            return InstanceMeta.VulkanRpc
        if has_vulkan_node:
            return InstanceMeta.Vulkan

    # Pure MLX cluster
    if is_mlx:
        return InstanceMeta.MlxRing

    # Single GGUF node
    if is_gguf:
        return InstanceMeta.Vulkan

    return InstanceMeta.MlxRing


def add_instance_to_placements(
    command: CreateInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
) -> Mapping[InstanceId, Instance]:
    # TODO: validate against topology

    return {**current_instances, command.instance.instance_id: command.instance}


def _get_node_download_fraction(
    node_id: NodeId,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Return the download fraction (0.0–1.0) for a model on a given node."""
    for progress in download_status.get(node_id, []):
        if progress.shard_metadata.model_card.model_id != model_id:
            continue
        match progress:
            case DownloadCompleted():
                return 1.0
            case DownloadOngoing():
                total = progress.download_progress.total.in_bytes
                return (
                    progress.download_progress.downloaded.in_bytes / total
                    if total > 0
                    else 0.0
                )
            case DownloadPending():
                total = progress.total.in_bytes
                return progress.downloaded.in_bytes / total if total > 0 else 0.0
            case DownloadFailed():
                return 0.0
    return 0.0


def _cycle_download_score(
    cycle: Cycle,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Sum of download fractions across all nodes in a cycle."""
    return sum(
        _get_node_download_fraction(node_id, model_id, download_status)
        for node_id in cycle
    )


def place_instance(
    command: PlaceInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
    node_memory: Mapping[NodeId, MemoryUsage],
    node_network: Mapping[NodeId, NodeNetworkInfo],
    node_backends: Mapping[NodeId, list[Backend]],
    required_nodes: set[NodeId] | None = None,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]] | None = None,
    node_rdma_ctl: Mapping[NodeId, NodeRdmaCtlStatus] | None = None,
) -> dict[InstanceId, Instance]:
    cycles = topology.get_cycles()
    candidate_cycles = list(filter(lambda it: len(it) >= command.min_nodes, cycles))

    # Filter to cycles containing all required nodes (subset matching)
    if required_nodes:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if required_nodes.issubset(cycle.node_ids)
        ]
    cycles_with_sufficient_memory = filter_cycles_by_memory(
        candidate_cycles, node_memory, command.model_card.storage_size
    )
    if len(cycles_with_sufficient_memory) == 0:
        raise ValueError("No cycles found with sufficient memory")

    if command.sharding == Sharding.Tensor:
        if not command.model_card.supports_tensor:
            raise ValueError(
                f"Requested Tensor sharding but this model does not support tensor parallelism: {command.model_card.model_id}"
            )
        # TODO: the condition here for tensor parallel is not correct, but it works good enough for now.
        # DeepSeek V4 is MQA (num_key_value_heads=1) but its sharding strategy
        # head-parallelises wq_b/wo_a and shards MoE experts instead of splitting
        # KV heads, so the kv-head divisibility check doesn't apply.
        is_deepseek_v4 = command.model_card.base_model.startswith("DeepSeek V4")
        kv_heads = command.model_card.num_key_value_heads
        cycles_with_sufficient_memory = [
            cycle
            for cycle in cycles_with_sufficient_memory
            if command.model_card.hidden_size % len(cycle) == 0
            and (is_deepseek_v4 or kv_heads is None or kv_heads % len(cycle) == 0)
        ]
        if not cycles_with_sufficient_memory:
            raise ValueError(
                f"No tensor sharding found for model with "
                f"hidden_size={command.model_card.hidden_size}"
                f"{f', num_key_value_heads={kv_heads}' if kv_heads is not None else ''}"
                f" across candidate cycles"
            )
    if command.sharding == Sharding.Pipeline and command.model_card.model_id == ModelId(
        "mlx-community/DeepSeek-V3.1-8bit"
    ):
        raise ValueError(
            "Pipeline parallelism is not supported for DeepSeek V3.1 (8-bit)"
        )
    if (
        command.sharding == Sharding.Pipeline
        and command.model_card.base_model.startswith("Gemma 4")
    ):
        cycles_with_sufficient_memory = [
            cycle for cycle in cycles_with_sufficient_memory if len(cycle) == 1
        ]
        if not cycles_with_sufficient_memory:
            raise ValueError(
                "Pipeline parallelism is not supported for Gemma 4; use tensor parallelism instead."
            )

    smallest_cycles = get_smallest_cycles(cycles_with_sufficient_memory)

    required_backends = set(INSTANCE_META_BACKENDS[command.instance_meta]) & set(
        command.model_card.backends
    )
    if not required_backends:
        raise ValueError(
            f"Model {command.model_card.model_id} backends "
            f"{sorted(b.value for b in command.model_card.backends)} cannot satisfy engine "
            f"{command.instance_meta.value} which requires "
            f"{sorted(b.value for b in INSTANCE_META_BACKENDS[command.instance_meta])}"
        )
    smallest_cycles = [
        cycle
        for cycle in smallest_cycles
        if all(
            set(node_backends.get(node_id, [])) & required_backends for node_id in cycle
        )
    ]
    if not smallest_cycles:
        raise ValueError(
            f"No cycle where every node supports a backend in "
            f"{sorted(b.value for b in required_backends)} for {command.model_card.model_id}"
        )

    rdma_ctl_status = node_rdma_ctl or {}

    def _all_rdma_ctl_enabled(cycle: Cycle) -> bool:
        return all(
            ((status := rdma_ctl_status.get(node_id)) is not None and status.enabled)
            for node_id in cycle
        )

    smallest_rdma_cycles = [
        cycle
        for cycle in smallest_cycles
        if topology.is_rdma_cycle(cycle) and _all_rdma_ctl_enabled(cycle)
    ]

    if command.instance_meta == InstanceMeta.MlxJaccl:
        if not smallest_rdma_cycles:
            raise ValueError(
                "Requested RDMA (MlxJaccl) but no RDMA-connected cycles available"
            )
        smallest_cycles = smallest_rdma_cycles

    cycles_with_leaf_nodes: list[Cycle] = [
        cycle
        for cycle in smallest_cycles
        if any(topology.node_is_leaf(node_id) for node_id in cycle)
    ]

    resolved_download_status = download_status or {}
    candidate_cycles = (
        cycles_with_leaf_nodes if cycles_with_leaf_nodes != [] else smallest_cycles
    )

    selected_cycle = max(
        candidate_cycles,
        key=lambda cycle: (
            _cycle_download_score(
                cycle, command.model_card.model_id, resolved_download_status
            ),
            sum(
                (node_memory[node_id].ram_available for node_id in cycle),
                start=Memory(),
            ),
        ),
    )

    # Single-node: force Pipeline sharding.
    # Vulkan/VulkanRpc stay as-is; MLX types collapse to MlxRing.
    # VulkanRpc with one node is allowed (just the coordinator, no workers).
    if len(selected_cycle) == 1:
        if command.instance_meta not in (InstanceMeta.Vulkan, InstanceMeta.VulkanRpc):
            command = command.model_copy(
                update={
                    "instance_meta": InstanceMeta.MlxRing,
                    "sharding": Sharding.Pipeline,
                }
            )
        else:
            command = command.model_copy(update={"sharding": Sharding.Pipeline})

    # For VulkanRpc, rotate the cycle so the best coordinator (Apple Silicon > CUDA > Vulkan)
    # gets device_rank=0. This ensures the node that loads the GGUF model has the
    # most capable local runtime rather than being determined by topology ordering.
    if command.instance_meta == InstanceMeta.VulkanRpc:
        selected_cycle = _prioritize_vulkan_rpc_coordinator(selected_cycle, node_backends)

    shard_assignments = get_shard_assignments(
        command.model_card, selected_cycle, command.sharding, node_memory
    )

    # Attach a per-node backend assignment so every downstream component
    # (bootstrap, diagnostics) knows which compute backend each node uses
    # in this instance without having to re-derive it from capabilities.
    node_backend_map = _assign_node_backends(
        selected_cycle, node_backends, required_backends
    )
    shard_assignments = shard_assignments.model_copy(
        update={"node_backend": node_backend_map}
    )

    cycle_digraph: Topology = topology.get_subgraph_from_nodes(selected_cycle.node_ids)

    instance_id = InstanceId()
    target_instances = dict(deepcopy(current_instances))

    match command.instance_meta:
        case InstanceMeta.MlxJaccl:
            # TODO(evan): shard assignments should contain information about ranks, this is ugly
            def get_device_rank(node_id: NodeId) -> int:
                runner_id = shard_assignments.node_to_runner[node_id]
                shard_metadata = shard_assignments.runner_to_shard.get(runner_id)
                assert shard_metadata is not None
                return shard_metadata.device_rank

            zero_node_ids = [
                node_id
                for node_id in selected_cycle.node_ids
                if get_device_rank(node_id) == 0
            ]
            assert len(zero_node_ids) == 1
            coordinator_node_id = zero_node_ids[0]

            mlx_jaccl_devices = get_mlx_jaccl_devices_matrix(
                [node_id for node_id in selected_cycle],
                cycle_digraph,
            )
            mlx_jaccl_coordinators = get_mlx_jaccl_coordinators(
                coordinator=coordinator_node_id,
                coordinator_port=random_ephemeral_port(),
                cycle_digraph=cycle_digraph,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxJacclInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                jaccl_devices=mlx_jaccl_devices,
                jaccl_coordinators=mlx_jaccl_coordinators,
            )
        case InstanceMeta.MlxRing:
            ephemeral_port = random_ephemeral_port()
            hosts_by_node = get_mlx_ring_hosts_by_node(
                selected_cycle=selected_cycle,
                cycle_digraph=cycle_digraph,
                ephemeral_port=ephemeral_port,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxRingInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                hosts_by_node=hosts_by_node,
                ephemeral_port=ephemeral_port,
            )
        case InstanceMeta.Vulkan:
            # Single-node Vulkan; no distributed coordination needed
            target_instances[instance_id] = VulkanInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
            )
        case InstanceMeta.VulkanRpc:
            rpc_port = random_ephemeral_port()
            coordinator_node_id = _get_coordinator_node(selected_cycle, shard_assignments)
            worker_hosts = _get_rpc_worker_hosts(
                coordinator_node_id=coordinator_node_id,
                selected_cycle=selected_cycle,
                cycle_digraph=cycle_digraph,
                node_network=node_network,
                rpc_port=rpc_port,
            )
            target_instances[instance_id] = VulkanRpcInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                rpc_port=rpc_port,
                worker_hosts=worker_hosts,
            )

    return target_instances


def _get_coordinator_node(
    selected_cycle: Cycle,
    shard_assignments: ShardAssignments,
) -> NodeId:
    """Return the NodeId whose device_rank == 0 (the RPC coordinator)."""
    for node_id in selected_cycle.node_ids:
        runner_id = shard_assignments.node_to_runner[node_id]
        shard = shard_assignments.runner_to_shard[runner_id]
        if shard.device_rank == 0:
            return node_id
    return next(iter(selected_cycle.node_ids))


def _get_rpc_worker_hosts(
    coordinator_node_id: NodeId,
    selected_cycle: Cycle,
    cycle_digraph: Topology,
    node_network: Mapping[NodeId, NodeNetworkInfo],
    rpc_port: int,
) -> dict[NodeId, str]:
    """Build worker_hosts: NodeId → 'ip:port' for every non-coordinator node.

    Uses the highest-priority network path from the coordinator to each worker
    (same interface-priority rules as the MLX ring).
    """
    worker_hosts: dict[NodeId, str] = {}
    for node_id in selected_cycle.node_ids:
        if node_id == coordinator_node_id:
            continue
        ip = find_ip_prioritised(
            coordinator_node_id, node_id, cycle_digraph, node_network, ring=True
        )
        if ip is None:
            node_net = node_network.get(node_id)
            if node_net and node_net.interfaces:
                ip = node_net.interfaces[0].ip_address
            else:
                raise ValueError(
                    f"Cannot determine IP for VulkanRpc worker node {node_id}. "
                    "Ensure the nodes are connected in the exo topology."
                )
        worker_hosts[node_id] = f"{ip}:{rpc_port}"
    return worker_hosts


def delete_instance(
    command: DeleteInstance,
    current_instances: Mapping[InstanceId, Instance],
) -> dict[InstanceId, Instance]:
    target_instances = dict(deepcopy(current_instances))
    if command.instance_id in target_instances:
        del target_instances[command.instance_id]
        return target_instances
    raise ValueError(f"Instance {command.instance_id} not found")


def get_transition_events(
    current_instances: Mapping[InstanceId, Instance],
    target_instances: Mapping[InstanceId, Instance],
    tasks: Mapping[TaskId, Task],
) -> Sequence[Event]:
    events: list[Event] = []

    # find instances to create
    for instance_id, instance in target_instances.items():
        if instance_id not in current_instances:
            events.append(
                InstanceCreated(
                    instance=instance,
                )
            )

    # find instances to delete
    for instance_id in current_instances:
        if instance_id not in target_instances:
            for task in tasks.values():
                if task.instance_id == instance_id and task.task_status in [
                    TaskStatus.Pending,
                    TaskStatus.Running,
                ]:
                    events.append(
                        TaskStatusUpdated(
                            task_status=TaskStatus.Cancelled,
                            task_id=task.task_id,
                        )
                    )

            events.append(
                InstanceDeleted(
                    instance_id=instance_id,
                )
            )

    return events


def cancel_unnecessary_downloads(
    instances: Mapping[InstanceId, Instance],
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> Sequence[DownloadCommand]:
    commands: list[DownloadCommand] = []
    currently_downloading = [
        (k, v.shard_metadata.model_card.model_id)
        for k, vs in download_status.items()
        for v in vs
        if isinstance(v, (DownloadOngoing))
    ]
    active_models = set(
        (
            node_id,
            instance.shard_assignments.runner_to_shard[runner_id].model_card.model_id,
        )
        for instance in instances.values()
        for node_id, runner_id in instance.shard_assignments.node_to_runner.items()
    )
    for pair in currently_downloading:
        if pair not in active_models:
            commands.append(CancelDownload(target_node_id=pair[0], model_id=pair[1]))

    return commands
