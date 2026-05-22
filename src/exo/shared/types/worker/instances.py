from enum import Enum

from pydantic import model_validator

from exo.shared.models.model_cards import ModelTask
from exo.shared.types.common import Host, Id, NodeId
from exo.shared.types.worker.runners import RunnerId, ShardAssignments, ShardMetadata
from exo.utils.pydantic_ext import FrozenModel, TaggedModel


class InstanceId(Id):
    pass


class InstanceMeta(str, Enum):
    MlxRing = "MlxRing"
    MlxJaccl = "MlxJaccl"
    Vulkan = "Vulkan"
    # Multi-node llama.cpp via RPC — spans Vulkan, Metal, and CUDA nodes
    VulkanRpc = "VulkanRpc"


class BaseInstance(TaggedModel):
    instance_id: InstanceId
    shard_assignments: ShardAssignments

    def shard(self, runner_id: RunnerId) -> ShardMetadata | None:
        return self.shard_assignments.runner_to_shard.get(runner_id, None)


class MlxRingInstance(BaseInstance):
    hosts_by_node: dict[NodeId, list[Host]]
    ephemeral_port: int


class MlxJacclInstance(BaseInstance):
    jaccl_devices: list[list[str | None]]
    jaccl_coordinators: dict[NodeId, str]


class VulkanInstance(BaseInstance):
    """Single-node Vulkan inference instance using llama.cpp GGUF models.

    Always single-node: the Vulkan backend runs a full (or pipeline-sharded)
    GGUF model on one device via llama-cpp-python with the Vulkan compute backend.
    Targets ARM SBCs with Mali-G610 GPU (RK3588: Khadas Edge 2, Orange Pi 5 Plus)
    as well as any Linux system with a Vulkan-capable GPU.
    """


class VulkanRpcInstance(BaseInstance):
    """Multi-node llama.cpp distributed inference via the RPC backend.

    Splits a GGUF model across multiple nodes using llama.cpp's built-in RPC
    protocol. Supports heterogeneous compute: any mix of Vulkan (Mali/AMD/Intel),
    Metal (Mac/Apple Silicon), and CUDA (NVIDIA) nodes can participate in the
    same cluster.

    Roles are determined by device_rank in shard_assignments:
      device_rank == 0 → coordinator: loads the model, runs generate(), connects
                         to all RPC worker servers.
      device_rank  > 0 → worker: starts llama-rpc-server on rpc_port, offloads
                         its assigned layers to the coordinator's requests.

    worker_hosts: mapping of each worker NodeId to "ip:port" as seen from the
                  coordinator's network. The coordinator passes these as the
                  rpc_servers argument to llama_cpp.Llama().
    """

    rpc_port: int
    # NodeId → "ip:port" for every non-coordinator node (device_rank > 0)
    worker_hosts: dict[NodeId, str]


Instance = MlxRingInstance | MlxJacclInstance | VulkanInstance | VulkanRpcInstance


class BoundInstance(FrozenModel):
    instance: Instance
    bound_runner_id: RunnerId
    bound_node_id: NodeId

    @property
    def bound_shard(self) -> ShardMetadata:
        shard = self.instance.shard(self.bound_runner_id)
        assert shard is not None
        return shard

    @property
    def is_image_model(self) -> bool:
        return (
            ModelTask.TextToImage in self.bound_shard.model_card.tasks
            or ModelTask.ImageToImage in self.bound_shard.model_card.tasks
        )

    @model_validator(mode="after")
    def validate_shard_exists(self) -> "BoundInstance":
        assert (
            self.bound_runner_id in self.instance.shard_assignments.runner_to_shard
        ), (
            "Bound Instance must be constructed with a runner_id that is in the instances assigned shards"
        )
        return self
