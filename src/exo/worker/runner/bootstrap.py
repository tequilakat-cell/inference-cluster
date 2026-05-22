import os
import resource
import traceback
from dataclasses import dataclass
from typing import Self, cast

import loguru

from exo.shared.types.events import Event
from exo.shared.types.tasks import Task, TaskId
from exo.shared.types.worker.instances import BoundInstance
from exo.utils.channels import ClosedResourceError, MpReceiver, MpSender
from exo.worker.engines.base import Builder

logger: "loguru.Logger" = loguru.logger


@dataclass(frozen=True)
class RunnerTerminationError:
    exception_type: str
    exception_message: str
    exception_repr: str
    traceback: str

    @classmethod
    def from_exception(cls, e: Exception) -> Self:
        return cls(
            exception_type=type(e).__qualname__,
            exception_message=str(e),
            exception_repr=repr(e),
            traceback="".join(
                traceback.TracebackException.from_exception(e).format(chain=True)
            ),
        )

    def __str__(self) -> str:
        return f"{self.exception_type}: {self.exception_message}\n{self.traceback}"


def entrypoint(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event | RunnerTerminationError],
    task_receiver: MpReceiver[Task],
    cancel_receiver: MpReceiver[TaskId],
    _logger: "loguru.Logger",
) -> None:
    global logger
    logger = _logger

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 2048), hard), hard))

    fast_synch_override = os.environ.get("EXO_FAST_SYNCH")
    if fast_synch_override == "false":
        os.environ["MLX_METAL_FAST_SYNCH"] = "0"
    else:
        os.environ["MLX_METAL_FAST_SYNCH"] = "1"

    logger.info(f"Fast synch flag: {os.environ['MLX_METAL_FAST_SYNCH']}")

    # Import main after setting global logger - this lets us just import logger from this module
    try:
        event_sender_downcast: MpSender[Event] = cast(MpSender[Event], event_sender)

        from exo.shared.types.worker.instances import VulkanInstance, VulkanRpcInstance
        from exo.worker.runner.runner import Runner

        # The backend this node is assigned within the cluster. Populated by
        # place_instance() for all instance types; falls back to None for
        # instances placed before this field was introduced.
        assigned_backend = bound_instance.instance.shard_assignments.node_backend.get(
            bound_instance.bound_node_id
        )

        builder: Builder
        if isinstance(bound_instance.instance, VulkanInstance):
            from exo.worker.engines.vulkan.builder import VulkanBuilder

            builder = VulkanBuilder(cancel_receiver=cancel_receiver)
        elif isinstance(bound_instance.instance, VulkanRpcInstance):
            device_rank = bound_instance.bound_shard.device_rank
            if device_rank == 0:
                # Coordinator: loads the GGUF model and connects to RPC workers.
                # The assigned_backend (Vulkan, LlamaCppMetal, LlamaCppCuda) determines
                # which compute backend llama-cpp-python will target, but all three
                # use the same VulkanBuilder since the llama_cpp library handles the
                # backend selection internally via GGML_VULKAN / Metal / CUDA flags.
                from exo.worker.engines.vulkan.builder import VulkanBuilder

                builder = VulkanBuilder(cancel_receiver=cancel_receiver)
            else:
                # Worker: runs llama-rpc-server subprocess, offloads compute to coordinator
                from exo.worker.engines.vulkan.rpc_worker import VulkanRpcWorkerBuilder

                builder = VulkanRpcWorkerBuilder(cancel_receiver=cancel_receiver)
        elif bound_instance.is_image_model:
            from exo.worker.engines.image.builder import MfluxBuilder

            builder = MfluxBuilder(
                event_sender_downcast, cancel_receiver, bound_instance.bound_shard
            )
        else:
            # MLX path (MlxRing / MlxJaccl). The assigned_backend tells us which
            # MLX compute target this node uses: MlxMetal, MlxCuda, or MlxCpu.
            logger.info(
                f"Runner {bound_instance.bound_runner_id} using backend: {assigned_backend}"
            )
            from exo.worker.engines.mlx.patches import apply_mlx_patches

            apply_mlx_patches()

            from exo.worker.engines.mlx.builder import MlxBuilder

            # evil sharing of the event sender
            builder = MlxBuilder(
                model_id=bound_instance.bound_shard.model_card.model_id,
                event_sender=event_sender_downcast,
                cancel_receiver=cancel_receiver,
            )

        runner = Runner(bound_instance, builder, event_sender_downcast, task_receiver)
        runner.main()
    except ClosedResourceError:
        logger.warning("Runner communication closed unexpectedly")
    except Exception as e:
        logger.opt(exception=e).warning(
            f"Runner {bound_instance.bound_runner_id} crashed with critical exception {e}"
        )
        event_sender.send(RunnerTerminationError.from_exception(e))
        raise SystemExit(1) from e
    finally:
        try:
            event_sender.close()
            task_receiver.close()
        finally:
            event_sender.join()
            task_receiver.join()
            logger.info("bye from the runner")
