"""Vulkan builder: loads a GGUF model via llama-cpp-python with Vulkan backend.

Installation (on ARM64 SBCs with Mali GPU or any Vulkan-capable Linux system):

    CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python

For RK3588 SBCs (Khadas Edge 2 / Orange Pi 5 Plus) running on aarch64:

    CMAKE_ARGS="-DGGML_VULKAN=on -DCMAKE_SYSTEM_PROCESSOR=aarch64" \\
        pip install llama-cpp-python

The GGUF model file is located under the standard exo models directory,
normalised from the HuggingFace repo ID (e.g. "bartowski/Qwen3-8B-GGUF"
becomes "bartowski--Qwen3-8B-GGUF/<filename>.gguf").
"""

from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path

from exo.download.download_utils import build_model_path
from exo.shared.types.common import ModelId
from exo.shared.types.tasks import TaskId
from exo.shared.types.worker.instances import BoundInstance
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.utils.channels import MpReceiver
from exo.worker.engines.base import Builder, Engine
from exo.worker.engines.vulkan.engine import VulkanEngine
from exo.worker.runner.bootstrap import logger


def _find_gguf_file(model_dir: Path, preferred_filename: str | None = None) -> Path:
    """Return the GGUF file to load from *model_dir*.

    If *preferred_filename* is given and present, use it.
    Otherwise return the single .gguf file in the directory,
    or the largest one when multiple are present (most complete quantisation).
    """
    if preferred_filename:
        candidate = model_dir / preferred_filename
        if candidate.exists():
            return candidate

    gguf_files = list(model_dir.glob("*.gguf"))
    if not gguf_files:
        # Recurse one level for repos that put the file in a sub-directory
        gguf_files = list(model_dir.glob("**/*.gguf"))
    if not gguf_files:
        raise FileNotFoundError(
            f"No .gguf file found in {model_dir}. "
            "Download the model first or verify the model card's gguf_filename field."
        )
    if len(gguf_files) == 1:
        return gguf_files[0]
    # Pick the largest file (most complete quantisation) when multiple are present
    return max(gguf_files, key=lambda p: p.stat().st_size)


@dataclass
class VulkanBuilder(Builder):
    """Builder for single-node Vulkan or multi-node VulkanRpc coordinator.

    When *rpc_servers* is set the coordinator connects to those llama-rpc-server
    processes and offloads layers to them, effectively distributing the model
    across multiple machines/backends (Vulkan, Metal, CUDA).
    """

    cancel_receiver: MpReceiver[TaskId]
    # Comma-separated "host:port" list for RPC workers (empty = single-node)
    rpc_servers: str = ""
    _llm: object | None = field(default=None, init=False)
    _model_id: ModelId | None = field(default=None, init=False)

    def connect(self, bound_instance: BoundInstance) -> None:
        # For VulkanRpcInstance: populate rpc_servers from the instance's worker_hosts
        from exo.shared.types.worker.instances import VulkanRpcInstance

        if isinstance(bound_instance.instance, VulkanRpcInstance):
            self.rpc_servers = ",".join(
                bound_instance.instance.worker_hosts.values()
            )
            logger.info(f"VulkanRpc coordinator will use rpc_servers={self.rpc_servers!r}")

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        try:
            from llama_cpp import Llama  # pyright: ignore[reportMissingModuleSource]
        except ImportError as e:
            raise ImportError(
                "llama-cpp-python is required for the Vulkan backend. "
                "Install it with: CMAKE_ARGS='-DGGML_VULKAN=on' pip install llama-cpp-python"
            ) from e

        shard = bound_instance.bound_shard
        self._model_id = shard.model_card.model_id
        model_dir = build_model_path(self._model_id)

        preferred_filename: str | None = getattr(shard.model_card, "gguf_filename", None)
        gguf_path = _find_gguf_file(model_dir, preferred_filename)

        n_layers = shard.end_layer - shard.start_layer
        context_length = shard.model_card.context_length or 8192

        if self.rpc_servers:
            logger.info(
                f"Loading VulkanRpc coordinator model from {gguf_path} "
                f"with rpc_servers={self.rpc_servers!r}"
            )
        else:
            logger.info(f"Loading single-node Vulkan model from {gguf_path}")

        yield ModelLoadingResponse(layers_loaded=0, total=max(n_layers, 1))

        kwargs: dict = dict(
            model_path=str(gguf_path),
            n_gpu_layers=-1,
            n_ctx=context_length,
            verbose=False,
        )
        if self.rpc_servers:
            kwargs["rpc_servers"] = self.rpc_servers

        self._llm = Llama(**kwargs)

        logger.info(f"Vulkan model loaded: {self._model_id} ({gguf_path.name})")
        yield ModelLoadingResponse(layers_loaded=n_layers, total=max(n_layers, 1))

    def build(self) -> Engine:
        assert self._llm is not None, "VulkanBuilder.load() must be called before build()"
        assert self._model_id is not None, "VulkanBuilder.load() must be called before build()"
        return VulkanEngine(
            llm=self._llm,  # pyright: ignore[reportArgumentType]
            model_id=self._model_id,
            cancel_receiver=self.cancel_receiver,
        )

    def close(self) -> None:
        try:
            del self._llm
        except AttributeError:
            pass
        self._llm = None
        self._model_id = None
