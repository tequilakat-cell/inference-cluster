"""VulkanRpc worker: manages a llama-rpc-server subprocess.

In a VulkanRpc multi-node cluster, non-coordinator nodes (device_rank > 0) run
this builder/engine pair instead of loading the model themselves. They start a
llama-rpc-server process that the coordinator connects to for layer offloading.

The llama-rpc-server binary is provided by the llama.cpp project. It is
typically co-located with the llama-server binary and can be built from source
or found in the system PATH:

    # Debian / Ubuntu / Armbian
    apt-get install llama-cpp   # may include llama-rpc-server

    # Build from source (after cloning llama.cpp):
    cmake -B build -DGGML_VULKAN=on && cmake --build build --target llama-rpc-server

    # Alternatively, some pip builds include it:
    CMAKE_ARGS="-DGGML_VULKAN=on -DLLAMA_RPC=on" pip install llama-cpp-python
"""

import shutil
import subprocess
import time
from collections.abc import Generator, Iterable
from dataclasses import dataclass, field
from typing import BinaryIO

from exo.shared.types.chunks import Chunk
from exo.shared.types.tasks import GenerationTask, TaskId
from exo.shared.types.worker.instances import BoundInstance, VulkanRpcInstance
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
    ModelLoadingResponse,
)
from exo.utils.channels import MpReceiver
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Builder, Engine
from exo.worker.runner.bootstrap import logger

_RPC_SERVER_CANDIDATES = [
    "llama-rpc-server",
    "llama-cpp-rpc-server",
    "llama_rpc_server",
]


def _find_rpc_server_binary() -> str | None:
    for name in _RPC_SERVER_CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    return None


@dataclass
class VulkanRpcWorkerEngine(Engine):
    """Engine that keeps a llama-rpc-server subprocess alive.

    Worker nodes do not run inference themselves — they are compute providers
    that the coordinator offloads layers onto. The engine just manages the
    subprocess lifecycle and exposes a no-op step() loop.
    """

    rpc_port: int
    _cancelled_tasks: set[TaskId] = field(default_factory=set)
    _proc: subprocess.Popen | None = field(default=None, init=False)  # type: ignore[type-arg]

    def warmup(self) -> None:
        binary = _find_rpc_server_binary()
        if binary is None:
            raise RuntimeError(
                "llama-rpc-server binary not found. "
                "Install it with: CMAKE_ARGS='-DGGML_VULKAN=on -DLLAMA_RPC=on' pip install llama-cpp-python\n"
                "Or build llama.cpp from source and ensure llama-rpc-server is in PATH."
            )

        cmd = [binary, "--host", "0.0.0.0", "--port", str(self.rpc_port)]
        logger.info(f"Starting VulkanRpc worker server: {' '.join(cmd)}")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Give the server a moment to start and verify it didn't immediately exit
        time.sleep(1.0)
        if self._proc.poll() is not None:
            stderr = b""
            if self._proc.stderr:
                stderr = self._proc.stderr.read()
            raise RuntimeError(
                f"llama-rpc-server exited immediately (rc={self._proc.returncode}): "
                f"{stderr.decode(errors='replace')}"
            )
        logger.info(f"VulkanRpc worker server running on port {self.rpc_port} (pid={self._proc.pid})")

    def submit(self, task: GenerationTask) -> None:
        # Workers don't handle generation tasks — the coordinator does
        pass

    def step(self) -> Iterable[tuple[TaskId, Chunk | CancelledResponse | FinishedResponse]]:
        # Workers have no inference tasks; just check server health
        if self._proc is not None and self._proc.poll() is not None:
            logger.warning(
                f"VulkanRpc worker server exited unexpectedly (rc={self._proc.returncode})"
            )
        return []

    def close(self) -> None:
        if self._proc is not None:
            logger.info("Stopping VulkanRpc worker server")
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        pass


@dataclass
class VulkanRpcWorkerBuilder(Builder):
    """Builder for non-coordinator RPC worker nodes in a VulkanRpc instance."""

    cancel_receiver: MpReceiver[TaskId]
    _rpc_port: int = field(default=0, init=False)

    def connect(self, bound_instance: BoundInstance) -> None:
        assert isinstance(bound_instance.instance, VulkanRpcInstance)
        self._rpc_port = bound_instance.instance.rpc_port

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        # Workers don't load a model; one synthetic progress event suffices
        assert isinstance(bound_instance.instance, VulkanRpcInstance)
        self._rpc_port = bound_instance.instance.rpc_port
        n_layers = (
            bound_instance.bound_shard.end_layer - bound_instance.bound_shard.start_layer
        )
        yield ModelLoadingResponse(layers_loaded=0, total=max(n_layers, 1))
        logger.info(
            f"VulkanRpc worker ready (rank={bound_instance.bound_shard.device_rank}, "
            f"rpc_port={self._rpc_port})"
        )
        yield ModelLoadingResponse(layers_loaded=n_layers, total=max(n_layers, 1))

    def build(self) -> Engine:
        return VulkanRpcWorkerEngine(
            rpc_port=self._rpc_port,
        )

    def close(self) -> None:
        pass
