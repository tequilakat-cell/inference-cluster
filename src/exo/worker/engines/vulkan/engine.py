"""Vulkan inference engine backed by llama-cpp-python.

Targets ARM SBCs with Mali-G610 (RK3588: Khadas Edge 2, Orange Pi 5 Plus)
and any Linux system with a Vulkan-capable GPU. Uses GGUF model format.
"""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, BinaryIO

from exo.api.types import CompletionTokensDetails, PromptTokensDetails, Usage
from exo.shared.types.chunks import Chunk, ErrorChunk, TokenChunk
from exo.shared.types.common import ModelId
from exo.shared.types.tasks import (
    GenerationTask,
    TaskId,
    TextGeneration,
)
from exo.shared.types.worker.runner_response import CancelledResponse, FinishedResponse
from exo.utils.channels import MpReceiver, WouldBlock
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Engine
from exo.worker.runner.bootstrap import logger

if TYPE_CHECKING:
    from llama_cpp import Llama  # pyright: ignore[reportMissingModuleSource]


@dataclass
class VulkanEngine(Engine):
    llm: "Llama"
    model_id: ModelId
    cancel_receiver: MpReceiver[TaskId]
    _cancelled_tasks: set[TaskId] = field(default_factory=set)
    _pending: deque[TextGeneration] = field(default_factory=deque)
    _current_task: TextGeneration | None = None
    _current_iter: object | None = None  # llama_cpp streaming generator
    _prompt_tokens: int = 0
    _completion_tokens: int = 0

    def _drain_cancels(self) -> None:
        try:
            while True:
                task_id = self.cancel_receiver.receive_nowait()
                self._cancelled_tasks.add(task_id)
        except (WouldBlock, Exception):
            pass

    def warmup(self) -> None:
        try:
            logger.info("Vulkan engine warming up with a small test generation")
            for _ in self.llm(  # pyright: ignore[reportOperatorIssue]
                "Hello",
                max_tokens=1,
                stream=True,
            ):
                break
            logger.info("Vulkan engine warmup complete")
        except Exception as e:
            logger.warning(f"Vulkan warmup failed (non-fatal): {e}")

    def submit(self, task: GenerationTask) -> None:
        assert isinstance(task, TextGeneration), (
            f"VulkanEngine only supports TextGeneration, got {type(task)}"
        )
        self._pending.append(task)

    def step(self) -> Iterable[tuple[TaskId, Chunk | CancelledResponse | FinishedResponse]]:
        self._drain_cancels()
        results: list[tuple[TaskId, Chunk | CancelledResponse | FinishedResponse]] = []

        # Start a new task if nothing is active
        if self._current_task is None and self._pending:
            task = self._pending.popleft()
            if self.should_cancel(task.task_id):
                results.append((task.task_id, CancelledResponse()))
                return results

            messages = [
                {"role": msg.role, "content": str(msg.content)}
                for msg in task.task_params.input
            ]
            try:
                self._prompt_tokens = sum(
                    len(self.llm.tokenize(msg["content"].encode()))  # pyright: ignore[reportArgumentType]
                    for msg in messages
                )
            except Exception:
                self._prompt_tokens = 0

            self._completion_tokens = 0
            self._current_task = task
            try:
                self._current_iter = self.llm.create_chat_completion(  # pyright: ignore[reportAttributeAccessIssue]
                    messages=messages,  # pyright: ignore[reportArgumentType]
                    max_tokens=task.task_params.max_output_tokens or 2048,
                    temperature=task.task_params.temperature if task.task_params.temperature is not None else 0.7,
                    top_p=task.task_params.top_p if task.task_params.top_p is not None else 0.95,
                    top_k=task.task_params.top_k if task.task_params.top_k is not None else 40,
                    stream=True,
                )
            except Exception as e:
                logger.opt(exception=e).warning(f"Failed to start Vulkan generation for {task.task_id}")
                results.append((task.task_id, ErrorChunk(model=self.model_id, error_message=str(e))))
                results.append((task.task_id, FinishedResponse()))
                self._current_task = None
                self._current_iter = None
                return results

        if self._current_task is None or self._current_iter is None:
            return results

        task = self._current_task

        if self.should_cancel(task.task_id):
            self._current_task = None
            self._current_iter = None
            results.append((task.task_id, CancelledResponse()))
            return results

        try:
            chunk = next(self._current_iter)  # pyright: ignore[reportArgumentType]
            choice = chunk["choices"][0]  # pyright: ignore[reportIndexIssue]
            delta = choice.get("delta", {})
            text: str = delta.get("content") or ""
            finish_reason = choice.get("finish_reason")
            self._completion_tokens += 1

            fr_mapped = None
            if finish_reason == "stop":
                fr_mapped = "stop"
            elif finish_reason == "length":
                fr_mapped = "length"

            usage: Usage | None = None
            if finish_reason is not None:
                usage = Usage(
                    prompt_tokens=self._prompt_tokens,
                    completion_tokens=self._completion_tokens,
                    total_tokens=self._prompt_tokens + self._completion_tokens,
                    prompt_tokens_details=PromptTokensDetails(),
                    completion_tokens_details=CompletionTokensDetails(),
                )

            token_chunk = TokenChunk(
                model=self.model_id,
                text=text,
                token_id=0,
                usage=usage,
                finish_reason=fr_mapped,
            )
            results.append((task.task_id, token_chunk))

            if finish_reason is not None:
                results.append((task.task_id, FinishedResponse()))
                self._current_task = None
                self._current_iter = None

        except StopIteration:
            results.append((task.task_id, FinishedResponse()))
            self._current_task = None
            self._current_iter = None
        except Exception as e:
            logger.opt(exception=e).warning(f"Vulkan step error for {task.task_id}")
            results.append((task.task_id, ErrorChunk(model=self.model_id, error_message=str(e))))
            results.append((task.task_id, FinishedResponse()))
            self._current_task = None
            self._current_iter = None

        return results

    def close(self) -> None:
        self._current_task = None
        self._current_iter = None
        self._pending.clear()
        try:
            del self.llm
        except AttributeError:
            pass

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        # Disaggregated prefill not supported for Vulkan backend
        pass
