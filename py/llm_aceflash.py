from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import torch
from comfy import model_management, model_prefetch, ops
from comfy import utils as comfy_utils
from comfy.model_state import ModelState
from comfy.text_encoders import ace_music_flash as aceflash
from comfy.text_encoders.llama import KVCacheModel, rope_matrix
from comfy.text_encoders.qwen35 import Qwen35
from torch.nn import functional as F  # noqa: N812

from . import llm
from .llm_guide import TopKGuideLogitsProcessor


class _AceBranch:
    def __init__(
        self,
        *,
        lm: torch.nn.Module,
        prefix: Sequence[int],
        layers: list,
        capacity: int,
        device: torch.device,
        dtype: torch.dtype,
        enable_graphs: bool = True,
    ):
        self.lm = lm
        self.device = device
        self.dtype = dtype
        self.prefix = list(prefix)
        self.layers = layers
        self.capacity = capacity
        self.device = device
        self.dtype = dtype
        self.enable_graphs = enable_graphs
        self.state = ModelState()
        self.cache = KVCacheModel(
            Qwen35.init_layer_caches(lm.config, layers, 1, capacity, device, dtype),
        ).load(self.state, device)
        positions = torch.arange(capacity, device=device)[None]
        self.rotary = rope_matrix(lm.compute_freqs_cis(positions, device))
        self.buffers = lm.init_decode_buffers(1, device, dtype, len(layers))
        self.decode_token = torch.empty((1, 1), device=device, dtype=torch.long)
        self.head_input = torch.empty_like(self.buffers[0])
        self.logits = torch.empty((1, aceflash.VOCAB), device=device, dtype=dtype)

    @property
    def index(self) -> int:
        return self.cache.caches[0].index

    def prefill(self) -> None:
        tokens = torch.tensor([self.prefix], dtype=torch.long, device=self.device)
        self.head_input.copy_(
            self.lm.step(
                tokens, self.layers, self.cache.caches, self.rotary, self.buffers
            ),
        )

    def decode(self, token_id: int) -> None:
        self.decode_token.fill_(token_id)
        use_graph_scope = self.enable_graphs and model_prefetch.malloc_graph_enabled(
            self.device,
        )
        with (
            model_prefetch.malloc_graph_scope(self.device)
            if use_graph_scope
            else nullcontext()
        ):
            self.head_input.copy_(
                self.lm.step(
                    self.decode_token,
                    self.layers,
                    self.cache.caches,
                    self.rotary,
                    self.buffers,
                ),
            )

    def release(self) -> None:
        self.state.release()


class ModelACEFlashLLM:
    def __init__(
        self,
        *,
        model: object,
        stage: str = "music",
        loop_depth: int = 2,
        loop_depth_negative: int | None = None,
        execution_dtype: torch.dtype | None = None,
        pad_token: int | None = None,
        eos_token: int | None = None,
        device: torch.device | str | None = None,
        enable_graphs: bool = True,
    ):
        if stage not in {"plan", "abc", "music"}:
            errstr = f"Unsupported ACE Music Flash stage: {stage!r}"
            raise ValueError(errstr)
        self.model = model
        self.lm = model.lm
        self.stage = stage
        self.loop_depth = max(0, int(loop_depth))
        self.loop_depth_negative = (
            self.loop_depth
            if loop_depth_negative is None or loop_depth_negative < 0
            else int(loop_depth_negative)
        )
        self.enable_graphs = enable_graphs
        self.pad_token = pad_token if pad_token is not None else aceflash.STOPS[0]
        self.eos_token = eos_token if eos_token is not None else aceflash.STOPS[1]
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device(model.execution_device)
        )
        if execution_dtype is None:
            self.dtype = (
                torch.bfloat16
                if model_management.should_use_bf16(self.device)
                else torch.float32
            )
        else:
            self.dtype = execution_dtype
        self.reset()

    def reset(self) -> None:
        for branch in getattr(self, "branches", ()):
            branch.release()
        self.branches: list[_AceBranch] = []
        self.logits: torch.Tensor | None = None
        self.music_ids: torch.Tensor | None = None
        self.music_head: torch.Tensor | None = None
        model_prefetch.cleanup_prefetch_queues()

    def _init_music_head(self) -> None:
        if self.stage != "music":
            return
        self.music_ids = torch.cat(
            (
                torch.tensor(aceflash.STOPS, dtype=torch.long, device=self.device),
                torch.arange(
                    aceflash.MUSIC_START,
                    aceflash.VOCAB,
                    dtype=torch.long,
                    device=self.device,
                ),
            ),
        )
        self.music_head = self.lm.embed_tokens(self.music_ids, out_dtype=self.dtype)

    def _compute_logits(self, branch: _AceBranch) -> None:
        if self.stage == "music":
            branch.logits.fill_(-torch.inf)
            branch.logits[:, self.music_ids] = F.linear(
                branch.head_input,
                self.music_head,
            ).squeeze(1)
            return

        # Keep head outside malloc_graph_scope; prefetch handles dynamic VRAM offloading.

        queue = model_prefetch.make_prefetch_queue(
            [self.lm.embed_tokens],
            self.device,
            {"prefetch_dynamic_vbars": True},
        )

        def _head():
            with ops.CastBiasWeightContext(
                self.lm.embed_tokens,
                branch.head_input,
                offloadable=True,
            ) as (weight, _):
                if self.stage == "abc":
                    branch.logits.fill_(-torch.inf)
                    branch.logits[:, : aceflash.STOPS[0]] = F.linear(
                        branch.head_input,
                        weight[: aceflash.STOPS[0]],
                    ).squeeze(1)
                else:
                    branch.logits.copy_(F.linear(branch.head_input, weight).squeeze(1))

        model_prefetch.prefetch_queue_pop(
            queue,
            self.device,
            self.lm.embed_tokens,
            self.dtype,
            core=_head,
            enable_graph=False,
            malloc_scope="head",
        )
        model_prefetch.prefetch_queue_pop(queue, self.device, None, malloc_scope="head")

    def _gather_logits(self) -> torch.Tensor:
        if len(self.branches) == 1:
            self.logits.copy_(self.branches[0].logits)
        else:
            for idx, branch in enumerate(self.branches):
                self.logits[idx : idx + 1].copy_(branch.logits)
        return self.logits

    def prepare(
        self,
        ids: Sequence[Sequence[int]],
        *,
        min_tokens: int = 1,
        max_tokens: int = 8192,
        reset_state: bool = True,
    ) -> None:
        if reset_state:
            self.reset()
        prefixes = [list(pfx) for pfx in ids]
        if len(prefixes) not in {1, 2}:
            raise ValueError(
                "ACE Music Flash supports 1 (no CFG) or 2 (CFG: cond, uncond) prefixes",
            )
        if any(not pfx for pfx in prefixes):
            raise ValueError("ACE Music Flash prefixes must be non-empty")

        max_pos = self.lm.initial_state.num_embeddings
        max_prefix = max(len(pfx) for pfx in prefixes)
        if max_prefix >= max_pos:
            raise ValueError("ACE Music Flash prompt exceeds the loop position table")
        capacity = min(max_prefix + max(1, max_tokens), max_pos)

        layers = [
            *self.lm.layers[:8],
            *list(self.lm.layers[8:16]) * self.loop_depth,
            *self.lm.layers[16:],
        ]
        if len(prefixes) > 1 and self.loop_depth_negative != self.loop_depth:
            layers_negative = [
                *self.lm.layers[:8],
                *list(self.lm.layers[8:16]) * self.loop_depth_negative,
                *self.lm.layers[16:],
            ]
        else:
            layers_negative = layers
        self._init_music_head()
        self.logits = torch.empty(
            (len(prefixes), aceflash.VOCAB),
            device=self.device,
            dtype=torch.float32,
        )
        self.branches = [
            _AceBranch(
                lm=self.lm,
                prefix=pfx,
                layers=layers if bidx == 0 else layers_negative,
                capacity=capacity,
                device=self.device,
                dtype=self.dtype,
                enable_graphs=self.enable_graphs,
            )
            for bidx, pfx in enumerate(prefixes)
        ]
        for branch in self.branches:
            branch.prefill()
            self._compute_logits(branch)

    def __call__(
        self,
        ids: Sequence[Sequence[int]],
        *,
        min_tokens: int = 1,
        max_tokens: int = 8192,
        reset_state: bool = True,
    ):
        self.prepare(
            ids,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            reset_state=reset_state,
        )
        try:
            while True:
                next_tokens = yield self._gather_logits()
                if not next_tokens:
                    break
                if any(b.index >= b.capacity for b in self.branches):
                    break
                token_id = next_tokens[0][0]
                for branch in self.branches:
                    branch.decode(token_id)
                    self._compute_logits(branch)
        finally:
            self.reset()


class ACEFlashLLMSampling(llm.LLMSampling):
    def __init__(
        self,
        *,
        stage: str = "music",
        stop_token_ids: Sequence[int] = aceflash.STOPS,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.stage = stage
        self.stop_token_ids = set(stop_token_ids)

    def __call__(
        self,
        ids: list[list[int]],
        *,
        execution_dtype: torch.dtype | None = None,
        min_tokens: int = 0,
        max_tokens: int = 2048,
        progress: bool = True,
        split_at_eos: bool = True,
    ):
        if not ids:
            return []

        llm_inst = self.llm_class(
            model=self.model,
            execution_dtype=execution_dtype,
        )
        state = self.state_class(
            device=llm_inst.device,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )
        llm_gen = llm_inst(ids, max_tokens=max_tokens, min_tokens=min_tokens)
        progress_bar = comfy_utils.ProgressBar(max_tokens) if progress else None
        step_iter = (
            comfy_utils.model_trange(
                max_tokens,
                desc=f"ACE Flash {self.stage} sampling",
            )
            if progress
            else range(max_tokens)
        )
        output_tokens: list[list[int]] | None = None
        next_tokens = None

        try:
            for step in step_iter:
                model_management.throw_exception_if_processing_interrupted()
                logits = llm_gen.send(next_tokens)
                out_batch_size = (
                    logits.shape[0] // 2 if state.cfg_scale != 1 else logits.shape[0]
                )
                if output_tokens is None:
                    output_tokens = [[] for _ in range(out_batch_size)]
                tokens = state.filter_and_sample(output_tokens, logits)
                tokens = self.token_output(
                    step=step,
                    tokens=tokens,
                    current_tokens=output_tokens,
                )
                token = tokens[0]
                if token in self.stop_token_ids:
                    if not split_at_eos:
                        output_tokens[0].append(token)
                    break
                output_tokens[0].append(token)
                if self.stage == "plan" and token == aceflash.THINK_END:
                    break
                if (
                    self.stage == "abc"
                    and self.tokenizer is not None
                    and "</abc>"
                    in self.tokenizer.decode(
                        output_tokens[0][-8:],
                        skip_special_tokens=False,
                    )
                ):
                    break
                next_tokens = [[token]]
                if progress_bar:
                    progress_bar.update_absolute(step + 1)
        except StopIteration:
            pass
        finally:
            llm_gen.close()

        return output_tokens or []


class ACEFlashLLMSamplingState(llm.CustomNoiseLLMSamplingState):
    def __init__(self, *args: Any, **kwargs: Any):
        self.stage = kwargs.pop("stage", "music")
        tokenizer_guide = kwargs.pop("tokenizer_guide", None)
        if self.stage in {"plan", "music"} and "eos_token_id" not in kwargs:
            kwargs["eos_token_id"] = aceflash.STOPS[1]
        elif self.stage == "abc" and "eos_token_id" not in kwargs:
            kwargs["eos_token_id"] = None
        super().__init__(*args, **kwargs)
        if self.stage != "music":
            return
        self.logits_processors.insert(
            1,
            llm.BiasTokenIdsLogitsProcessor(
                ranges=(
                    (aceflash.MUSIC_START, aceflash.VOCAB - 1),
                    (aceflash.STOPS[1], aceflash.STOPS[1]),
                    (aceflash.STOPS[0], aceflash.STOPS[0]),
                ),
            ),
        )
        if tokenizer_guide is not None:
            self.logits_processors.insert(
                tokenizer_guide.processor_index,
                TopKGuideLogitsProcessor(
                    guide=tokenizer_guide,
                    codec_start=aceflash.MUSIC_START,
                    codec_size=aceflash.VOCAB - aceflash.MUSIC_START,
                    end_tokens=tuple(aceflash.STOPS),
                ),
            )
