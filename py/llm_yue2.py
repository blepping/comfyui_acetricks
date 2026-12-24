from collections.abc import Callable, Sequence
from typing import Any

import torch
from comfy import model_management, model_prefetch
from comfy.text_encoders import yue2
from comfy.text_encoders.llama import FixedKV, rope_matrix

from . import llm
from .llm_guide import TopKGuideLogitsProcessor


class ModelYuE2LLM:
    def __init__(
        self,
        *,
        model: object,
        execution_dtype: torch.dtype | None = None,
        pad_token: int | None = None,
        eos_token: int | None = None,
        device: torch.device | str | None = None,
        hidden_cfg_blend_function: Callable = torch.lerp,
        hidden_cfg_scale: float = 1.0,
        hidden_cfg_cond: bool = True,
        hidden_cfg_renorm: bool = True,
        logits_cfg_scale: float = 1.0,
    ):
        self.model = model
        self.logits_cfg_scale = logits_cfg_scale
        self.hidden_cfg_cond = hidden_cfg_cond
        self.hidden_cfg_scale = hidden_cfg_scale
        self.hidden_cfg_renorm = hidden_cfg_renorm
        self.hidden_cfg_blend_function = hidden_cfg_blend_function
        special_tokens = getattr(model, "special_tokens", {})
        self.pad_token = 0
        self.eos_token = (
            eos_token if eos_token is not None else special_tokens.get("eos")
        )
        self.device = model.execution_device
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
        self.kv_cache = None
        self.attention_mask = None
        self.logits = None

    # Referenced from ComfyUI.
    def prefill(
        self,
        ids: Sequence[Sequence[int]],
        *,
        capacity: int | None = None,
        raw_result: bool = False,
    ) -> tuple:
        if not isinstance(ids, (tuple, list)):
            ids = tuple(tuple(i) for i in ids)
        if not ids or any(not i for i in ids):
            raise ValueError("ids list or entry is empty")
        prefix_lengths = tuple(map(len, ids))
        max_prefix_len = max(prefix_lengths)
        need_mask = any(pl != max_prefix_len for pl in prefix_lengths)
        if capacity is None:
            capacity = max_prefix_len
        batch = len(ids)
        tt = torch.zeros((batch, max_prefix_len), device=self.device, dtype=torch.int64)
        if need_mask:
            mask = tt.new_ones((batch, capacity))
            for bidx, plen in enumerate(prefix_lengths):
                mask[bidx, : max_prefix_len - plen] = 0
            attention_mask = mask[:, :max_prefix_len]
            position_ids = attention_mask.cumsum(-1).sub_(1).relu_()
        else:
            attention_mask = mask = position_ids = None
        for bidx, plen in enumerate(prefix_lengths):
            tt[bidx, -plen:] = tt.new_tensor(ids[bidx])
        lm = self.model.model
        kv_cache = lm.init_kv_cache(batch, capacity, self.device, self.dtype)
        output = lm(
            tt,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=kv_cache,
            dtype=self.dtype,
        )
        if raw_result:
            return *output, mask
        return lm.lm_head(output[0][:, -1]), output[2], mask

    def prepare(
        self,
        ids: Sequence[Sequence[int]],
        *,
        min_tokens: int = 1,  # noqa: ARG002
        max_tokens: int = 32767,
        reset_state: bool = True,
    ) -> None:
        if reset_state:
            self.reset()
        prefixes = [list(pfx) for pfx in ids]
        if len(prefixes) not in {1, 2}:
            raise ValueError("We only support 1 or 2 (CFG) prefixes here")
        self.prefixes = prefixes
        max_pfx = max(len(pfx) for pfx in prefixes)
        self.max_prefix = max_pfx
        logits, kv_cache, mask = self.prefill(
            prefixes,
            capacity=max_pfx + max_tokens,
        )
        self.attention_mask = mask
        self.kv_cache = kv_cache
        self.logits = logits

    def hidden_cfg(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.hidden_cfg == 1 or hidden.shape[0] != 2:
            return hidden
        # cond at idx 0, uncond at idx 1
        aidx, bidx = (1, 0) if self.hidden_cfg_cond else (0, 1)
        guided = self.hidden_cfg_blend_function(
            hidden[aidx : aidx + 1],
            hidden[bidx : bidx + 1],
            self.hidden_cfg_scale,
        )
        if self.hidden_cfg_renorm:
            guided = self.model.model.norm(guided)
        if self.logits_cfg_scale == 1:
            return guided
        hidden[bidx].copy_(guided[0])
        return hidden

    def __call__(
        self,
        ids: Sequence[Sequence[int]],
        *,
        min_tokens: int = 1,
        max_tokens: int = 32776,
        reset_state: bool = True,
    ):
        device = self.device
        dtype = self.dtype
        self.prepare(
            ids,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            reset_state=reset_state,
        )
        if self.logits is None:
            raise RuntimeError
        fixed_kv = isinstance(self.kv_cache[0], FixedKV)
        step = 0
        decode_tokens = torch.empty(
            (len(self.prefixes), 1),
            device=device,
            dtype=torch.long,
        )
        positions = torch.tensor(
            [[len(p)] for p in self.prefixes],
            device=device,
            dtype=torch.long,
        )
        model = self.model.model
        # Decoder inputs and rotary tensors must keep their addresses across graph replays.
        if fixed_kv:
            decode_buffers = (
                torch.empty(
                    (len(self.prefixes), 1, model.config.hidden_size),
                    device=device,
                    dtype=dtype,
                ),
                rope_matrix(model.compute_freqs_cis(positions, device)),
            )
        else:
            decode_buffers = None
        use_attn_mask = self.attention_mask is not None and not fixed_kv
        mask = self.attention_mask
        hidden_cfg = self.hidden_cfg_scale
        cfg_cond = not self.hidden_cfg_cond

        try:
            while True:
                next_tokens = yield (
                    self.logits if self.logits_cfg_scale != 1 else self.logits[:1]
                )
                if not next_tokens:
                    break

                decode_tokens.fill_(next_tokens[0][0])
                if use_attn_mask:
                    mask = self.attention_mask[:, : self.max_prefix + step + 1]
                if fixed_kv:
                    model_prefetch.malloc_graph_begin(device)
                output = model(
                    decode_tokens,
                    past_key_values=self.kv_cache,
                    dtype=dtype,
                    position_ids=positions,
                    attention_mask=mask,
                    decode_buffers=decode_buffers,
                )
                self.kv_cache, hidden = output[2], output[0].squeeze(1)
                del output
                hidden = self.hidden_cfg(hidden)
                # if hidden_cfg != 1:
                #     hidden_guided = self.hidden_cfg_blend_function(
                #         hidden[1 if cfg_cond else 0][None],
                #         hidden[0 if cfg_cond else 1][None],
                #         hidden_cfg,
                #     )
                #     if self.hidden_cfg_renorm:
                #         hidden_guided = model.norm(hidden_guided)
                #     if self.logits_cfg_scale != 1:
                #         hidden = torch.cat(
                #             (hidden_guided, hidden[1][None])
                #             if cfg_cond
                #             else (hidden[0][None], hidden_guided),
                #             dim=0,
                #         )
                #     else:
                #         hidden = hidden_guided
                #     del hidden_guided
                logits = model.lm_head(hidden)
                self.logits.copy_(logits)
                # if logits.shape[0] < self.logits.shape[0]:
                #     self.logits[:1].copy_(logits[0])
                #     if logits.shape[0] == 1 and self.logits.shape[0] == 2:
                #         self.logits[1:2].copy_(logits[0])
                # else:
                #     self.logits.copy_(logits)
                # self.logits.copy_(model.lm_head(hidden))
                del hidden, logits
                if fixed_kv:
                    model_prefetch.malloc_graph_end()
                positions += 1
                step += 1
        finally:
            model_prefetch.cleanup_prefetch_queues()


class YuE2LLMSamplingState(llm.CustomNoiseLLMSamplingState):
    def __init__(self, *args: Any, **kwargs: Any):
        audio_only = kwargs.pop("audio_only", None)
        tokenizer_guide = kwargs.pop("tokenizer_guide", None)
        super().__init__(*args, **kwargs)
        if audio_only is not None:
            if audio_only:
                start_id, end_id = (
                    yue2.CODEC_OFFSET,
                    yue2.CODEC_OFFSET + yue2.CODEC_SIZE - 1,
                )
            else:
                start_id, end_id = 0, 151642
            self.logits_processors.insert(
                1,
                llm.BiasTokenIdsLogitsProcessor(
                    ranges=(
                        (self.eos_token_id, self.eos_token_id),
                        (start_id, end_id),
                    ),
                ),
            )
        if tokenizer_guide is not None:
            self.logits_processors.insert(
                tokenizer_guide.processor_index,
                TopKGuideLogitsProcessor(
                    guide=tokenizer_guide,
                    codec_start=yue2.CODEC_OFFSET,
                    codec_size=yue2.CODEC_SIZE,
                    end_tokens=(yue2.MUSIC_END,),
                ),
            )
