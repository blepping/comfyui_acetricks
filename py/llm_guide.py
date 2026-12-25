import math
import operator
from collections.abc import Callable
from enum import auto
from typing import Any, NamedTuple, Self

import torch
import transformers
from comfy.text_encoders import yue2
from tqdm import tqdm

from . import external
from .utils import Blenum, fma, lerp, sigmoid


class LogitsTopK(NamedTuple):
    # Absolute offset.
    frame_offset: int
    # Relative offsets
    f_start: int
    f_end: int
    # TopK indices
    indices: torch.Tensor
    # TopK values
    values: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.indices.shape[0]

    @property
    def last_frame(self):
        return max(0, self.frame_offset + self.f_end - 1)

    def get_batch(self, idx: int) -> Self:
        b_slice = slice(idx, idx + 1)
        return self._replace(indices=self.indices[b_slice], values=self.values[b_slice])

    def clone(self) -> Self:
        return self._replace(indices=self.indices.clone(), values=self.values.clone())

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        copy: bool = False,
    ) -> Self:
        return self._replace(
            indices=self.indices.to(device=device, copy=copy),
            values=self.values.to(device=device, dtype=dtype, copy=copy),
        )


_LFO_OPS: dict[str, Callable[[float, float], float | bool]] = {
    "mul": operator.mul,
    "add": operator.add,
    "sub": operator.sub,
    "div": operator.truediv,
    "floordiv": operator.floordiv,
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ne": operator.ne,
    "gt": operator.gt,
    "ge": operator.ge,
    "neg": lambda _lhs, rhs: -rhs,
    "abs": lambda _lhs, rhs: abs(rhs),
    "set": lambda _lhs, rhs: rhs,
}


class LFOMode(Blenum):
    SINE = auto()
    COSINE = auto()
    TRIANGLE = auto()
    SAW = auto()
    PULSE = auto()

    def __call__(self, value: float, *, duty_cycle: float = 0.5) -> float:
        c = self.__class__
        if self == c.SAW:
            return value
        if self in {c.SINE, c.COSINE}:
            op = math.sin if self == c.SINE else math.cos
            pi2 = math.pi * 2.0
            return fma(op(value * pi2), 0.5, 0.5)
        if self == c.TRIANGLE:
            return fma(abs(value - 0.5), -2.0, 1.0)
        if self == c.PULSE:
            return float(value < duty_cycle)
        raise RuntimeError("Impossible")


class FailMode(Blenum):
    BYPASS = auto()
    ZERO = auto()
    ONE = auto()
    MIN = auto()
    MAX = auto()


class LFOConfig(NamedTuple):
    verbose: bool = False
    frame_offset: int = 0
    frame_start: int | None = None
    frame_end: int | None = None
    strength: float = 1.0

    # Operation for combining the running scale.
    ops: tuple[Callable, ...] = (operator.mul,)

    # One of: sine, triangle, saw, pulse (square/binary)
    waveform: LFOMode = LFOMode.SINE
    # Period in frames.
    period: float = 25.0
    invert: bool = False
    # Only used by the pulse waveform mode.
    duty_cycle: float = 0.5
    # Phase offset in degrees.
    phase: float = 0.0
    power: float = 1.0

    # Behavior when the value is outside of the threshold range.
    # One of: bypass, zero, min (set to min_scale), max (set to max_scale)
    on_fail: FailMode = FailMode.BYPASS
    fail_strength: float = 1.0

    min_scale: float = 0.0
    max_scale: float = 1.0

    # Thresholds are inclusive.
    threshold_low: float | None = None
    threshold_high: float | None = None

    @classmethod
    def build(cls, **kwargs: Any) -> Self:
        fs = frozenset(cls._fields)
        ops = kwargs.pop("ops", ())
        if isinstance(ops, str):
            ops = (ops.strip().lower(),)
        elif not isinstance(ops, (list, tuple)):
            raise TypeError("ops must be a list or tuple or strings or callables")
        else:
            ops = (op.strip().lower() if isinstance(op, str) else op for op in ops)
        ops = tuple(_LFO_OPS.get(op) if isinstance(op, str) else op for op in ops)
        if ops and not all(isinstance(op, Callable) for op in ops):
            raise ValueError(
                "Bad operator definition, must either be callable or a string in the list of supported operators",
            )
        kwargs["ops"] = ops
        mode = kwargs.pop("waveform", None)
        if mode is not None:
            kwargs["waveform"] = LFOMode.build(mode)
        on_fail = kwargs.pop("on_fail", None)
        if on_fail is not None:
            kwargs["on_fail"] = FailMode.build(on_fail)
        kwargs = {k: v for k, v in kwargs.items() if k in fs}
        return cls(**kwargs)

    def apply_ops(self, lhs: float, rhs: float) -> float:
        for op in self.ops:
            rhs = float(op(lhs, rhs))
        return rhs

    def evaluate(self, *, frame: int, scale: float = 1.0) -> float:
        frame = frame + self.frame_offset
        if not (
            self.period > 0
            and self.strength != 0
            and (self.frame_start is None or frame >= self.frame_start)
            and (self.frame_end is None or frame <= self.frame_end)
        ):
            return scale
        t = ((frame / self.period) + (self.phase / (2.0 * math.pi))) % 1.0
        if self.invert:
            t = 1.0 - t
        val = self.waveform(t, duty_cycle=self.duty_cycle)
        val_orig = val
        matched = (self.threshold_low is None or val >= self.threshold_low) and (
            self.threshold_high is None or val <= self.threshold_high
        )
        if not matched:
            fm, fb = FailMode, self.on_fail
            if fb == fm.BYPASS:
                return scale
            if fb == fm.ZERO:
                val = 0.0
            elif fb == fm.ONE:
                val = 1.0
            elif fb == fm.MIN:
                val = self.min_scale
            elif fb == fm.MAX:
                val = self.max_scale
            return lerp(scale, val, self.fail_strength)
        val = self.min_scale + (self.max_scale - self.min_scale) * val
        if self.verbose:
            tqdm.write(
                f"EVAL: frame={frame}, scale={scale:.4f}, t={t:.4f}, val orig={val_orig:.4f}, val={val:.4f}",
            )
        return lerp(scale, self.apply_ops(scale, val), self.strength)


class ScheduleType(Blenum):
    # Passes the value through.
    PASS = auto()
    ONE = auto()
    # Multiplies the value by pi and runs it through the sin function.
    SIN = auto()
    # Same as SIN but uses the cosine function.
    COS = auto()
    SIGMOID = auto()
    TANH = auto()

    def __call__(self, value: float) -> float:
        c = self.__class__
        if self == c.PASS:
            return value
        if self == c.ONE:
            return 1.0
        if self in {c.SIN, c.COS}:
            return (math.sin if self == c.SIN else math.cos)(value * math.pi)
        if self == c.SIGMOID:
            return sigmoid(value)
        if self == c.TANH:
            return math.tanh(value)
        raise RuntimeError("Impossible")


class ScheduleConfig(NamedTuple):
    start_frame: int = 0
    end_frame: int = -1
    strength: float = 1.0

    mode: ScheduleType = ScheduleType.PASS
    # When disabled, other schedules of the same type can also modify the value if they match.
    # Otherwise the first match determines the result.
    last: bool = True
    invert: bool = False
    power: float = 1.0
    # When enabled, runs the input through abs before clamping and input scaling/offset.
    abs: bool = False
    # Applied after input clamping and scaling/offset.
    lfos_in: tuple[LFOConfig, ...] = ()
    # Applied after output clamping and scaling/offset.
    lfos_out: tuple[LFOConfig, ...] = ()

    # Applied before clamping input.
    multiplier_in: float = 1.0
    offset_in: float = 0.0

    # Applied after clamping output.
    multiplier_out: float = 1.0
    offset_out: float = 0.0

    min_value: float | None = 0.0
    max_value: float | None = 1.0

    @classmethod
    def build_lfos(cls, item: Any, label: str) -> tuple[LFOConfig, ...]:
        if item is None or (isinstance(item, (list, tuple)) and not item):
            return ()
        if isinstance(item, (dict, LFOConfig)):
            item = (item,)
        if not (
            isinstance(item, (list, tuple))
            and all(isinstance(val, (dict, LFOConfig)) for val in item)
        ):
            errstr = f"Bad type for {label} parameter, must be a list/tuple of dict or LFOConfig items"
            raise TypeError(errstr)
        return tuple(
            val if isinstance(val, LFOConfig) else LFOConfig.build(**val)
            for val in item
        )

    @classmethod
    def build(cls, **kwargs: Any) -> Self:
        fs = frozenset(cls._fields)
        mode = kwargs.pop("mode", "None")
        if mode is not None:
            kwargs["mode"] = ScheduleType.build(mode)
        kwargs["lfos_in"] = cls.build_lfos(kwargs.pop("lfos_in", None), "lfos_in")
        kwargs["lfos_out"] = cls.build_lfos(kwargs.pop("lfos_out", None), "lfos_out")
        kwargs = {k: v for k, v in kwargs.items() if k in fs}
        return cls(**kwargs)

    def clamp(self, value: float) -> float:
        if self.min_value is not None:
            value = max(self.min_value, value)
        if self.max_value is not None:
            value = min(self.max_value, value)
        return value

    @staticmethod
    def evaluate_lfos(
        *,
        frame: int,
        value: float,
        lfos: tuple[LFOConfig, ...] = (),
    ) -> float:
        if not lfos:
            return value
        for lfo in lfos:
            value = lfo.evaluate(frame=frame, scale=value)
        return value

    def __call__(self, *, frame: int, value: float) -> float | None:
        orig_value = value
        if (
            self.strength == 0
            or frame < self.start_frame
            or (self.end_frame >= 0 and frame > self.end_frame)
        ):
            return None
        if self.abs:
            value = abs(value)
        value = value * self.multiplier_in + self.offset_in
        value = self.evaluate_lfos(frame=frame, value=value, lfos=self.lfos_in)
        value = self.mode(value)
        if self.invert:
            value = (1.0 if self.max_value is None else self.max_value) - value
        value **= self.power
        value = self.clamp(value) * self.multiplier_out + self.offset_out
        value = lerp(orig_value, value, self.strength)
        return self.evaluate_lfos(frame=frame, value=value, lfos=self.lfos_out)


class ScheduleGroupConfig(NamedTuple):
    items: tuple[ScheduleConfig, ...] = ()

    @classmethod
    def build(cls, items: Any) -> Self:
        if items in (None, (), []):
            return cls()
        if isinstance(items, dict):
            items = (items,)
        elif not isinstance(items, (tuple, list)):
            raise TypeError(
                "Bad type for schedule group, must be an object or list/tuple of objects",
            )
        if not all(isinstance(i, dict) for i in items):
            raise TypeError(
                "Bad type for schedule group, must be an object or list/tuple of objects",
            )
        return cls(items=tuple(ScheduleConfig.build(**i) for i in items))

    def __call__(self, *, frame: int, value: float) -> float:
        if not self.items:
            return value
        for item in self.items:
            maybe_value = item(frame=frame, value=value)
            if maybe_value is None:
                continue
            if item.last:
                return maybe_value
            value = maybe_value
        return value


class TopKGuideConfig(NamedTuple):
    # Deciding to apply the guide or not is based on the raw frames without taking
    # offsets or multiplier into account.
    start_frame: int = 0
    end_frame: int = -1

    # Modifies the raw frame into a logical offset which is used to select a guidance item.
    frame_offset: int = 0
    frame_multiplier: float = 1.0

    # Bans the end token when guidance is active when enabled.
    allow_end_token: bool = False

    # Defines a slice for top-K items.
    k_start: int | None = None
    k_end: int | None = None

    # Note that the min/max parameters here control the allowed range of the spread
    # and not the absolute top-K value. If k_start is None or unset or 0 this will be the same.
    k_min: int = 0
    k_max: int = -1

    # If disabled, disables guidance if the spread falls outside the k_min/k_max range.
    k_clamp: bool = True
    k_schedule: ScheduleGroupConfig = ScheduleGroupConfig(items=())

    # Function used for blending top-K logits.
    blend_function: Callable | None = torch.lerp
    # Blend ratio.
    scale: float = 0.5
    scale_schedule: ScheduleGroupConfig = ScheduleGroupConfig(items=())
    # When set, can clamp the scale to the specified min/max. Only useful when applying scheduling
    # or other modifiers like LFOs.
    scale_min: float | None = None
    scale_max: float | None = None
    # Multiplier for logits that aren't in the top-K list.
    unguided_scale: float = 1.0

    # When non-zero, moves the value of the top logit in the guidance to align to
    # the model top logit. At blend 1.0 the top logit in both lists will be equal (if scale is 1.0).
    align_topk_blend: float = 0.0
    # Multiplier on the top logit align target. Setting this to 0.5 would mean at align blend 1.0
    # the top logit in the guidance is equal to half the top model logit.
    align_topk_scale: float = 1.0
    # When disabled, alignment is only allowed to decrease the value of the guidance logits.
    align_topk_allow_up: bool = True
    # When disabled, alignment is only allowed to increase the value of the guidance logits.
    align_topk_allow_down: bool = True
    # ???
    align_topk_full_batch: bool = False
    # When enabled, logits get run through log softmax when applying guidance.
    convert_scores: bool = True
    # When enabled and convert_scores is also turned on, logits will always get run through log softmax.
    always_convert_scores: bool = False
    guide_cond: bool = True
    # Index to insert the guidance processor at. When using CFG (which gets inserted at position 0)
    # you will probably want to set this to 1.
    processor_index: int = 0
    topk_chunks: tuple[LogitsTopK, ...] = ()

    @classmethod
    def build(cls, **kwargs: Any) -> Self:
        fs = frozenset(cls._fields)
        blend_mode = kwargs.pop("blend_mode") if "blend_mode" in kwargs else None
        kwargs["scale_schedule"] = ScheduleGroupConfig.build(
            kwargs.pop("scale_schedule", None),
        )
        kwargs["k_schedule"] = ScheduleGroupConfig.build(
            kwargs.pop("k_schedule", None),
        )
        kwargs = {k: v for k, v in kwargs.items() if k in fs}
        if "blend_function" not in kwargs:
            kwargs["blend_function"] = (
                None if blend_mode is None else external.BLEND_MODES[blend_mode]
            )
        return cls(**kwargs)

    @property
    def last_guide_frame(self) -> int:
        return -1 if not self.topk_chunks else self.topk_chunks[-1].last_frame

    @property
    def eff_start_frame(self):
        return max(0, self.start_frame)

    @property
    def eff_end_frame(self):
        lgf = self.last_guide_frame
        return (
            -1 if lgf < 0 else (lgf if self.end_frame < 0 else min(lgf, self.end_frame))
        )

    def check_frame_match(self, *, frame: int, offset: int) -> bool:
        if frame < self.start_frame or (self.end_frame >= 0 and frame > self.end_frame):
            return False
        sf, ef = self.eff_start_frame, self.eff_end_frame
        return offset >= 0 and sf <= offset <= ef

    def evaluate_lfos(
        self,
        *,
        frame: int,
        value: float,
        lfos: tuple[LFOConfig, ...] = (),
    ) -> float:
        if not lfos:
            return value
        for lfo in lfos:
            value = lfo.evaluate(frame=frame, scale=value)
        return value

    def slice_k(
        self,
        tk_chunk: LogitsTopK,
        *,
        progress: float | None = None,
    ) -> LogitsTopK | None:
        if self.k_max == 0:
            return None
        chunk_k = tk_chunk.values.shape[-1]
        k_start = self.k_start if self.k_start is not None else 0
        k_end = self.k_end if self.k_end is not None else chunk_k
        k_start, k_end = (max(0, min(v, chunk_k)) for v in (k_start, k_end))
        k_spread = k_end - k_start
        if progress is not None:
            k_spread = round(k_spread * progress)
            if self.k_clamp:
                if self.k_min > 0:
                    k_spread = max(self.k_min, k_spread)
                if self.k_max > 0:
                    k_spread = min(self.k_max, k_spread)
            k_end = max(k_start, min(chunk_k, k_start + k_spread))
        if not self.k_clamp and (
            (self.k_min >= 0 and k_spread < self.k_min)
            or (self.k_max > 0 and k_spread > self.k_max)
        ):
            k_spread = 0
        tqdm.write(
            f"\nK schedule: progress={progress}, start={k_start}, end={k_end}, spread={k_spread}",
        )
        if k_start > k_end or k_spread < 1:
            return None
        return tk_chunk._replace(
            values=tk_chunk.values[..., k_start:k_end],
            indices=tk_chunk.indices[..., k_start:k_end],
        )

    def find_chunk(self, *, frame: int, offset: int) -> tuple[LogitsTopK, int] | None:
        if not self.check_frame_match(frame=frame, offset=offset):
            return None
        for tk_chunk in self.topk_chunks:
            chunk_start = tk_chunk.frame_offset + tk_chunk.f_start
            chunk_end = tk_chunk.frame_offset + tk_chunk.f_end
            if chunk_start <= offset < chunk_end:
                return tk_chunk, offset - tk_chunk.frame_offset
        return None


class TopKGuideLogitsProcessor(transformers.LogitsProcessor):
    def __init__(
        self,
        *,
        guide: TopKGuideConfig,
        codec_start: int,
        codec_size: int = 32768,
        end_tokens: tuple[int, ...] = (),
    ):
        super().__init__()
        self.guide = guide
        self.codec_start = codec_start
        self.codec_size = codec_size
        self.end_tokens = end_tokens

    @staticmethod
    def _log_softmax_scores(
        scores: torch.Tensor,
        *,
        shift_min: bool = True,
    ) -> torch.Tensor:
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        if shift_min:
            scores -= scores.min(dim=-1, keepdim=True).values
        return scores

    def _get_progress(
        self,
        *,
        frame: int,
        # Logical frame.
        offset: int,
        schedule: ScheduleGroupConfig | None = None,
    ) -> float:
        if schedule is None:
            return 1.0
        g = self.guide
        sf, ef = g.eff_start_frame, g.eff_end_frame
        if sf < 0 or ef < 0:
            return 1.0
        pct_range = max(0.0, ef - sf)
        progress = (
            max(0.0, min((offset - sf) / pct_range, 1.0)) if pct_range != 0 else 1.0
        )
        return progress if schedule is None else schedule(value=progress, frame=frame)

    def _get_scheduled_scale(self, *, frame: int, offset: int) -> float:
        g = self.guide
        progress = self._get_progress(
            offset=offset,
            frame=frame,
            schedule=g.scale_schedule,
        )
        scale = g.scale * progress
        if g.scale_min is not None:
            scale = max(g.scale_min, scale)
        if g.scale_max is not None:
            scale = min(g.scale_max, scale)
        # print(
        #     f"\nSCHEDULE: progress={progress:.6f}, orig scale={g.scale:.6f}, adjusted scale={scale:.6f}",
        # )
        return scale

    def _align_topk(
        self,
        *,
        b_offset: int,
        codec_scores: torch.Tensor,
        guide_logits: torch.Tensor,
    ) -> torch.Tensor:
        g = self.guide
        if g.align_topk_blend == 0 or not (
            g.align_topk_allow_up or g.align_topk_allow_down
        ):
            return guide_logits
        golden_logit = (
            codec_scores.max()
            if g.align_topk_full_batch
            else codec_scores[b_offset].max()
        ).mul_(g.align_topk_scale)
        max_guide_logit = guide_logits.max()
        align_diff = (golden_logit - max_guide_logit).mul_(g.align_topk_blend)
        if not (g.align_topk_allow_up and g.align_topk_allow_down):
            align_diff = align_diff.clamp_(
                None if g.align_topk_allow_down else 0.0,
                None if g.align_topk_allow_up else 0.0,
            )
        return guide_logits + align_diff

    # Uses in-place ops.
    def _guide(
        self,
        *,
        guide_frame_idx: int,
        scale: float,
        tk_chunk: LogitsTopK,
        codec_scores: torch.Tensor,
    ) -> torch.Tensor:
        g = self.guide
        if g.unguided_scale == 1 and g.blend_function is None:
            return codec_scores
        bf = g.blend_function
        bidx = int(not g.guide_cond)
        if bidx >= codec_scores.shape[0]:
            raise ValueError("Batch offset out of range")
        batch_slice = slice(0 + bidx, 1 + bidx)
        chunk_indexing = (slice(None, 1), guide_frame_idx, ...)
        guide_indices = tk_chunk.indices[chunk_indexing].to(device=codec_scores.device)
        model_logits = codec_scores[batch_slice].gather(-1, guide_indices)
        if bf is None:
            guided_logits = model_logits
        else:
            guide_logits = tk_chunk.values[chunk_indexing].to(codec_scores)
            guide_logits = self._align_topk(
                b_offset=bidx,
                codec_scores=codec_scores,
                guide_logits=guide_logits,
            )
            guided_logits = bf(model_logits, guide_logits, scale)
        if g.unguided_scale != 1.0:
            codec_scores[bidx] *= g.unguided_scale
        codec_scores[bidx].scatter_(-1, guide_indices[0], guided_logits[0])
        return codec_scores

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        g = self.guide
        if not g.guide_cond and scores.shape[0] != 2:
            raise ValueError(
                "guide_cond disabled but there is no uncond to guide (CFG disabled)",
            )
        frame = input_ids.shape[-1]
        # Logical offset.
        offset = max(0, round((frame + g.frame_offset) * g.frame_multiplier))
        maybe_chunk = g.find_chunk(frame=frame, offset=offset)
        if maybe_chunk:
            tk_chunk, guide_frame_idx = maybe_chunk
            k_progress = (
                None
                if g.k_schedule is None
                else self._get_progress(
                    offset=offset,
                    frame=frame,
                    schedule=g.k_schedule,
                )
            )
            tk_chunk = g.slice_k(tk_chunk=tk_chunk, progress=k_progress)
            maybe_chunk = bool(tk_chunk)
        matched = bool(maybe_chunk)
        codec_slice = slice(self.codec_start, self.codec_start + self.codec_size)
        # codec_slice = slice(yue2.CODEC_OFFSET, yue2.CODEC_OFFSET + yue2.CODEC_SIZE)
        scores = scores.clone()
        if g.convert_scores and g.always_convert_scores:
            codec_scores = self._log_softmax_scores(scores[..., codec_slice])
        scale = g.scale
        if matched and g.blend_function is not None:
            # We won't end up here if offset is negative.
            scale = self._get_scheduled_scale(offset=offset, frame=frame)
            if scale == 0:
                matched = False
        if not matched:
            if g.convert_scores and g.always_convert_scores:
                scores[..., codec_slice] = codec_scores
            return scores
        if g.convert_scores and not g.always_convert_scores:
            codec_scores = self._log_softmax_scores(scores[..., codec_slice])
        elif not g.convert_scores:
            codec_scores = scores[..., codec_slice].clone()
        scores[..., codec_slice] = self._guide(
            scale=scale,
            tk_chunk=tk_chunk,
            guide_frame_idx=guide_frame_idx,
            codec_scores=codec_scores,
        )
        if not g.allow_end_token:
            for etid in self.end_tokens:
                scores[..., etid] = -math.inf
                # scores[..., yue2.MUSIC_END] = -math.inf
        return scores
