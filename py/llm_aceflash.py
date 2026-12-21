from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, NamedTuple, Self

import torch
from comfy import model_management, model_prefetch, ops
from comfy import utils as comfy_utils
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.model_state import ModelState
from comfy.text_encoders import ace_music_flash as aceflash
from comfy.text_encoders.llama import KVCacheModel, rope_matrix
from comfy.text_encoders.qwen35 import Qwen35
from torch.nn import functional as F  # noqa: N812
from tqdm import tqdm

from . import llm
from .llm_guide import TopKGuideLogitsProcessor


class AndersonHistoryItem(NamedTuple):
    valid: torch.Tensor
    x: torch.Tensor
    g: torch.Tensor
    f: torch.Tensor


class AndersonAccelerationResult(NamedTuple):
    x_next: torch.Tensor | None = None
    jump_ratio: torch.Tensor | None = None
    clamped: torch.Tensor | None = None
    active_count: torch.Tensor | None = None


class AndersonAcceleration(NamedTuple):
    # 0 = off, 1 = Aitken/secant, 2..5 = AA(m)
    memory: int = 0
    # 1.0 = full AA, <1 = damped, >1 = over-relaxed
    beta: float = 1.0
    # first core pass index where AA can fire (>= 2)
    start: int = 2
    # scale-invariant Tikhonov regularization
    reg: float = 1e-06
    # max jump ratio relative to ||f|| (0 = off)
    safeguard: float = 5.0
    # clear history if ||f|| grows by > ratio (0 = off)
    restart_ratio: float = 2.0
    # apply AA jump after last core pass before coda
    apply_final: bool = True

    # Mutates history and history item tensors in-place.
    def update_history(
        self,
        *,
        hist: deque[AndersonHistoryItem],
        x_in: torch.Tensor,
        g: torch.Tensor,
        f: torch.Tensor,
        f_norm: torch.Tensor,
        true_flag: torch.Tensor,
        prev_f_norm: torch.Tensor | None = None,
    ) -> None:
        if self.restart_ratio > 0.0 and prev_f_norm is not None:
            keep = torch.isfinite(f_norm).bitwise_and_(
                f_norm <= (prev_f_norm * self.restart_ratio),
            )
            for hitem in hist:
                hitem.valid.bitwise_and_(keep)
        hist.append(
            AndersonHistoryItem(
                valid=true_flag.clone(),
                x=x_in,
                g=g,
                f=f,
            ),
        )

    def step(
        self,
        hist: deque[AndersonHistoryItem],
        *,
        solve_dtype: torch.dtype = torch.float64,
        return_metrics: bool = False,
    ) -> AndersonAccelerationResult:
        beta, reg, safeguard = self.beta, self.reg, self.safeguard
        k = len(hist) - 1
        df = torch.stack([hist[i + 1].f - hist[i].f for i in range(k)], dim=1).to(
            solve_dtype,
        )
        f_last = hist[-1].f.to(solve_dtype)
        g_last = hist[-1].g.to(solve_dtype)

        # Active difference columns (both endpoints must belong to the current restart segment).
        col_mask = torch.stack(
            tuple(hist[i].valid & hist[i + 1].valid for i in range(k)),
        ).to(solve_dtype)
        active_count = col_mask.sum()
        active = active_count > 0

        df *= col_mask
        gram = df.T @ df
        scale = (gram.diagonal().sum().div_(active_count.clamp_min(1.0))).clamp_min_(
            1e-30,
        )
        # Active columns get scale-invariant Tikhonov shift; inactive columns get diagonal 1.0 -> gamma=0.
        diag_shift = (col_mask * reg).mul_(scale).add_(1.0 - col_mask)
        gram += torch.diag(diag_shift)
        rhs = df.T @ f_last

        if gram.device.type in ("cuda", "cpu"):
            gamma, info = torch.linalg.solve_ex(gram, rhs, check_errors=False)
            valid = (active & (info == 0)).bitwise_and_(torch.isfinite(gamma).all())
        else:
            # MPS fallback (solve_ex may be unavailable).
            try:
                gamma = torch.linalg.solve(gram, rhs)
                valid = active & torch.isfinite(gamma).all()
            except torch.linalg.LinAlgError:
                gamma, valid = rhs.new_zeros(k), active.new_zeros(())

        gamma = torch.where(valid, gamma, torch.zeros_like(gamma))
        dg = (
            torch.stack(tuple(hist[i + 1].g - hist[i].g for i in range(k)), dim=1)
            .to(solve_dtype)
            .mul_(col_mask)
        )
        if beta == 1.0:
            x_next = dg @ gamma
            x_next = torch.sub(g_last, x_next, out=x_next)
        else:
            dx = (
                torch.stack(tuple(hist[i + 1].x - hist[i].x for i in range(k)), dim=1)
                .to(solve_dtype)
                .mul_(col_mask)
            )
            x_aa = dx @ gamma
            x_aa = torch.sub(hist[-1].x.to(solve_dtype), x_aa, out=x_aa)
            g_aa = dg @ gamma
            g_aa = torch.sub(g_last, g_aa, out=g_aa)
            x_next = g_aa.sub_(x_aa).mul_(beta).add_(x_aa)

        valid &= torch.isfinite(x_next).all()
        x_next = torch.where(valid, x_next, g_last)

        if safeguard > 0.0:
            res_norm = torch.linalg.vector_norm(f_last)
            jump_vec = x_next - g_last
            jump_norm = torch.linalg.vector_norm(jump_vec)
            limit = res_norm * safeguard
            clamped = (
                (jump_norm > limit).bitwise_and_(jump_norm > 0).bitwise_and_(valid)
            )
            scale_back = torch.where(
                clamped,
                limit / jump_norm.clamp_min_(1e-30),
                jump_norm.new_ones(()),
            )
            x_next = jump_vec.mul_(scale_back).add_(g_last)
        else:
            res_norm = None
            clamped = valid.new_zeros(())

        if not return_metrics:
            return AndersonAccelerationResult(x_next=x_next)

        if res_norm is None:
            res_norm = torch.linalg.vector_norm(f_last)
        jump_ratio = torch.linalg.vector_norm(x_next - g_last).div_(
            res_norm.clamp_min_(1e-30),
        )
        jump_ratio = torch.where(valid, jump_ratio, torch.zeros_like(jump_ratio))
        return AndersonAccelerationResult(
            x_next=x_next,
            jump_ratio=jump_ratio,
            clamped=clamped,
            active_count=active_count.to(torch.long),
        )


DEFAULT_ANDERSON_ACCELERATION = AndersonAcceleration()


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
        self.logits = torch.full(
            (1, aceflash.VOCAB),
            -torch.inf,
            device=device,
            dtype=dtype,
        )

    @property
    def index(self) -> int:
        return self.cache.caches[0].index

    def prefill(self) -> None:
        tokens = torch.tensor([self.prefix], dtype=torch.long, device=self.device)
        self.head_input.copy_(
            self.lm.step(
                tokens,
                self.layers,
                self.cache.caches,
                self.rotary,
                self.buffers,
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

    def decode_custom(
        self,
        token_id: int,
        *,
        aa: AndersonAcceleration,
        step_idx: int,
        branch_idx: int,
        trace: bool = False,
        fp32_master: bool = False,
    ) -> list[dict[str, float]]:
        lm = self.lm
        caches = self.cache.caches
        layers = self.layers
        device = self.device
        dtype = self.dtype
        start = caches[0].index
        length = 1
        use_graph = (
            self.enable_graphs
            and not trace
            and model_prefetch.malloc_graph_enabled(device)
        )

        self.decode_token.fill_(token_id)
        positions = torch.arange(start, start + length, device=device)[None]
        width = 8 if self.buffers[2] >= 8 else 1
        visits = list(zip(layers, caches, strict=True))
        groups = [visits[i : i + width] for i in range(0, len(visits), width)]
        modules = [
            tuple(m for layer, kv in group for m in (layer, kv.storage))
            for group in groups
        ]
        core_starts = range(8, len(visits) - 8, 8)
        core_ends = range(15, len(visits) - 8, 8)
        last_core_end = core_ends[-1] if core_ends else -1
        write = anchor = norm = None
        eps = 1e-6

        use_aa = aa.memory > 0 and len(core_starts) >= 3
        max_hist = aa.memory + 1
        solve_dtype = torch.float64 if device.type != "mps" else torch.float32
        ahist: deque[AndersonHistoryItem] = deque(maxlen=max_hist)
        true_flag = torch.ones((), dtype=torch.bool, device=device)
        x_in: torch.Tensor | None = None
        x_master: torch.Tensor | None = None
        prev_g: torch.Tensor | None = None
        prev_delta: torch.Tensor | None = None
        prev_f_norm: torch.Tensor | None = None
        records: list[dict[str, float]] = []

        def update_records(
            *,
            step_idx: int,
            branch_idx: int,
            pass_idx: int,
            x_in: torch.Tensor,
            g: torch.Tensor,
            aa_result: AndersonAccelerationResult | None = None,
        ) -> None:
            nonlocal prev_delta
            if not trace or prev_g is None or anchor is None or norm is None:
                return
            delta = g - prev_g
            d_norm = torch.linalg.vector_norm(delta).item()
            h_norm = torch.linalg.vector_norm(prev_g).item()
            res_rel = (
                f_norm
                / torch.linalg.vector_norm(x_in).clamp_min_(
                    eps,
                )
            ).item()
            rel_step = d_norm / max(eps, h_norm)
            cos_state = F.cosine_similarity(
                g[None],
                prev_g[None],
            ).item()
            anc = anchor[0, 0]
            anc_n = norm[0, 0]
            d_par = (delta * anc).sum() / anc_n * anc
            perp_frac = torch.linalg.vector_norm(
                delta - d_par,
            ).item() / max(eps, d_norm)
            aa_jump_t, aa_clamped_t, aa_k_t = (
                (
                    aa_result.jump_ratio,
                    aa_result.clamped,
                    aa_result.active_count,
                )
                if aa_result is not None
                else (None, None, None)
            )
            rec = {
                "step": step_idx,
                "branch": branch_idx,
                "pass": pass_idx,
                "res": res_rel,
                "rel_step": rel_step,
                "cos_state": cos_state,
                "perp_frac": perp_frac,
                "cos_vel": float("nan"),
                "vel_ratio": float("nan"),
                "aa_k": int(aa_k_t.item()) if aa_k_t is not None else 0,
                "aa_jump": aa_jump_t.item() if aa_jump_t is not None else 0.0,
                "aa_clamped": bool(aa_clamped_t.item())
                if aa_clamped_t is not None
                else False,
            }
            if prev_delta is not None:
                pd_norm = prev_delta.norm().clamp_min_(eps).item()
                rec["cos_vel"] = F.cosine_similarity(
                    delta[None],
                    prev_delta[None],
                ).item()
                rec["vel_ratio"] = d_norm / pd_norm
            records.append(rec)
            prev_delta = delta

        try:
            with (
                model_prefetch.malloc_graph_scope(device)
                if use_graph
                else nullcontext()
            ):
                initial = lm.initial_state(positions, out_dtype=dtype)
                x = lm.embed_tokens(self.decode_token, out_dtype=dtype)
                freqs = self.rotary[:, :, start : start + length]
                hidden, rotation, _, loop_input = self.buffers
                hidden.copy_(x)
                rotation.copy_(freqs)
                loop_input.copy_(initial)
                x, freqs, initial = hidden, rotation, loop_input
                attn = optimized_attention_for_device(
                    device,
                    mask=False,
                    small_input=True,
                )
                queue = model_prefetch.make_prefetch_queue(
                    modules,
                    device,
                    {"prefetch_dynamic_vbars": True},
                )

                def inject(visit: int) -> None:
                    nonlocal write, anchor, norm
                    first = visit == 8
                    src = (
                        initial if first else (x_master if x_master is not None else x)
                    )
                    if first:
                        write = lm.projection(x).mul_(
                            ops.cast_to_input(
                                lm.scale,
                                x,
                                copy=False,
                            ),
                        )
                        anchor = write.float()
                        norm = anchor.square().sum(-1, keepdim=True).clamp_min_(eps)
                    value = (src * ops.cast_to_input(lm.decay, x, copy=False)).float()
                    torch.add(
                        (
                            value
                            - (value * anchor).sum(-1, keepdim=True) / norm * anchor
                        ).to(dtype=dtype),
                        write,
                        out=x,
                    )

                for segment, group in enumerate(groups):
                    visit = segment * width
                    visit_end = visit + len(group) - 1
                    if visit in core_starts:
                        with (
                            model_prefetch.pause_malloc_graph()
                            if use_graph
                            else nullcontext()
                        ):
                            inject(visit)
                    for _, kv in group:
                        kv.prepare(length)

                    def core(group=group) -> None:
                        for layer, kv in group:
                            with kv.cast(device):
                                layer(x, None, freqs, attn, kv)

                    model_prefetch.prefetch_queue_pop(
                        queue,
                        device,
                        group[0][1].storage,
                        dtype,
                        core=core,
                        enable_graph=use_graph,
                        malloc_scope="block",
                    )
                    for _, kv in group:
                        kv.advance(length)

                    if visit_end in core_ends and (use_aa or trace):
                        with (
                            model_prefetch.pause_malloc_graph()
                            if use_graph
                            else nullcontext()
                        ):
                            pass_idx = (visit_end - 15) // 8
                            is_last = visit_end == last_core_end
                            g = x[0, 0].to(dtype=torch.float32, copy=True)
                            aa_result = None

                            if x_in is None:
                                x_in = prev_g = g
                            else:
                                f = g - x_in
                                f_norm = torch.linalg.vector_norm(f)

                                if use_aa:
                                    aa.update_history(
                                        hist=ahist,
                                        true_flag=true_flag,
                                        x_in=x_in,
                                        f=f,
                                        g=g,
                                        f_norm=f_norm,
                                        prev_f_norm=prev_f_norm,
                                    )
                                    if (
                                        len(ahist) >= 2
                                        and pass_idx >= aa.start
                                        and (not is_last or aa.apply_final)
                                    ):
                                        aa_result = aa.step(
                                            ahist,
                                            solve_dtype=solve_dtype,
                                            return_metrics=trace,
                                        )
                                        x.copy_(
                                            aa_result.x_next.to(dtype=dtype).view_as(x),  # ty: ignore[missing-union-attribute]
                                        )
                                        if fp32_master and aa_result.x_next is not None:
                                            x_in = aa_result.x_next
                                            x_master = x_in.view_as(x)
                                        else:
                                            x_in = x[0, 0].to(
                                                dtype=torch.float32,
                                                copy=True,
                                            )
                                        aa_result = aa_result._replace(x_next=None)
                                    else:
                                        x_in = g
                                else:
                                    x_in = g
                                prev_f_norm = f_norm
                                update_records(
                                    step_idx=step_idx,
                                    branch_idx=branch_idx,
                                    pass_idx=pass_idx,
                                    x_in=x_in,
                                    g=g,
                                    aa_result=aa_result,
                                )
                                del aa_result
                                prev_g = g

                model_prefetch.prefetch_queue_pop(
                    queue,
                    device,
                    None,
                    malloc_scope="block",
                )
                self.head_input.copy_(lm.norm(x[:, -1:]))
        finally:
            x_master = write = anchor = norm = None

        return records


class ModelACEFlashLLM:
    def __init__(
        self,
        *,
        model: object,
        stage: str = "music",
        loop_depth: int = 2,
        loop_depth_negative: int | None = None,
        execution_dtype: torch.dtype | None = None,
        override_dtype: torch.dtype | None = None,
        pad_token: int | None = None,
        eos_token: int | None = None,
        device: torch.device | str | None = None,
        enable_graphs: bool = True,
        aa_memory: int = 0,
        aa_beta: float = 1.0,
        aa_start: int = 2,
        aa_reg: float = 1e-6,
        aa_safeguard: float = 5.0,
        aa_restart_ratio: float = 2.0,
        # apply AA jump after last core pass before coda
        aa_apply_final: bool = True,
        # also accelerate CFG negative branch
        aa_negative: bool = True,
        aa_fp32_master: bool = True,
        # 0 = off; e.g. 25 = trace every 25th decode token
        trace_interval: int = 0,
        # cap how many tokens get logged per generation
        trace_max_steps: int = 6,
        trace_log: bool = True,
    ):
        execution_dtype = override_dtype or execution_dtype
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
        self.aa = AndersonAcceleration(
            memory=max(0, int(aa_memory)),
            beta=float(aa_beta),
            start=max(2, int(aa_start)),
            reg=max(0.0, float(aa_reg)),
            safeguard=max(0.0, float(aa_safeguard)),
            restart_ratio=max(0.0, float(aa_restart_ratio)),
            apply_final=bool(aa_apply_final),
        )
        self.aa_negative = bool(aa_negative)
        self.aa_fp32_master = bool(aa_fp32_master)
        self.trace_interval = max(0, int(trace_interval))
        self.trace_max_steps = max(0, int(trace_max_steps))
        self.trace_log = trace_log
        self.loop_traces: list[dict[str, float]] = []
        self._traced_steps = 0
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
        batch = len(prefixes)
        if not (0 < batch <= 2):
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
        if batch > 1 and self.loop_depth_negative != self.loop_depth:
            layers_negative = [
                *self.lm.layers[:8],
                *list(self.lm.layers[8:16]) * self.loop_depth_negative,
                *self.lm.layers[16:],
            ]
        else:
            layers_negative = layers
        self._init_music_head()
        self.logits = torch.full(
            (batch, aceflash.VOCAB),
            -torch.inf,
            device=self.device,
            dtype=self.dtype,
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
        self.loop_traces = []
        self._traced_steps = 0
        decode_step = 0
        try:
            while True:
                next_tokens = yield self._gather_logits()
                if not next_tokens:
                    break
                if any(b.index >= b.capacity for b in self.branches):
                    break
                token_id = next_tokens[0][0]
                do_trace = (
                    self.trace_interval > 0
                    and (decode_step % self.trace_interval) == 0
                    and (
                        self.trace_max_steps == 0
                        or self._traced_steps < self.trace_max_steps
                    )
                    and len(self.branches[0].layers) > 24  # need >= 2 core passes
                )
                for bidx, branch in enumerate(self.branches):
                    branch_aa = self.aa.memory > 0 and (bidx == 0 or self.aa_negative)
                    if do_trace or branch_aa:
                        recs = branch.decode_custom(
                            token_id,
                            step_idx=decode_step,
                            branch_idx=bidx,
                            trace=do_trace,
                            aa=self.aa if branch_aa else DEFAULT_ANDERSON_ACCELERATION,
                            fp32_master=self.aa_fp32_master,
                        )
                        if do_trace:
                            self.loop_traces.extend(recs)
                            if self.trace_log:
                                self._log_trace(decode_step, bidx, recs)
                    else:
                        branch.decode(token_id)
                    self._compute_logits(branch)
                if do_trace:
                    self._traced_steps += 1
                decode_step += 1
        finally:
            self.reset()

    def _log_trace(
        self,
        step_idx: int,
        branch_idx: int,
        records: list[dict[str, float]],
    ) -> None:
        if not records:
            return
        label = "cond" if branch_idx == 0 else "uncond"
        lines = [
            f"[ACEFlash loop trace] step={step_idx} branch={label} dtype={self.dtype}",
        ]
        for r in records:
            cv = f"{r['cos_vel']:+.3f}" if r["cos_vel"] == r["cos_vel"] else "  n/a "
            vr = (
                f"{r['vel_ratio']:.3f}" if r["vel_ratio"] == r["vel_ratio"] else " n/a "
            )
            aa = (
                f"  aa(k={r['aa_k']})={r['aa_jump']:.2f}x{'*' if r['aa_clamped'] else ''}"
                if r["aa_k"] > 0
                else ""
            )
            lines.append(
                f"  pass {r['pass']:2d}: res={r['res']:.2e}  rel={r['rel_step']:.2e}  "
                f"cos_s={r['cos_state']:.4f}  perp={r['perp_frac']:.3f}  "
                f"cos_v={cv}  |dv|r={vr}{aa}",
            )
        tqdm.write("\n".join(lines))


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
                tokens = state.filter_and_sample(
                    past_ids=output_tokens,
                    logits=logits,
                    step=step,
                )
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
