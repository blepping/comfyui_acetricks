from functools import partial

import torch
import yaml
from comfy import model_management
from comfy.text_encoders.tokenizer import tokenizer_from_json
from comfy_execution.graph import ExecutionBlocker
from tokenizers import AddedToken

from .. import external
from ..llm import LLMSampling, get_token_idxs
from ..llm_aceflash import (
    ACEFlashLLMSampling,
    ACEFlashLLMSamplingState,
    AndersonAcceleration,
    ModelACEFlashLLM,
    aceflash,
)
from ..llm_guide import LogitsTopK, TopKGuideConfig
from ._types import (
    IO,
    OCSNoiseType,
    SonarCustomNoiseType,
    YuE2TokenizerTopKType,
    schema,
)


def get_aceflash_tokenizer(clip: object) -> object:
    clip_tokenizer = clip.tokenizer
    if not isinstance(clip_tokenizer, aceflash.AceMusicFlashTokenizer):
        raise ValueError("CLIP doesn't have a ACEMusicFlash tokenizer")  # noqa: TRY004
    tokenizer_json = (
        clip_tokenizer.tokenizer_data["ace_dit_tokenizer_json"].cpu().numpy().tobytes()
    )

    tokenizer = tokenizer_from_json(tokenizer_json)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != 248070:
        raise ValueError("Bad tokenizer vocabular size")
    tokenizer.add_tokens(
        [
            "<|audio_start|>",
            "<|audio_end|>",
            "<|tts_pad|>",
            AddedToken(content="<tts_text_bos>", special=True),
            AddedToken(content="<tts_text_eod>", special=True),
            AddedToken(content="<tts_text_bos_single>", special=True),
            "<|audio_pad|>",
        ],
    )
    tokenizer.add_tokens([f"<|audio_code_{i}|>" for i in range(32768)])
    return tokenizer


class ACEFlashLLMInferenceNode(IO.ComfyNode):
    _DEFAULT_YAML = """
# Does logit sampling/manipulation in float64. Not much of a performance cost generally.
sampling_dtype: float64

# One of: new
output_mode: new

# Probably only works when generating codes.
stage: music

# Number of times to pass through the looped layer range.
# WARNING: Setting the value to 0 just skips past a big chunk of the model
# which is almost guaranteed to produce very weird results even for uncond.
loops: 2
# If unset or null will use the same value as loops.
# Only applies when using CFG.
loops_negative: null

# Only used when the tokenizer_topk input is connected.
tokenizer_guide_parameters:
    # 25 frames per second. Negative values for start/end mean no restriction.
    start_frame: 0
    end_frame: -1
    frame_offset: 0
    # When disabled, bans the MUSIC_END token there's a guide match.
    allow_end_token: false
    # Linear interpolation by default. You can also try setting this to inject to
    # simply add the guide logits.
    blend_mode: lerp
    # Blend scale for the guide logits.
    scale: 0.5
    scale_schedule: null
    # When set, clamps the minimum scale to this value. Only useful with scheduling.
    scale_min: null
    # When set, clamps the maximum scale to this value. Only useful with scheduling.
    scale_max: null
    # Allows setting a start/end slice for the guide top-K. I.E. you can save the top 200 but
    # only use the top 20 items by leaving start at null (or 0) and setting k_end to 20.
    k_start: null
    k_end: null
    # If k drops below 1 (based on schedule, etc), the guide will be disabled automatically.
    k_min: 0
    # Negative values mean no restriction.
    k_max: -1
    k_schedule: null
    # When non-zero, will align the top guide logit with the YuE2 LLM's logits.
    # At ratio 1.0, the top guide logit will be equal to the top LLM logit.
    align_topk_blend: 0.0
    # Scale factor on the top LLM logit. Only has an effect when align_topk_blend isn't 0.
    align_topk_scale: 1.0
    # When false, only allows scaling down the guide logits.
    align_topk_allow_up: true
    # When false, only allows scaling up the guide logits.
    align_topk_allow_down: true
    # When true, calculates the top logit across the whole batch (cond and uncond).
    align_topk_full_batch: false
    # When enabled will run the logits through log softmax.
    convert_scores: true
    # When enabled, will always run the scores through log softmax.
    always_convert_scores: false
    # If false, will try to guide uncond instead (requires CFG).
    guide_cond: true
    # Position to insert the logits processor. The CFG processor will be at position 0, so
    # you may want to set this to 1 to insert it after.
    processor_index: 0

sampling_parameters:
    seed: 123
    # Does logit sampling/manipulation in float64 by default. I don't recommend
    # going below float32 here and float64 doesn't seem to affect performance noticeably.
    sampling_dtype: float64
    temperature: 1.0
    cfg_scale: 1.0
    # If set, can use blend modes from ComfyUI-bleh
    cfg_blend_mode: null
    # One of diff, cfg, null or wrong. diff blends the CFG difference into cond,
    # cfg does the normal CFG blend and then blends the result with cond.
    # wrong mode reproduces the legacy incorrect behavior (effectively 3.0 - cfg_scale).
    cfg_blend_strategy: null
    # Can be null, probs or logprobs.
    cfg_guidance_space: null
    # When >0, will only apply CFG to those top K items.
    cfg_plausibility_mask_top_k: 0
    # When >= 0, will only that are at least >= that percentage of
    # the highest logit. Be more generous with this than min_p for
    # sampling, something like 0.125 is probably a good place to start.
    # Probably better than the top K approach.
    cfg_plausibility_mask_min_p: -1.0
    # When non-zero will rescale the CFG result variance to match cond by default.
    cfg_variance_rescaling_strength: 0.0
    # When non-zero will rescale the CFG result mean to match cond by default.
    cfg_mean_rescaling_strength: 0.0
    # Rescaling to cond is the safe option. Other options:
    #   uncond, diff, neg_diff, min, max
    cfg_variance_rescaling_target: cond
    cfg_mean_rescaling_target: cond
    # Only applies when using plausibility masking. When set, will reapply the mask
    # again at the very end, causing stuff like variance rescaling to only apply
    # to the masked items.
    cfg_final_remask: true

    top_k: 100
    top_p: 0.95
    min_p: 0.0
    # 0 is disabled. Values above 1.0 penality, non-zero values below it
    # encourage repetition which is probably not what you want.
    repetition_penalty: 1.1
    # Windows count from the beginning if positive, or the end if negative.
    # I.E. -128 means consider at most the last 128 tokens.
    repetition_penalty_window: -500
    # N-grams - sequences of however many tokens.
    no_repeat_ngram_size: 0
    no_repeat_ngram_penalty: -.inf
    no_repeat_ngram_window: -500
    # Starts penalizing when 85% of max tokens is reached
    # not counting the prompt.
    max_tokens_expdecay_factor: 0.85
    # Values above 1.0 penalize.
    max_tokens_expdecay_penalty: 1.01
"""
    _DEFAULT_PROMPT = """<|im_start|>system
# Instruction
Generate audo semantic tokens based on the given conditions:<|im_end|>
<|im_start|>user
# Caption
Your prompt

# Lyric
Your lyrics

# Reference
none
use_abc: false<|im_end|>
<|im_start|>assistant
"""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="ACEFlashLLMInference",
            description="Node for LLM inference ACE Music v1 Flash's LLM model.\nWARNING: In development, will likely be changed.",
            inputs=[
                IO.Clip.Input("clip"),
                IO.Int.Input("minimum_tokens", default=128, min=1, max=32767),
                IO.Int.Input("maximum_tokens", default=8192, min=1, max=32767),
                IO.Int.Input(
                    "verbose_interval",
                    default=0,
                    min=0,
                    tooltip="When set to a value over 0, will dump the current LLM output to the console at that token interval.",
                ),
                IO.String.Input(
                    "llm_prompt",
                    default=cls._DEFAULT_PROMPT,
                    multiline=True,
                    dynamic_prompts=False,
                ),
                IO.String.Input(
                    "yaml_params",
                    default=cls._DEFAULT_YAML,
                    multiline=True,
                    dynamic_prompts=False,
                    tooltip="Parameters that affect sampling, in YAML format.",
                ),
                IO.String.Input(
                    "llm_prompt_negative",
                    multiline=True,
                    dynamic_prompts=False,
                    tooltip="Only has an effect when cfg_scale is set to a value other than 1.0.",
                    optional=True,
                ),
                IO.MultiType.Input(
                    "custom_noise",
                    types=[SonarCustomNoiseType, OCSNoiseType],
                    tooltip="Optional custom noise input for temperature sampling. Can take custom noise inputs from my ComfyUI-Sonar and comfyui_overly_complicated_sampling node packs. Note: You will probably want to use a noise factor around 0.4 to 0.6 and also make sure that the noise is normalized. This will not work well with noise samplers that care about the sigma.",
                    optional=True,
                ),
                YuE2TokenizerTopKType.Input(
                    "tokenizer_topk",
                    tooltip="If supplied, will guide sampling using tokenizer logits.",
                    optional=True,
                ),
            ],
            outputs=[IO.String.Output()],
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: object,
        minimum_tokens: int,
        maximum_tokens: int,
        verbose_interval: int,
        llm_prompt: str,
        yaml_params: str,
        llm_prompt_negative: str | None = None,
        custom_noise: object | None = None,
        tokenizer_topk: tuple[LogitsTopK, ...] | None = None,
    ) -> IO.NodeOutput:
        external.ensure_blend_modes()
        params = yaml.safe_load(yaml_params)
        if not isinstance(params, dict):
            raise TypeError("yaml_params must be a YAML object")
        output_mode = params.pop("output_mode", "new").strip().lower()
        if output_mode not in {"new", "full", "from_abc", "from_music"}:
            raise ValueError("Bad output mode")
        sampling_params = params.get("sampling_parameters", {})
        loop_depth = int(params.pop("loops", 2))
        loop_depth_negative = params.pop("loops_negative", loop_depth)
        stage = params.pop("stage", "music")
        model_params = params.pop("model_params", None)
        if model_params is not None and not isinstance(model_params, dict):
            raise TypeError("Bad type for model_params block, must be a dict")
        override_dtype = None
        if model_params is None:
            model_params = {}
            aa_param = {}
            aa_negative_param = {}
        else:
            override_dtype = model_params.pop("override_dtype", None)
            if isinstance(override_dtype, str):
                override_dtype = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }.get(override_dtype.strip().lower())
            else:
                override_dtype = None
            aa_param = model_params.pop("aa", {})
            if not isinstance(aa_param, dict):
                raise TypeError("model_params.aa key must be a YAML object if present")
            aa_negative_param = model_params.pop("aa", {})
            if not isinstance(aa_negative_param, dict):
                raise TypeError(
                    "model_params.aa_negative key must be a YAML object if present",
                )
        aa = AndersonAcceleration.build(**aa_param)
        aa_negative = AndersonAcceleration.build(**aa_negative_param)
        guide_config = (
            None
            if not tokenizer_topk
            else params.pop("tokenizer_guide_parameters", None)
        )
        if guide_config is not None and not isinstance(guide_config, dict):
            raise TypeError(
                "tokenizer_guide_parameters must be a YAML object or null if supplied",
            )
        tokenizer_guide = (
            None
            if guide_config is None
            else TopKGuideConfig.build(**guide_config)._replace(
                topk_chunks=tokenizer_topk,
            )
        )
        minimum_tokens, maximum_tokens = (
            min(minimum_tokens, maximum_tokens),
            max(minimum_tokens, maximum_tokens),
        )
        tokenizer = get_aceflash_tokenizer(clip)
        tokens = tokenizer.encode(llm_prompt).ids

        hidden_cfg_cond = True
        hidden_cfg_scale = 1.0
        cfg_scale = sampling_params.get("cfg_scale", 1.0)
        if cfg_scale != 1 and llm_prompt_negative == "":
            llm_prompt_negative = None
        if not hidden_cfg_cond and cfg_scale == 1:
            raise ValueError(
                "Disabling hidden_cfg_cond with cfg_scale==1 doesn't make sense",
            )
        using_cfg = cfg_scale != 1 or hidden_cfg_scale != 1
        if using_cfg:
            if llm_prompt_negative is None and loop_depth_negative in (
                loop_depth,
                None,
            ):
                raise ValueError(
                    "Must provide negative prompt when cfg_scale is not 1.0 and negative branch loop depth is unset or same as positive",
                )
            tokens_neg = (
                tokens[:]
                if llm_prompt_negative is None
                else tokenizer.encode(llm_prompt_negative).ids
            )
        else:
            tokens_neg = None
        clip_metadata = {
            # FIXME: This probably isn't doing anything.
            "cfg_scale": 2.0 if using_cfg else 1.0,
            "max_tokens": maximum_tokens,
            "prefix": [(t, 1.0) for t in tokens],
        }
        clip.load_model(clip_metadata)
        csm = clip.cond_stage_model
        csm.set_clip_options(
            {
                "execution_device": clip.patcher.load_device,
                "execution_dtype": override_dtype,
            },
        )
        model_params |= {
            "override_dtype": override_dtype,
            "stage": stage,
            "loop_depth": loop_depth,
            "loop_depth_negative": loop_depth_negative,
            "aa": aa,
            "aa_negative": aa_negative,
        }
        llm_sampler = ACEFlashLLMSampling(
            verbose_interval=verbose_interval,
            tokenizer=tokenizer,
            model=csm,
            llm_class=partial(ModelACEFlashLLM, **model_params),
            state_class=partial(
                ACEFlashLLMSamplingState,
                tokenizer_guide=tokenizer_guide,
                stage=stage,
                custom_noise=None if custom_noise is None else custom_noise.clone(),
                **sampling_params,
            ),
        )
        output_tokens = llm_sampler(
            ids=[tokens] if tokens_neg is None else [tokens, tokens_neg],
            min_tokens=minimum_tokens,
            max_tokens=maximum_tokens,
        )[0]
        # if output_mode != "new":
        #     output_tokens = [*tokens, *output_tokens]
        #     if output_mode != "full":
        #         start_idx = get_token_idxs(
        #             output_tokens,
        #             yue2.ABC_START if output_mode == "from_abc" else yue2.MUSIC_START,
        #         )[0]
        #         if start_idx is None:
        #             errstr = f"Output mode is {output_mode} but start token of that type missing"
        #             raise RuntimeError(errstr)
        #         output_tokens = output_tokens[start_idx + 1 :]

        decoded_outputs = tokenizer.decode(output_tokens)
        return IO.NodeOutput(decoded_outputs)
