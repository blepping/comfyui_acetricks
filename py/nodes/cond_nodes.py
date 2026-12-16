import torch
from comfy_api.latest import IO

from ..utils import audio_codes_to_string
from ._types import ConditioningACELyrics, schema

SPLIT_KEYS = ("conditioning_lyrics", "lyrics_strength", "audio_codes")


class SplitOutLyricsNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="CondSplitOutLyrics",
            description="Allows splitting out lyrics and lyrics strength from ACE-Step CONDITIONING objects. Note that you will only be able to join it back again if it is the same shape.",
            inputs=[
                IO.Conditioning.Input("conditioning"),
                IO.Boolean.Input("add_fake_pooled", default=True),
            ],
            outputs=[IO.Conditioning.Output(), ConditioningACELyrics.Output()],
        )

    @classmethod
    def execute(cls, *, conditioning: dict, add_fake_pooled: bool) -> IO.NodeOutput:
        tags_result, lyrics_result = [], []
        for cond_t, cond_d_ in conditioning:
            cond_d = cond_d_.copy()
            split_d = {k: cond_d.pop(k) for k in SPLIT_KEYS if k in cond_d}
            if add_fake_pooled and cond_d.get("pooled_output") is None:
                cond_d["pooled_output"] = cond_t.new_zeros(1, 1)
                split_d["pooled_ouput"] = None
            tags_result.append([cond_t.clone(), cond_d])
            lyrics_result.append(split_d)
        return IO.NodeOutput(tags_result, lyrics_result)


class JoinLyricsNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="CondJoinLyrics",
            description="Allows joining CONDITIONING_ACE_LYRICS back into CONDITIONING. Will overwrite any lyrics that exist. Must be the same shape as the conditioning the lyrics were split from.",
            inputs=[
                IO.Conditioning.Input("conditioning_tags"),
                ConditioningACELyrics.Input("conditioning_lyrics"),
                IO.Combo.Input(
                    "mode",
                    options=["matching", "add_missing"],
                    default="matching",
                ),
                IO.Float.Input(
                    "start_time",
                    default=0.0,
                    max=1.0,
                    min=0.0,
                    step=0.001,
                ),
                IO.Float.Input(
                    "end_time",
                    default=1.0,
                    max=1.0,
                    min=0.0,
                    step=0.001,
                ),
            ],
            outputs=[IO.Conditioning.Output()],
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning_tags: list,
        conditioning_lyrics: list,
        mode: str,
        start_time: float,
        end_time: float,
    ) -> IO.NodeOutput:
        ct_len, cl_len = len(conditioning_tags), len(conditioning_lyrics)
        if mode == "add_missing":
            if not cl_len:
                raise ValueError("conditioning_lyrics must have at least one item")
            conditioning_lyrics = (
                conditioning_lyrics + [conditioning_lyrics[-1]] * (ct_len - cl_len)
            )[:ct_len]
        elif ct_len != cl_len:
            errstr = (
                f"Different lengths for tags {ct_len} vs conditioning lyrics {cl_len}"
            )
            raise ValueError(errstr)
        result = [
            [
                cond_t.clone(),
                cond_d
                | {
                    k: v.clone()
                    if isinstance(v, torch.Tensor)
                    else (v.copy() if hasattr(v, "copy") else v)
                    for k, v in cond_l.items()
                    if mode != "add_missing" or k not in cond_d
                }
                if cond_d.get("start_percent", 0.0) >= start_time
                and cond_d.get("end_percent", 1.0) <= end_time
                else cond_d.copy(),
            ]
            for (cond_t, cond_d), cond_l in zip(
                conditioning_tags,
                conditioning_lyrics,
                strict=False,
            )
        ]
        return IO.NodeOutput(result)


class EncodeLyricsNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="EncodeLyrics",
            display_name="ACETricks EncodeLyrics (ACE 1.0)",
            description="Encode lyrics for ACE-Step 1.0",
            inputs=[
                IO.Clip.Input("clip"),
                IO.Float.Input(
                    "lyrics_strength",
                    default=1.0,
                    max=100.0,
                    min=0.0,
                    step=0.01,
                ),
                IO.String.Input(
                    "lyrics",
                    multiline=True,
                    dynamic_prompts=True,
                ),
            ],
            outputs=[ConditioningACELyrics.Output()],
        )

    @classmethod
    def execute(cls, *, clip, lyrics_strength: float, lyrics: str) -> IO.NodeOutput:
        conditioning = clip.encode_from_tokens_scheduled(
            clip.tokenize("", lyrics=lyrics),
        )
        lyrics_result = [
            {
                "conditioning_lyrics": cond[1]["conditioning_lyrics"],
                "lyrics_strength": lyrics_strength,
            }
            for cond in conditioning
        ]
        return IO.NodeOutput(lyrics_result)


class CondExtractAudioCodesNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="CondExtractAudioCodes",
            description="Allows extracting audio codes from ACE-Step 1.5, ACE v1 Music Flash and YuE2 conditioning. Returns a list which can be manipulated with other list-aware nodes (if there are multiple conditioning items).",
            inputs=[
                IO.Conditioning.Input("conditioning"),
                IO.Combo.Input(
                    "output_mode",
                    options=[
                        "tokens",
                        "integers_commasep",
                        "integers_spacesep",
                        "json",
                    ],
                    default="tokens",
                    tooltip="tokens - Outputs a sequence of <|audio_code_123|> tokens.\nintegers_commasep - outputs a sequence of comma-separated integers.\nintegers_commasep - outputs a sequence of space-delimited integers.\njson - same as integers_commasep except it will add square brackets around the result to turn it into a valid JSON (or Python) list.",
                ),
            ],
            outputs=[IO.String.Output(is_output_list=True)],
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: dict,
        output_mode: str,
    ) -> IO.NodeOutput:
        if output_mode not in {
            "tokens",
            "integers_commasep",
            "integers_spacesep",
            "json",
        }:
            raise ValueError("Bad output mode")
        codes_items = (
            cond[1]["audio_codes"]
            for cond in conditioning
            if len(cond) > 1 and isinstance(cond[1], dict) and "audio_codes" in cond[1]
        )
        codes_items = (
            (ci[None] if ci.ndim < 2 else ci).detach().cpu().tolist()
            for ci in codes_items
            if isinstance(ci, torch.Tensor)
            and ci.numel()
            and ci.ndim in (1, 2)
            and not ci.is_floating_point()
        )
        codes_items = tuple(ci for bi in codes_items for ci in bi)
        if not all(
            ci and isinstance(ci, (list, tuple)) and all(isinstance(c, int) for c in ci)
            for ci in codes_items
        ):
            raise TypeError("Unexpected format for audio_codes key.")
        result = [
            audio_codes_to_string(
                audio_codes=ci,
                output_mode=output_mode,
            )
            for ci in codes_items
        ]
        return IO.NodeOutput(result)
