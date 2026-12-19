from ._types import IO
from .ace15_nodes import (
    Ace15AudioCodesToLatentNode,
    Ace15CompressDuplicateAudioCodesNode,
    Ace15GetGlobalProjectionNode,
    Ace15LatentToAudioCodesNode,
    Ace15LMHintsToLatentForVisualizationNode,
    EmptyAce15LatentFromConditioningNode,
    ModelPatchAce15Use4dLatentNode,
    RawTextEncodeAce15Node,
    TextEncodeAce15Node,
)
from .aceflash_nodes import ACEFlashLLMInferenceNode
from .audio_nodes import (
    AudioAsLatentNode,
    AudioBlendNode,
    AudioFromBatchNode,
    AudioLevelsNode,
    LatentAsAudioNode,
    MonoToStereoNode,
    SetAudioDtypeNode,
    WaveformNode,
)
from .cond_nodes import (
    CondExtractAudioCodesNode,
    EncodeLyricsNode,
    JoinLyricsNode,
    SplitOutLyricsNode,
)
from .latent_nodes import (
    SilentLatentNode,
    SqueezeUnsqueezeLatentDimensionNode,
    VisualizeLatentNode,
)
from .llm_nodes import Ace15LLMInferenceNode
from .misc_nodes import CutAudioCodesNode, MaskNode, TimeOffsetNode
from .yue2_nodes import (
    LoadYuE2TokenizerAudioEncoderNode,
    RawTextEncodeYuE2Node,
    YuE2AudioToCodesNode,
    YuE2LLMInferenceNode,
)


async def _get_node_list() -> list[type[IO.ComfyNode]]:
    return [
        Ace15AudioCodesToLatentNode,
        Ace15CompressDuplicateAudioCodesNode,
        Ace15GetGlobalProjectionNode,
        Ace15LatentToAudioCodesNode,
        Ace15LLMInferenceNode,
        Ace15LMHintsToLatentForVisualizationNode,
        ACEFlashLLMInferenceNode,
        AudioAsLatentNode,
        AudioBlendNode,
        AudioFromBatchNode,
        AudioLevelsNode,
        JoinLyricsNode,
        SplitOutLyricsNode,
        CondExtractAudioCodesNode,
        CutAudioCodesNode,
        EmptyAce15LatentFromConditioningNode,
        EncodeLyricsNode,
        LatentAsAudioNode,
        LoadYuE2TokenizerAudioEncoderNode,
        MaskNode,
        ModelPatchAce15Use4dLatentNode,
        MonoToStereoNode,
        RawTextEncodeAce15Node,
        RawTextEncodeYuE2Node,
        SetAudioDtypeNode,
        SilentLatentNode,
        SqueezeUnsqueezeLatentDimensionNode,
        TextEncodeAce15Node,
        TimeOffsetNode,
        VisualizeLatentNode,
        WaveformNode,
        YuE2AudioToCodesNode,
        YuE2LLMInferenceNode,
    ]
