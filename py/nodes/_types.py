from typing import Any

from comfy_api.latest import IO

from ..llm_guide import LogitsTopK
from ..utils import GlobalProjection


@IO.comfytype(io_type="ACE15_LM_HINTS")
class ACE15LMHints:
    Type = dict[str, Any]

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


@IO.comfytype(io_type="CONDITIONING_ACE_LYRICS")
class ConditioningACELyrics:
    Type = list[dict[str, Any]]

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


@IO.comfytype(io_type="ACE15_GLOBAL_PROJECTION")
class ACE15GlobalProjection:
    Type = GlobalProjection

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


@IO.comfytype(io_type="YUE2_TOKENIZER_TOPK")
class YuE2TokenizerTopKType:
    Type = tuple[LogitsTopK, ...]

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


@IO.comfytype(io_type="SONAR_CUSTOM_NOISE")
class SonarCustomNoiseType:
    Type = object

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


@IO.comfytype(io_type="OCS_NOISE")
class OCSNoiseType:
    Type = object

    class Input(IO.Input):
        def __init__(self, id: str, **kwargs: Any):  # noqa: A002
            super().__init__(id, **kwargs)

    class Output(IO.Output):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)


def schema(*, node_id: str, category: str | None = None, **kwargs: Any) -> IO.Schema:
    return IO.Schema(
        node_id=f"ACETricks {node_id}",
        category="audio/acetricks" if category is None else category,
        **kwargs,
    )
