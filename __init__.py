from comfy_api.latest import IO, ComfyExtension
from typing_extensions import override

from .py.nodes import _get_node_list


class ACETricksExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return await _get_node_list()


async def comfy_entrypoint() -> ACETricksExtension:
    return ACETricksExtension()
