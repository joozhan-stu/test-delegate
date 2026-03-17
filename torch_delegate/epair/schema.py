import dataclasses
from typing import Any


@dataclasses.dataclass
class EpairManifest:
    version: int
    backend_name: str
    total_nodes: int
    converted_nodes: int


@dataclasses.dataclass
class EpairContents:
    manifest: EpairManifest
    ep_json: dict[str, Any]
