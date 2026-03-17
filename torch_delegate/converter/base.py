import dataclasses
from abc import ABC, abstractmethod
from typing import Any

import torch


@dataclasses.dataclass
class NodeIR:
    op_type: str
    attrs: dict[str, Any]


class NodeIRConverter(ABC):
    @abstractmethod
    def is_node_supported(self, node: torch.fx.Node) -> bool: ...

    @abstractmethod
    def convert_node(self, node: torch.fx.Node) -> NodeIR | None: ...
