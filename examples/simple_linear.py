"""Minimal usage example: export a model to .epair and inspect the manifest."""

import tempfile
import os

import torch

from torch_delegate import export_to_epair, load_epair


class SimpleModel(torch.nn.Module):
    def forward(self, x, y):
        z = torch.mm(x, y)
        return torch.abs(z)


def main():
    model = SimpleModel()
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)

    ep = torch.export.export(model, (x, y))

    with tempfile.NamedTemporaryFile(suffix=".epair", delete=False) as f:
        path = f.name

    try:
        export_to_epair(ep, path)
        print(f"Written to: {path}")

        contents = load_epair(path)
        print(contents.manifest)

        nodes = contents.ep_json["graph_module"]["graph"]["nodes"]
        print(f"\nGraph nodes ({len(nodes)} total):")
        for node in nodes:
            target = node.get("target", "?")
            ir = node.get("ascend_ir")
            if ir:
                print(f"  {target}  ->  ascend_ir: {ir}")
            else:
                print(f"  {target}")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    main()
