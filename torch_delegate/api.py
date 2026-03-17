from torch.export import ExportedProgram

from .converter.stub import AscendGEStubConverter
from .epair.writer import EpairWriter
from .epair.reader import EpairReader
from .epair.schema import EpairContents


def export_to_epair(ep: ExportedProgram, output_path: str) -> None:
    EpairWriter(AscendGEStubConverter()).write(ep, output_path)


def load_epair(archive_path: str) -> EpairContents:
    return EpairReader().read(archive_path)
