import json

from torch.export.pt2_archive import PT2ArchiveReader
import torch.export.pt2_archive.constants as C

from .schema import EpairContents, EpairManifest

_MANIFEST_PATH = "epair_manifest.json"


class EpairReader:
    def read(self, archive_path: str) -> EpairContents:
        with PT2ArchiveReader(archive_path) as reader:
            manifest = EpairManifest(**json.loads(reader.read_string(_MANIFEST_PATH)))
            ep_json = json.loads(reader.read_string(C.MODELS_FILENAME_FORMAT.format("model")))
        return EpairContents(manifest=manifest, ep_json=ep_json)
