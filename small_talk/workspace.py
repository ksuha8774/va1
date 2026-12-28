"""Adapter for the existing preparation and training workspaces."""
from pathlib import Path

from infrastructure.domain_profiles import DomainProfile
from infrastructure.schema_workspace import SchemaDataWorkspace, SchemaTrainingWorkspace, sha256
from small_talk.data import ARTIFACTS, fingerprint, load_negatives, load_schema


class SmallTalkProfile(DomainProfile):
    def __init__(self, root):
        root = Path(root).resolve()
        # A synthetic workspace key cannot collide with a DomainRegistry ID.
        super().__init__(root, "@small-talk", root / "small_talk/schema.py")

    def load(self):
        frames, _, labels, content = load_schema(self.schema)
        return frames, content, {"name": "Small Talk", "ner_entities": [], "labels": labels}

    def configured_models(self):
        return {}

    def dictionary_hash(self):
        path = self.schema.with_name("negatives.py")
        return sha256(path) if path.is_file() else None

    @property
    def preparation_dir(self):
        return self.root / "runs/small_talk/preparations"

    @property
    def training_dir(self):
        return self.root / "models/small_talk/runs"


class SmallTalkDataWorkspace(SchemaDataWorkspace):
    def __init__(self, root):
        super().__init__(root, SmallTalkProfile(root))

    def dataset(self, dataset_id="project"):
        dataset = super().dataset(dataset_id)
        negatives, _ = load_negatives(self.profile.schema.with_name("negatives.py"))
        negative_count = sum(bool(line.strip()) for _, _, _, text in negatives for line in text.splitlines())
        return dataset | {"scope": "small_talk", "negative_requests": negative_count}

    def start_preparation(self, kind, dataset_id="project"):
        if kind != "cross_encoder":
            raise ValueError("Для Small Talk доступны только пары Cross-Encoder")
        return super().start_preparation(kind, dataset_id)

    def artifacts_for(self, job):
        return ARTIFACTS

    def preparation_script(self, kind):
        return "small_talk/data.py"

    def preparation_arguments(self, kind):
        return []

    def fingerprint(self, kind):
        return fingerprint()

    def tracks_dictionary(self, kind):
        return True


class SmallTalkTrainingWorkspace(SchemaTrainingWorkspace):
    def start(self, task, dataset_id, epochs, source, *, device=None):
        if task != "cross_encoder":
            raise ValueError("Для Small Talk используется только Cross-Encoder")
        return super().start(task, dataset_id, epochs, source, device=device)
