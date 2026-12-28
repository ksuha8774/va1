"""Compatibility name for the explicitly selected main projection."""
from pathlib import Path

from infrastructure.domain_profiles import DomainRegistry
from infrastructure.schema_analysis import SchemaAnalysis


class EcoAnalysis(SchemaAnalysis):
    def __init__(self):
        super().__init__(DomainRegistry(Path(__file__).resolve().parents[2]).get("project"))
        self._provider = None

    def set_model_provider(self, provider):
        self._provider = provider

    def _model_candidates(self, settings):
        candidates = super()._model_candidates(settings)
        if self._provider is None:
            return candidates
        return {task: [Path(path).resolve()] for task, path in self._provider().items()
                if Path(path).resolve() in candidates.get(task, ())}


_default_analysis = EcoAnalysis()
analysis_cases = _default_analysis._cases
analysis_lock = _default_analysis._lock


def status():
    return _default_analysis.status()


def analyze(body):
    return _default_analysis.analyze(body.text, body.mode)
