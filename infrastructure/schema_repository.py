# infrastructure/schema_repository.py
from typing import Dict, List, Optional
from framework_domain.entity_types import Frame
from application.interfaces import ISchemaRepository


class InMemorySchemaRepository(ISchemaRepository):
    def __init__(self, schema: List[Frame] = None, category_names=None, postprocessor=None):
        if schema is None:
            # The original no-argument entry point uses the default profile.
            from pathlib import Path
            from infrastructure.domain_profiles import DomainRegistry
            schema = DomainRegistry(Path(__file__).resolve().parents[1]).get().load()[0]
        frames = schema
        if category_names is not None:
            names = set(category_names)
            frames = [frame for frame in frames if frame.category and frame.category.name in names]
            missing = names - {frame.category.name for frame in frames}
            if missing:
                raise ValueError(f"В схеме нет категорий: {sorted(missing)}")
        self.postprocessor = postprocessor
        self._schema: Dict[str, Frame] = {
            frame.category.name: frame
            for frame in frames
            if frame.category
        }

    def reload(self, frames: List[Frame]):
        """Обновляет схему новым списком фреймов без перезапуска."""
        self._schema = {
            frame.category.name: frame
            for frame in frames
            if frame.category
        }

    def get_schema(self) -> Dict[str, Frame]:
        return self._schema

    def get_frame(self, class_name: str) -> Optional[Frame]:
        return self._schema.get(class_name)
