# tools/data_generation/domain/entities.py
#
# Общие классы находятся в framework_domain/entity_types.py.
# Здесь просто реэкспортируем всё нужное для удобства импорта внутри пакета.

from framework_domain.entity_types import (  # noqa: F401
    Entity, EntityValue, InstructionDescription,
    SlotDescriptionRecord,
    SlotAnnotation, BioRecord, DataRecord, GenerationRequirements,
)
