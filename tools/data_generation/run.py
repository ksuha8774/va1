"""
режимы:
  "tickets"      — только тикеты + BIO-разметка → dataset.json
  "synonyms"     — только синонимы → synonyms.json
  "descriptions" — только GLiNER-описания → slot_descriptions.json
  "all"          — все три режима последовательно
  "both"         — обратная совместимость (tickets + synonyms)

Каждый запуск создаёт новую папку вида:
  tools/data_generation/runs/2026-05-06_14-30-00/
Это позволяет разделять результаты разных запусков и не терять старые данные.
"""
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.data_generation.infrastructure.requirements_loader import JsonRequirementsLoader
from tools.data_generation.infrastructure.llm_client import UniversalLLMClient
from tools.data_generation.infrastructure.prompt_builder import DefaultPromptBuilder
from tools.data_generation.infrastructure.json_repository import JsonDatasetRepository, JsonSynonymsRepository
from tools.data_generation.infrastructure.json_descriptions_repository import JsonDescriptionsRepository
from tools.data_generation.domain.bio_tagger import BioTagger
from tools.data_generation.application.use_cases import GenerateTicketsUseCase, GenerateSynonymsUseCase
from tools.data_generation.application.use_cases_descriptions import GenerateSlotDescriptionsUseCase

BASE_DIR = Path(__file__).parent


def make_run_dir() -> Path:
    """
    Создаёт папку для текущего запуска вида:
      tools/data_generation/runs/2026-05-06_14-30-00/

    Папка runs/ хранит историю всех запусков.
    Каждый запуск — отдельная подпапка с временной меткой.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = BASE_DIR / "runs" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] Папка для результатов: {run_dir}")
    return run_dir


def main():
    # --- 1. Создаём папку для этого запуска ---
    run_dir = make_run_dir()

    # --- 2. Загружаем объектную модель требований ---
    loader = JsonRequirementsLoader(
        label_map_path    = BASE_DIR / "label_map.json",
        output_mode       = "all",
        tickets_per_batch = 2,
        temperature       = 0.85,
    )
    requirements = loader.load()

    # --- 3. Инфраструктура ---
    llm            = UniversalLLMClient.from_config()
    prompt_builder = DefaultPromptBuilder()

    # --- 4. Запуск по output_mode ---
    mode = requirements.output_mode

    entity_index = {entity.name: entity for entity in requirements.slots}
    tagger = BioTagger(entity_index=entity_index)

    if mode in ("tickets", "both", "all"):
        use_case = GenerateTicketsUseCase(
            llm=llm,
            prompt_builder=prompt_builder,
            repository=JsonDatasetRepository(run_dir / "dataset.json"),
            tagger=tagger,
        )
        use_case.execute(requirements=requirements, total=50)

    if mode in ("synonyms", "both", "all"):
        use_case = GenerateSynonymsUseCase(
            llm=llm,
            prompt_builder=prompt_builder,
            repository=JsonSynonymsRepository(run_dir / "synonyms.json"),
        )
        use_case.execute(requirements=requirements)

    if mode in ("descriptions", "all"):
        use_case = GenerateSlotDescriptionsUseCase(
            llm=llm,
            prompt_builder=prompt_builder,
            repository=JsonDescriptionsRepository(run_dir / "slot_descriptions.json"),
        )
        use_case.execute(requirements=requirements)

    print(f"\nГенерация завершена. Результаты в папке: {run_dir}")
    print(f"  dataset.json            — все тикеты с BIO-разметкой")
    print(f"  dataset_ENTITY.json     — тикеты по каждой Entity")
    print(f"  dataset_universal.json  — тикеты с универсальными слотами")
    print(f"  synonyms.json           — синонимы")
    print(f"  slot_descriptions.json  — метки GLiNER")


if __name__ == "__main__":
    main()
