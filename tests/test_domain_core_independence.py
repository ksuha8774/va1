import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DomainCoreIndependenceTests(unittest.TestCase):
    def test_two_files_prepare_every_format_without_importing_active_or_example_packages(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            active = root / "domain"
            active.mkdir()
            (active / "entities.py").write_text(
                "from framework_domain.entity_types import Entity, EntityValue, EntityCode, SlotDescription\n"
                "S_ROUTE = SlotDescription(Entity('ROUTE', values=[EntityValue('лес', EntityCode('WOOD'))]))\n",
                encoding="utf-8",
            )
            (active / "schema.py").write_text(
                "from domain.entities import Category, Frame, S_ROUTE\n"
                "from domain.bio_conversion import from_spans\n"
                "from domain.training_model import InformationModel\n"
                "from domain.storage_schema import TICKET_COLLECTION\n"
                "DOMAIN_ID = 'routes'\n"
                "CLASS_SCHEMA = [Frame([S_ROUTE], Category('FIND', ['Где лес'], 'Поиск')), "
                "Frame([], Category('HELP', ['Нужна помощь'], 'Помощь'))]\n",
                encoding="utf-8",
            )
            code = r"""
import importlib.abc
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

class BlockInformationModelImports(importlib.abc.MetaPathFinder):
    block_research = True
    def find_spec(self, fullname, path=None, target=None):
        package = fullname.split('.')[0]
        if package == 'domain' or (self.block_research and package == 'domains'):
            raise AssertionError(f'Runtime imported a replaceable or research package: {fullname}')

guard = BlockInformationModelImports()
sys.meta_path.insert(0, guard)
from framework_domain.bio_conversion import from_bio
from framework_domain.entity_types import EntityCode, TrainingMention, TrainingPhrase
from infrastructure.active_domain import active_profile
from scripts import generate_frame_bio, generate_frame_classification, generate_gliner_data

root = Path(sys.argv[1])
profile = active_profile(root)
frames, _, _ = profile.load()
assert profile.id == 'routes'
definition = frames[0].slots[0].entity
assert type(definition.values[0].entity_code) is EntityCode
generate_frame_bio.generate(root/'bio', schema_path=profile.schema)
row = json.loads((root/'bio/dataset_ROUTE.json').read_bytes())[0]
phrase = from_bio(row, {'ROUTE': definition})
assert type(phrase) is TrainingPhrase and type(phrase.mentions[0]) is TrainingMention
for kind, filename, count in (('classifier', 'dataset_classifier.json', 2),
                              ('cross_encoder', 'cross_encoder_dataset.json', 4)):
    destination = root/kind
    generate_frame_classification.generate(kind, destination, schema_path=profile.schema)
    assert len(json.loads((destination/filename).read_bytes())) == count
def splitter(text):
    return [(match.group(), match.start(), match.end()) for match in re.finditer(r'\w+|[^\w\s]', text)]
with patch.object(generate_gliner_data, '_checkpoint_splitter',
                  return_value=(splitter, {'max_len': 64, 'max_types': 8})):
    generate_gliner_data.generate(schema=profile.schema, snapshot=root, output=root/'gliner', intent_label_mode='name')
assert len(json.loads((root/'gliner/intents.json').read_bytes())) == 2
assert json.loads((root/'gliner/span_automatic.json').read_bytes())[0]['ner'] == [[1, 1, 'ROUTE']]
assert {path.name for path in (root/'domain').iterdir()} == {'schema.py', 'entities.py'}
guard.block_research = False
from domains.documents.research_data import NER_ENTITIES, schema_frames
from domains.ecoassistant.pilot_schema import create_eco_model
assert NER_ENTITIES == ('DOCUMENT_NUMBER', 'DATE', 'TIME', 'AMOUNT', 'QUANTITY')
assert len(schema_frames()) == 6 and len(create_eco_model().frames) == 4
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code, str(root)], cwd=ROOT,
                env={**os.environ, "PYTHONUTF8": "1", "BIO_NLP_BACKEND": "pymorphy3", "HF_HUB_OFFLINE": "1"},
                capture_output=True, encoding="utf-8", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
