import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from infrastructure.active_domain import active_profile, rewrite_entity_types_import
from infrastructure.domain_profiles import DomainProfile, DomainRegistry
from scripts.activate_domain import activate


ROOT = Path(__file__).resolve().parents[1]


class ActiveModelTests(unittest.TestCase):
    def test_kits_keep_frames_and_origin_and_remove_previous_dependencies(self):
        registry = DomainRegistry(ROOT)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            active = root / "domain"
            active.mkdir()
            (active/"__init__.py").touch()
            for name, owner, required, unavailable in (
                ("ecoassistant-stage04-v1", "project", "object_catalog.py", "regex_patterns.py"),
                ("documents", "documents", "regex_patterns.py", "object_catalog.py"),
                ("med", "med", "assistant.json", "regex_patterns.py"),
            ):
                kit = ROOT/"domain_kits"/name
                activate(kit, active)
                profile = active_profile(root)
                # У активного ЭкоАссистента собственный словарь и уточнённые описания.
                original = (DomainProfile(ROOT, owner, kit / "schema.py")
                            if owner == "project" else registry.get(owner))
                self.assertEqual(profile.id, owner)
                self.assertEqual(profile.load()[0], original.load()[0])
                self.assertTrue(profile.matches_source(original.source_hash(), original.dictionary_hash()))
                self.assertTrue((active/required).is_file())
                self.assertFalse((active/unavailable).exists())
                for shim in ("entity_types", "bio_conversion", "training_model", "storage_schema"):
                    self.assertFalse((active/f"{shim}.py").exists())
                self.assertIn(b"from framework_domain.entity_types import *", (active/"entities.py").read_bytes())
                legacy = rewrite_entity_types_import((kit/"entities.py").read_bytes(), legacy=True)
                old_dictionary = hashlib.sha256(legacy).hexdigest()
                self.assertNotEqual(profile.dictionary_hash(), old_dictionary)
                self.assertTrue(profile.matches_source(profile.source_hash(), old_dictionary))
                result = subprocess.run(
                    [sys.executable, "-B", "-c",
                     "import sys; sys.path[:0] = sys.argv[1:3]; from domain.schema import CLASS_SCHEMA",
                     str(root), str(ROOT)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                with self.assertRaisesRegex(ValueError, "другой информационной"):
                    active_profile(root, "unrelated")
            with (active/"entities.py").open("a", encoding="utf-8") as file:
                file.write("\n# Изменение установленных файлов\n")
            changed = active_profile(root)
            self.assertEqual(changed.verified_origin(), {})
            self.assertFalse(changed.matches_source(changed.source_hash(), old_dictionary))

    def test_unregistered_model_and_protected_core_paths(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            active, kit = root/"domain", root/"new_model"
            active.mkdir()
            kit.mkdir()
            (kit/"schema.py").write_text(
                "from domain.entities import Category, Frame\n"
                "CLASS_SCHEMA=[Frame([],Category('A',['новый запрос']))]\n", encoding="utf-8")
            (kit/"entities.py").write_text("from domain.entity_types import *\n", encoding="utf-8")
            activate(kit, active)
            self.assertTrue(active_profile(root).id.startswith("local-"))
            self.assertEqual(active_profile(root).load()[0][0].category.name, "A")
            with self.assertRaises(ValueError):
                activate(kit, active, include=["Entity_types.py"])
