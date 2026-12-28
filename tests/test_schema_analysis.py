import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from application.slot_rules import FrameSlotPostprocessor
from framework_domain.entity_types import Category, Entity, EntityValue, Frame, SlotDescription, SlotValue
from infrastructure.domain_profiles import DomainRegistry
from infrastructure.schema_analysis import SchemaAnalysis
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.system_factory import create_schema_analysis, cross_encoder_descriptions
import schema_web_app as server
from active_fixture import install
from scripts.generate_frame_bio import generate as generate_bio
from scripts.generate_frame_classification import generate as generate_classification


ROOT = Path(__file__).resolve().parents[1]
PAYMENT = "Покажи платёжное поручение № 0010 от 15.11.2026 на 12 500,50 ₽ по проекту Север"


class FrameRulesTests(unittest.TestCase):
    def test_cross_encoder_uses_candidate_texts_from_the_selected_training_snapshot(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            active = InMemorySchemaRepository([Frame([], Category("example", ["запрос"], "Новое описание"))])
            self.assertEqual(cross_encoder_descriptions(root / "model", active),
                             {"example": "Новое описание"})
            source = root / "source"
            source.mkdir()
            (source / "schema.py").write_text(
                "from framework_domain.entity_types import Category, Frame\n"
                "CLASS_SCHEMA = [Frame([], Category('example', ['запрос'], ' Обучающее описание '))]\n",
                encoding="utf-8",
            )
            with patch("infrastructure.ml.cross_encoder_classifier.CrossEncoderClassifier") as model:
                create_schema_analysis(SimpleNamespace(FRAME_CLASSIFIER_DIR=root / "model"),
                                       active, "cross_encoder", extractor=object())
            model.assert_called_once_with(str(root / "model"), {"example": "Обучающее описание"})

    def test_filter_before_single_and_respect_postprocessor_constraints(self):
        name = SlotDescription(Entity("OBJECT_NAME", [EntityValue("Север"), EntityValue("Юг")]))
        other = SlotDescription(Entity("OTHER", [EntityValue("Неизвестно")]))
        format_slot = SlotDescription(Entity("OUTPUT"))
        foreign = SlotDescription(Entity("EXTERNAL"))
        frame = Frame([name, other, format_slot], Category("test"),
                      {"OBJECT_NAME": {"allowed_values": ["Север"], "single": True, "exclusive_with": ["OTHER"]},
                       "OTHER": {"closed_dictionary": True}, "OUTPUT": {"fixed_value": "text"}})
        values = [SlotValue("Юг", "Юг", name, .99, 0, 2),
                  SlotValue("Север", "Север", name, .8, 3, 8),
                  SlotValue("Неизвестно", "Север", other, .5, 3, 8),
                  SlotValue("Восток", "Восток", other, .9, 9, 15)]

        class Processor:
            def process(self, text, frame, slots):
                return [*slots, SlotValue("Добавлено", "", foreign, 1)]

        self.assertIsNone(InMemorySchemaRepository([frame]).postprocessor)
        result = FrameSlotPostprocessor(Processor()).process("Юг Север Восток", frame, values)
        self.assertEqual([(value.description.entity.name, value.text_value) for value in result],
                         [("OBJECT_NAME", "Север"), ("OUTPUT", "text")])
        self.assertEqual((result[0].start, result[0].end), (3, 8))
        self.assertIsNone(result[1].start)


class DomainAnalysisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry = DomainRegistry(self.root)
        shutil.copytree(ROOT / "tests/fixtures/payments", self.root / "domains/payments")
        install(self.root, self.root / "domains/payments", "payments")
        for attribute, value in [("ROOT", self.root), ("workspaces", {}), ("adapters", {})]:
            context = patch.object(server, attribute, value)
            context.start()
            self.addCleanup(context.stop)
        self.client = TestClient(server.app)

    def model(self, domain, task, labels, version=None, completed=None):
        run = self.root / "models/domains" / domain / "runs" / (version or task)
        path = run / "model"
        path.mkdir(parents=True, exist_ok=True)
        (run / "run.json").write_text(json.dumps({"domain_id": domain, "task": task, "status": "done",
                                                  "completed_at": completed}), encoding="utf-8")
        (path / "config.json").write_text(json.dumps({"id2label": dict(enumerate(labels))}), encoding="utf-8")
        (path / "model.safetensors").touch()
        return path

    def test_payment_fixture_uses_one_schema_and_no_ecological_rules(self):
        profile = self.registry.get("payments")
        output = self.root / "outputs"
        generate_bio(output / "ner", schema_path=profile.schema)
        generate_classification("classifier", output / "classifier", profile.schema)
        generate_classification("cross_encoder", output / "cross_encoder", profile.schema)
        examples = json.loads((output / "classifier/dataset_classifier.json").read_text(encoding="utf-8"))
        self.assertEqual({example["class"] for example in examples}, {"payment_find", "project_list"})
        pairs = json.loads((output / "cross_encoder/cross_encoder_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pairs), 4)
        numbers = json.loads((output / "ner/dataset_DOCUMENT_NUMBER.json").read_text(encoding="utf-8"))
        self.assertTrue(any(token == "0010" and label == "B-DOCUMENT_NUMBER" for row in numbers
                            for token, label in zip(row["tokens"], row["labels"])))
        path = self.model("payments", "classifier", ["payment_find", "project_list"])
        self.model("payments", "OBJECT_NAME", ["O", "B-LOCATION", "I-LOCATION"])
        with patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier") as bert, \
                patch("domains.ecoassistant.postprocessor.SpeciesCatalog", side_effect=AssertionError("Eco catalogue imported")), \
                patch("domains.ecoassistant.postprocessor.location_input", side_effect=AssertionError("Eco mask applied")):
            bert.return_value.classify.return_value = ("payment_find", .9)
            response = self.client.post("/api/analyze", json={"domain_id": "payments", "text": PAYMENT})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["category"], "payment_find")
        self.assertEqual(data["model_paths"], {"classifier": path.relative_to(self.root).as_posix()})
        expected = {"DOCUMENT_TYPE": "платёжное поручение", "DOCUMENT_NUMBER": "0010",
                    "DOCUMENT_DATE": "15.11.2026", "AMOUNT": "12 500,50 ₽", "OBJECT_NAME": "Север"}
        self.assertEqual({slot["entity"]: slot["value"] for slot in data["slots"]}, expected)
        self.assertTrue(all(PAYMENT[slot["start"]:slot["end"]] == slot["raw_text"] for slot in data["slots"]))
        status = self.client.get("/api/status?domain_id=payments").json()
        self.assertIn("OBJECT_NAME", status["model_errors"])
        self.assertIsNone(server.adapter("payments").settings.SLOT_POSTPROCESSOR)

    def add_ecology(self):
        eco = self.root / "domains/ecoassistant"
        eco.mkdir()
        for file in ("schema.py", "entities.py", "object_names.csv", "assistant.json"):
            shutil.copyfile(ROOT / "domains/ecoassistant" / file, eco / file)
        install(self.root, ROOT / "domain_kits/ecoassistant-stage04-v1", "project")
        return self.registry.get("project")

    def test_ecology_uses_seven_slots_and_preserves_multiple_objects(self):
        profile = self.add_ecology()
        frames, _, settings = profile.load()
        from tools.data_generation.domain.frame_bio import FrameBioAnnotator
        from infrastructure.name_normalization import get_morph
        from domains.ecoassistant.object_catalog import SpeciesCatalog
        from small_talk.handler import assistant_profile
        by_code = {frame.category.name: frame for frame in frames}
        by_name = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
        self.assertEqual(set(by_name),
                         {"OBJECT_TYPE", "OBJECT_NAME", "MODALITY", "PROPERTY", "FEATURE", "LOCATION", "IS_FOLLOWUP"})
        self.assertEqual(len(frames), 22)
        self.assertEqual(sum(len(frame.category.phrases) for frame in frames), 1320)
        for frame in frames:
            self.assertIn("IS_FOLLOWUP", {slot.entity.name for slot in frame.slots})
            self.assertNotIn("fixed_value", frame.slot_rules.get("IS_FOLLOWUP", {}))
        self.assertEqual({task for task in settings["ner_entities"]},
                         {"OBJECT_NAME", "LOCATION", "PROPERTY", "FEATURE"})
        self.assertEqual(assistant_profile(profile)["name"], "ЭкоАссистент")
        catalog = SpeciesCatalog(profile.analysis_files(settings)[0], by_name["OBJECT_NAME"])
        values = {item.value.casefold().replace("ё", "е") for item in by_name["OBJECT_NAME"].values}
        self.assertEqual(len(values), len(by_name["OBJECT_NAME"].values))
        self.assertEqual({catalog.get_object_type(item.value) for item in by_name["OBJECT_NAME"].values},
                         {"флора", "фауна", "достопримечательность", "услуга"})
        feature_values = {item.value for item in by_name["FEATURE"].values}
        self.assertEqual(len(by_name["FEATURE"].values), 29)
        self.assertEqual(len(feature_values), 29)
        photo_features = by_code["О3"].slot_rules["FEATURE"]["allowed_values"]
        geo_features = by_code["Г4"].slot_rules["FEATURE"]["allowed_values"]
        self.assertEqual(set(photo_features) | set(geo_features), feature_values)
        self.assertFalse(set(photo_features) & set(geo_features))
        self.assertIn("зима", photo_features)
        self.assertIn("музей", geo_features)

        query = "Как купить билет в Байкальский музей?"
        annotator = FrameBioAnnotator(get_morph())
        _, entities, _ = annotator.annotate(query, by_code["У2"])
        self.assertEqual([match["text"] for match in entities["OBJECT_NAME"]["matches"]],
                         ["билет", "Байкальский музей"])
        self.assertNotIn("single", by_code["У2"].slot_rules["OBJECT_NAME"])
        _, geo, _ = annotator.annotate("Покажи музеи Иркутска", by_code["Г4"])
        self.assertEqual([match["values"] for match in geo["FEATURE"]["matches"]], [["музей"]])

        retired = ("GEO_NAME", "GEO_TYPE", "SERVICE", "OBJECT_SUBTYPE", "RELATED_OBJECT_NAME", "RELATED_OBJECT_TYPE")
        for task in retired:
            self.assertTrue(self.model("project", task, ["O", f"B-{task}", f"I-{task}"]).is_dir())
        self.assertFalse(set(retired) & profile.current_models().keys())
        self.model("project", "classifier", list(by_code))
        workspace = self.client.get("/api/workspace?domain_id=project").json()
        self.assertEqual(set(workspace["entities"]), set(by_name))
        self.assertCountEqual(workspace["ner_entities"], settings["ner_entities"])
        service = {"OBJECT_TYPE": "услуга", "MODALITY": "текст"}
        geo_text = {"OBJECT_TYPE": "достопримечательность", "MODALITY": "текст"}
        geo_map = {"OBJECT_TYPE": "достопримечательность", "MODALITY": "гео"}
        price = {**service, "PROPERTY": "стоимость посещения"}
        cases = [
            ("У2", query, ["билет", "Байкальский музей"], service),
            ("У2", "В Байкальский музей можно купить билет?", ["билет", "Байкальский музей"], service),
            ("У2", "Сколько стоит экскурсия по музею Тальцы?", ["экскурсия", "музей Тальцы"], price),
            ("У2", "Какой режим работы Байкальского музея?", ["Байкальский музей"],
             {**service, "PROPERTY": "режим работы"}),
            ("У2", "Где приобрести билет на экскурсию?", ["билет", "экскурсия"], service),
            ("У1", "Где приобрести билет на экскурсию?", ["билет", "экскурсия"], service),
            ("У1", "Сколько стоит билет?", ["билет"], price),
            ("Г3", "Покажи остров Ольхон.", ["остров Ольхон"], geo_map),
            ("Г3", "Покажи Ольхон.", ["остров Ольхон"], geo_map),
            ("О12", "Какие животные обитают на Ольхоне?", [], {"OBJECT_TYPE": "фауна", "LOCATION": "Ольхон"}),
            ("Г4", "Покажи музеи Иркутска", [], {**geo_text, "FEATURE": "музей", "LOCATION": "Иркутск"}),
            ("Г5", "Покажи заповедники Байкала на карте", [], {**geo_map, "FEATURE": "заповедник", "LOCATION": "Байкал"}),
            ("Г1", "Расскажи про Байкальский музей", ["Байкальский музей"], geo_text),
            ("О3", "Покажи фотографию нерпы зимой", ["байкальская нерпа"],
             {"OBJECT_TYPE": "фауна", "MODALITY": "изображение", "FEATURE": "зима"}),
            ("У2", "Как купить билет на Ольхоне?", ["билет"], {**service, "LOCATION": "Ольхон"}),
            ("О1", "Расскажи про экскурсию", [], {"MODALITY": "текст"}),
        ]
        with patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier") as bert:
            for frame, text, names, expected in cases:
                with self.subTest(text=text):
                    bert.return_value.classify.return_value = (frame, .95)
                    response = self.client.post("/api/analyze", json={"domain_id": "project", "text": text})
                    self.assertEqual(response.status_code, 200, response.text)
                    slots = response.json()["slots"]
                    self.assertEqual([item["value"] for item in slots if item["entity"] == "OBJECT_NAME"], names)
                    self.assertEqual({item["entity"]: item["value"] for item in slots if item["entity"] != "OBJECT_NAME"},
                                     expected)
                    for item in slots:
                        if item["start"] is not None:
                            self.assertEqual(text[item["start"]:item["end"]], item["raw_text"])

    def test_dialogue_routing_does_not_guess_followup(self):
        profile = self.add_ecology()
        frames, _, _ = profile.load()
        self.model("project", "classifier", [frame.category.name for frame in frames])
        with patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier") as bert:
            bert.return_value.classify.return_value = ("О3", .95)
            response = self.client.post("/api/analyze", json={
                "domain_id": "project", "text": "А зимой?", "routing": "combined", "dialog_active": True,
                "expected_reply": "FEATURE",
            })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["route"], "domain")
        self.assertEqual(result["reason"], "active_dialog")
        slots = {item["entity"]: item["value"] for item in result["domain_result"]["slots"]}
        self.assertEqual(slots["FEATURE"], "зима")
        self.assertNotIn("IS_FOLLOWUP", slots)

    def test_geo_feature_falls_back_when_model_only_finds_an_image_feature(self):
        profile = self.add_ecology()
        frames, _, _ = profile.load()
        self.model("project", "classifier", [frame.category.name for frame in frames])
        text = "Покажи музеи Иркутска зимой"

        def extract(model_text, slot):
            if slot.entity.name == "FEATURE":
                start = text.index("зимой")
                return [SlotValue("зима", "зимой", slot, .99, start, len(text))]
            return []

        with patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier") as bert, \
                patch("infrastructure.ml.transformers_adapters.PerEntityBertExtractor.extract", side_effect=extract):
            bert.return_value.classify.return_value = ("Г4", .95)
            result = self.client.post("/api/analyze", json={"domain_id": "project", "text": text})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual([item["value"] for item in result.json()["slots"] if item["entity"] == "FEATURE"],
                         ["музей"])

    def test_real_domain_schemas_pass_all_frames_to_the_two_modes(self):
        self.add_ecology()
        shutil.copytree(ROOT / "domains/med", self.root / "domains/med")
        self.assertEqual([(p.id, p.schema.parent.name) for p in self.registry.profiles()],
                         [("project", "ecoassistant"), ("med", "med"), ("payments", "payments")])
        self.assertEqual(self.registry.get().preparation_dir, self.root / "runs/domains/project/preparations")
        expected = [f"О{i}" for i in range(1, 13)] + [f"Г{i}" for i in range(1, 8)] + [f"У{i}" for i in range(1, 4)]
        for domain in ("project", "med"):
            with self.subTest(domain=domain):
                install(self.root, ROOT / ("domain_kits/med" if domain == "med" else "domain_kits/ecoassistant-stage04-v1"), domain)
                frames = self.registry.get().load()[0]
                self.assertTrue(all(type(frame) is Frame and type(frame.category) is Category
                                    and all(type(slot.entity) is Entity for slot in frame.slots)
                                    for frame in frames))
                names = [frame.category.name for frame in frames]
                self.assertEqual(names if domain == "project" else len(names), expected if domain == "project" else 9)
                initial = self.client.get(f"/api/status?domain_id={domain}").json()
                self.assertEqual(initial["frames"], names)
                self.assertEqual(initial["modes"], [])
                self.model(domain, "classifier", names[:4])
                self.model(domain, "cross_encoder", ["LABEL_0"])
                status = self.client.get(f"/api/status?domain_id={domain}").json()
                self.assertEqual(status["modes"], ["ce"])
                missing = self.client.post("/api/analyze", json={"domain_id": domain, "text": "запрос", "mode": "2"})
                self.assertEqual(missing.status_code, 422)
                self.assertIn(names[-1], missing.json()["detail"])
                self.model(domain, "classifier", names)
                with patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier") as bert, \
                        patch("infrastructure.ml.cross_encoder_classifier.CrossEncoderClassifier") as cross:
                    for mode, classifier in [("2", bert), ("ce", cross)]:
                        for frame in frames:
                            classifier.return_value.classify.return_value = (frame.category.name, .9)
                            response = self.client.post("/api/analyze", json={"domain_id": domain,
                                "mode": mode, "text": frame.category.phrases[0]})
                            self.assertEqual(response.status_code, 200, response.text)
                            result = response.json()
                            self.assertEqual(result["category"], frame.category.name)
                            self.assertEqual(result["category_description"], frame.category.description)
                            self.assertLessEqual({slot["entity"] for slot in result["slots"]},
                                                 {slot.entity.name for slot in frame.slots})
                    self.assertEqual(bert.call_args.kwargs["allowed_labels"], names)
                    self.assertEqual(cross.call_args.args[1],
                                     {frame.category.name: frame.category.description for frame in frames})
                self.assertEqual(server.adapter(domain).settings.SLOT_POSTPROCESSOR is not None, domain == "project")

    def test_schema_changes_refresh_descriptions_without_new_model(self):
        profile = self.registry.get("payments")
        self.model("payments", "cross_encoder", ["LABEL_0"])
        engine = SchemaAnalysis(profile)
        with patch("infrastructure.ml.cross_encoder_classifier.CrossEncoderClassifier") as classifier:
            classifier.return_value.classify.return_value = ("payment_find", .9)
            old = engine.analyze(PAYMENT, "ce")
            text = profile.schema.read_text(encoding="utf-8")
            profile.schema.write_text(text.replace("Поиск платёжного документа", "Поиск документа по номеру"),
                                      encoding="utf-8")
            new = engine.analyze(PAYMENT, "ce")
            dictionary = profile.schema.with_name("entities.py")
            dictionary.write_text(dictionary.read_text(encoding="utf-8").replace('"Север"', '"Северный"'),
                                  encoding="utf-8")
            without_project = engine.analyze(PAYMENT, "ce")
        self.assertEqual(classifier.call_count, 3)
        self.assertNotEqual(old["category_description"], new["category_description"])
        self.assertNotIn("OBJECT_NAME", {slot["entity"] for slot in without_project["slots"]})

    def test_defaults_to_latest_compatible_model_for_the_same_domain(self):
        older = self.model("payments", "classifier", ["payment_find", "project_list"],
                           version="older", completed="2026-11-01T00:00:00Z")
        self.model("payments", "classifier", ["payment_find"], version="newer", completed="2026-11-02T00:00:00Z")
        status = self.client.get("/api/status?domain_id=payments").json()
        self.assertEqual(status["model_paths"]["classifier"], older.relative_to(self.root).as_posix())
        self.assertIn("project_list", status["model_warnings"]["classifier"])

    def test_default_profile_cannot_point_to_another_domains_weights(self):
        path = self.model("payments", "classifier", ["payment_find", "project_list"])
        (self.root / "domain/schema.py").write_text(
            "from domain.entities import Frame,Category\nCLASS_SCHEMA=[Frame([],Category('payment_find'))]\n"
            f"DOMAIN_ID='project'\nCURRENT_MODELS={{'classifier': {path.relative_to(self.root).as_posix()!r}}}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "вне области"):
            self.registry.get().current_models()
