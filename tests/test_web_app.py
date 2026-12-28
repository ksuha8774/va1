from collections import OrderedDict
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
import web_app


class WebAppTests(unittest.TestCase):
    def setUp(self):
        def execute(text):
            return SimpleNamespace(ticket_text=text,category=SimpleNamespace(name="О5",description="Где встречается вид"),
                                   class_confidence=0.6,universal_slots=[],specific_slots=[
                                       SimpleNamespace(description=SimpleNamespace(entity=SimpleNamespace(name="OBJECT_NAME")),
                                                       text_value="байкальская нерпа",raw_text="байкальская нерпа",
                                                       start=0,end=17,score=0.99)])
        self.repository = Mock()
        self.repository.save.return_value = "saved-id"
        self.state_patch = patch.dict(web_app.state, {"use_cases":{"2":SimpleNamespace(execute=execute)},
                                                      "ticket_repo":self.repository,"vector_repo":None,
                                                      "analyses":OrderedDict(),"last_result":None})
        self.state_patch.start()
        self.client = TestClient(web_app.app)

    def tearDown(self):
        self.state_patch.stop()

    def test_new_ui_and_static_assets_are_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code,200)
        self.assertIn("Что модель поняла?",response.text)
        self.assertEqual(self.client.get("/static/workspace.js").status_code,200)
        self.assertEqual(self.client.get("/static/workspace.css").status_code,200)

    def test_analyze_returns_source_offsets_and_result_identity(self):
        result = self.client.post("/api/analyze",json={"text":"байкальская нерпа рядом с Иркутском", "mode":"2"})
        self.assertEqual(result.status_code,200,result.text)
        body = result.json()
        self.assertEqual(body["slots"][0]["start"],0)
        self.assertEqual(body["slots"][0]["end"],17)
        self.assertEqual(body["slots"][0]["raw_text"],"байкальская нерпа")
        self.assertTrue(body["result_id"])

    def test_save_keeps_result_from_correct_tab(self):
        first = self.client.post("/api/analyze",json={"text":"Первый запрос"}).json()
        self.client.post("/api/analyze",json={"text":"Второй запрос"})
        saved = self.client.post("/api/save",json={"result_id":first["result_id"]})
        self.assertEqual(saved.status_code,200,saved.text)
        self.assertEqual(self.repository.save.call_args.args[0].ticket_text,"Первый запрос")
        duplicate = self.client.post("/api/save",json={"result_id":first["result_id"]})
        self.assertEqual(duplicate.status_code,400)

    def test_old_get_training_link_does_not_launch_training(self):
        self.assertEqual(self.client.get("/api/train/classifier?epochs=3").status_code,410)

    def test_empty_query_and_unavailable_mode_are_rejected(self):
        self.assertEqual(self.client.post("/api/analyze",json={"text":"   "}).status_code,422)
        self.assertEqual(self.client.post("/api/analyze",json={"text":"нерпа","mode":"invalid"}).status_code,422)


if __name__ == "__main__":
    unittest.main()
