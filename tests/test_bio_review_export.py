"""Полная выгрузка причин исключения и доступ через API выбранной области."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
import schema_web_app as server
from active_fixture import install
from infrastructure.bio_review_export import excluded_records, export_excluded, REASONS
from infrastructure.domain_profiles import DomainRegistry
from infrastructure.schema_source import SCHEMA_FORMAT


def example_report():
    return {"records": [
        {"category": "X", "text": "готовая фраза", "needs_review": False},
        {"category": "X", "text": 'Фраза; с "кавычками"\nи переносом', "needs_review": True,
         "unmatched_words": [{"text": "неизвестное"}],
         "semantic_suggestions": [{"text": "машина", "alternatives": [
             {"value": "автомобиль", "entity": "GOODS", "similarity": 0.7457}]}]},
        {"category": "Y", "text": "Она пила воду", "needs_review": True,
         "context_conflicts": [{"text": "пила", "entity": "TOOL"}]},
    ]}


class ReviewExportTests(unittest.TestCase):
    def test_csv_contains_only_excluded_phrases_and_preserves_source_text(self):
        data = export_excluded(example_report(), "csv")
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1][1], example_report()["records"][1]["text"])
        self.assertIn("Не найдены в словарях", rows[1][2])
        self.assertIn("машина → автомобиль", rows[1][2])
        self.assertIn("Контекстный разбор", rows[2][2])

    def test_text_export_keeps_all_rows_beyond_ui_preview_limit(self):
        report = {"records": [{"category": "C", "text": f"фраза {i}", "needs_review": True}
                              for i in range(151)]}
        data = export_excluded(report, "txt").decode("utf-8")
        self.assertIn("151", data.splitlines()[0])
        self.assertIn("151. [C] фраза 150", data)
        self.assertIn("причина не указана", data)

    def test_all_reason_types_and_old_reports_are_supported(self):
        row = {"text": "пример", "category": "X", "status": "needs_review"}
        for key, _ in REASONS:
            row[key] = ["A", "B"] if key == "conflicting_categories" else [
                {"text": "фрагмент", "alternatives": []}]
        exported = excluded_records({"records": [row]})
        self.assertEqual(len(exported[0]["reason_codes"]), len(REASONS))
        self.assertEqual(len(exported[0]["reasons"]), len(REASONS))
        self.assertEqual(len(excluded_records({"records": [row, dict(row, category="Y")]})), 2)

    def test_empty_report_exports_header_and_zero_count(self):
        self.assertEqual(len(list(csv.reader(io.StringIO(export_excluded({"records": []}, "csv").decode("utf-8-sig")), delimiter=";"))), 1)
        self.assertIn(": 0", export_excluded({"records": []}, "txt").decode("utf-8"))
        with self.assertRaises(ValueError):
            export_excluded({"records": []}, "invalid")


class ReviewExportApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for domain in ["one", "two"]:
            folder = self.root / "domains" / domain
            folder.mkdir(parents=True)
            (folder / "schema.py").write_text(
                "from domain.entities import Category,Frame\nCLASS_SCHEMA=[Frame(slots=[],category=Category('X',phrases=['пример']))]\n", encoding="utf-8")
        install(self.root, self.root / "domains/one", "one")
        self.patches = [patch.object(server, "ROOT", self.root),
                        patch.object(server, "workspaces", {})]
        for p in self.patches:
            p.start()
        self.job_id = "a" * 32
        self.folder = self.root / "runs/domains/one/preparations" / self.job_id
        output = self.folder / "result"
        output.mkdir(parents=True)
        self.job = {"id": self.job_id, "domain_id": "one", "format": SCHEMA_FORMAT, "status": "done", "kind": "ner",
                    "summary": {}, "source_sha256": "old", "created_at": "2026-11-09", "ner_entities": []}
        self.save_job()
        (output / "annotation_report.json").write_text(json.dumps(example_report(), ensure_ascii=False), encoding="utf-8")
        self.client = TestClient(server.app)

    def save_job(self):
        (self.folder / "job.json").write_text(json.dumps(self.job), encoding="utf-8")

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_download_old_stale_run_in_both_formats_and_zip(self):
        for format in ["csv", "txt"]:
            response = self.client.get(f"/api/preparations/{self.job_id}/excluded?domain_id=one&format={format}")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn(f".{format}", response.headers["content-disposition"])
            self.assertEqual(response.content, export_excluded(example_report(), format))
        response = self.client.get(f"/api/preparations/{self.job_id}/download?domain_id=one")
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.read("excluded_phrases.csv"), export_excluded(example_report(), "csv"))
            self.assertIn("excluded_phrases.txt", archive.namelist())

    def test_cross_domain_invalid_format_and_unknown_job_are_rejected(self):
        self.assertEqual(self.client.get(f"/api/preparations/{self.job_id}/excluded?domain_id=two").status_code, 404)
        self.assertEqual(self.client.get(f"/api/preparations/{'b' * 32}/excluded?domain_id=one").status_code, 404)
        self.assertEqual(self.client.get(f"/api/preparations/{self.job_id}/excluded?domain_id=one&format=exe").status_code, 422)

    def test_unfinished_and_non_ner_runs_do_not_export(self):
        for change in [{"status": "running"}, {"status": "done", "kind": "classifier"}]:
            self.job.update(change)
            self.save_job()
            self.assertEqual(self.client.get(f"/api/preparations/{self.job_id}/excluded?domain_id=one").status_code, 404)


if __name__ == "__main__":
    unittest.main()
