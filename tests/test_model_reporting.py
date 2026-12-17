import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

from dashboard import server
from report_generation.llm_engine import FloodLLMEngine


class ModelReportingTests(unittest.TestCase):
    def test_segment_endpoint_keeps_grass_separate_from_water(self):
        class_mask = np.full((512, 512), 9, dtype=np.uint8)
        class_mask[:, :256] = 5
        segmenter = Mock()
        segmenter.model_id = "segformer"
        segmenter.segment_image.return_value = (None, class_mask)
        saved_artifacts = {}

        def save_artifact(prefix, image):
            saved_artifacts[prefix] = np.array(image, copy=True)
            return f"/api/overlay/{prefix}.png"

        with (
            patch.object(
                server,
                "_load_inference_image",
                return_value=Image.new("RGB", (512, 512)),
            ),
            patch.object(server, "get_segformer", return_value=segmenter),
            patch.object(server, "can_use_finetuned_segformer", return_value=True),
            patch.object(server, "_save_inference_png", side_effect=save_artifact),
        ):
            response = server.app.test_client().post("/api/segment", data={"model": "segformer"})

        result = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["damage_metrics"]["class_pixel_counts"]["water"], 512 * 256)
        self.assertEqual(result["damage_metrics"]["class_pixel_counts"]["grass"], 512 * 256)
        self.assertEqual(result["damage_metrics"]["damage_summary"]["total_flood_area_px"], 512 * 256)
        self.assertNotIn("class_reclassification", result)
        self.assertTrue(np.all(saved_artifacts["classes"][:, :256] == 5))
        self.assertTrue(np.all(saved_artifacts["classes"][:, 256:] == 9))
        self.assertTrue(np.all(saved_artifacts["flood"][:, :256] == 255))
        self.assertTrue(np.all(saved_artifacts["flood"][:, 256:] == 0))
        self.assertTrue(np.all(saved_artifacts["overlay"][:, :256] == (2, 132, 199)))
        self.assertTrue(np.all(saved_artifacts["overlay"][:, 256:] == (74, 222, 128)))
        self.assertTrue(np.all(class_mask[:, 256:] == 9))

    def test_flood_class_pixel_counts_and_coverage_match_predicted_mask(self):
        class_ids = {label: class_id for class_id, (label, _) in server.COLOR_PALETTE.items()}
        pixels = [
            class_ids["building-flooded"],
            class_ids["building-flooded"],
            class_ids["road-flooded"],
            class_ids["road-flooded"],
            class_ids["road-flooded"],
            class_ids["water"],
            class_ids["water"],
            class_ids["water"],
            class_ids["water"],
            class_ids["water"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["pool"],
            class_ids["grass"],
            class_ids["grass"],
            class_ids["grass"],
        ]
        metrics = server.extract_metrics_from_class_mask(
            np.array(pixels, dtype=np.uint8).reshape(4, 5)
        )

        self.assertEqual(metrics["damage_summary"]["total_flood_area_px"], 17)
        self.assertEqual(metrics["damage_summary"]["flood_coverage_pct"], 85.0)
        self.assertEqual(metrics["class_pixel_counts"]["building-flooded"], 2)
        self.assertEqual(metrics["class_pixel_counts"]["road-flooded"], 3)
        self.assertEqual(metrics["class_pixel_counts"]["water"], 5)
        self.assertEqual(metrics["class_pixel_counts"]["pool"], 7)
        self.assertEqual(metrics["class_pixel_counts"]["grass"], 3)

    def test_analysis_rejects_follow_up_questions_over_limit(self):
        response = server.app.test_client().post(
            "/api/analyze",
            data={"question": "q" * 2001},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("question must contain", response.get_json()["error"])

    def test_analysis_keeps_grass_separate_in_metrics_and_reporting(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), color="blue").save(image_buffer, format="PNG")
        image_buffer.seek(0)
        segmenter = Mock()
        segmenter.model_id = "segformer"
        predicted_mask = np.zeros((512, 512), dtype=np.uint8)
        predicted_mask[:256] = 9
        segmenter.segment_image.return_value = (None, predicted_mask)
        depth_estimator = Mock()
        depth_estimator.estimate.return_value = np.zeros((8, 8, 3), dtype=np.uint8)
        retriever = Mock()
        retriever.retrieve_grounded_protocols.return_value = []
        retriever.retrieve_query.return_value = []
        report_engine = Mock()
        report_engine.generate_grounded_report.return_value = {
            "incident_report": {},
            "markdown_rendered": "Image report",
            "follow_up_answer": "No flooded pixels were predicted.",
        }

        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(server, "select_best_model_for_image", return_value=("segformer", "test")),
                patch.object(server, "get_segformer", return_value=segmenter),
                patch.object(server, "get_relative_depth_estimator", return_value=depth_estimator),
                patch.object(server, "get_rag_components", return_value=(None, retriever, report_engine)),
                patch.object(server, "OVERLAY_CACHE_DIR", output_dir),
            ):
                response = server.app.test_client().post(
                    "/api/analyze",
                    data={
                        "image": (image_buffer, "image.png"),
                        "model": "segformer",
                        "question": "How many flood pixels are predicted?",
                    },
                    content_type="multipart/form-data",
                )

        self.assertEqual(response.status_code, 200)
        report_engine.generate_grounded_report.assert_called_once()
        analysis_metrics = report_engine.generate_grounded_report.call_args.args[0]
        self.assertEqual(analysis_metrics["class_pixel_counts"]["water"], 0)
        self.assertEqual(analysis_metrics["class_pixel_counts"]["grass"], 256 * 512)
        self.assertNotIn("class_reclassification", analysis_metrics)
        self.assertNotIn("class_reclassification", response.get_json())
        self.assertEqual(
            report_engine.generate_grounded_report.call_args.kwargs["user_question"],
            "How many flood pixels are predicted?",
        )
        retriever.retrieve_query.assert_called_once_with(
            "How many flood pixels are predicted?",
            top_k=4,
        )
        self.assertEqual(response.get_json()["follow_up_answer"], "No flooded pixels were predicted.")

    def test_segformer_checkpoint_path_is_configurable_without_changing_api(self):
        segmenter = Mock()
        factory = Mock(return_value=segmenter)
        module = SimpleNamespace(SegFormerSegmenter=factory)
        with (
            patch.object(server, "segformer_instance", None),
            patch.object(server, "ENABLE_FINETUNED_SEGFORMER", False),
            patch.object(server, "SEGFORMER_CHECKPOINT", "/tmp/candidate.pt"),
            patch.object(server, "can_use_finetuned_segformer", return_value=True),
            patch.object(
                server,
                "resolve_segformer_checkpoint",
                return_value="/tmp/candidate.pt",
            ),
            patch.dict(os.environ, {"DISABLE_HEAVY_CV": "0"}, clear=True),
            patch.object(server.importlib, "import_module", return_value=module),
        ):
            loaded = server.get_segformer()

        self.assertIs(loaded, segmenter)
        factory.assert_called_once_with(
            model_name="nvidia/mit-b3",
            checkpoint_path="/tmp/candidate.pt",
        )

    def test_explicit_finetuned_segformer_overrides_cloud_cv_disable(self):
        segmenter = Mock()
        factory = Mock(return_value=segmenter)
        module = SimpleNamespace(SegFormerSegmenter=factory)
        with (
            patch.object(server, "segformer_instance", None),
            patch.object(server, "ENABLE_FINETUNED_SEGFORMER", True),
            patch.object(server, "SEGFORMER_CHECKPOINT", "/var/data/class-balanced.pt"),
            patch.object(server, "has_finetuned_segformer", return_value=True),
            patch.object(server, "can_use_finetuned_segformer", return_value=True),
            patch.object(
                server,
                "resolve_segformer_checkpoint",
                return_value="/var/data/class-balanced.pt",
            ),
            patch.dict(os.environ, {"RENDER": "true", "DISABLE_HEAVY_CV": "1"}, clear=True),
            patch.object(server.importlib, "import_module", return_value=module),
        ):
            loaded = server.get_segformer()

        self.assertIs(loaded, segmenter)
        factory.assert_called_once_with(
            model_name="nvidia/mit-b3",
            checkpoint_path="/var/data/class-balanced.pt",
        )

    def test_explicit_finetuned_segformer_fails_if_checkpoint_is_missing(self):
        with (
            patch.object(server, "segformer_instance", None),
            patch.object(server, "ENABLE_FINETUNED_SEGFORMER", True),
            patch.object(server, "SEGFORMER_CHECKPOINT", "/var/data/missing.pt"),
            patch.object(server, "has_finetuned_segformer", return_value=False),
            patch.dict(os.environ, {"RENDER": "true", "DISABLE_HEAVY_CV": "1"}, clear=True),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "configured checkpoint"):
                server.get_segformer()

    def test_models_endpoint_reports_enabled_segformer_even_when_other_cv_is_disabled(self):
        with (
            patch.object(server, "heavy_cv_disabled", return_value=True),
            patch.object(server, "can_use_finetuned_segformer", return_value=True),
            patch.object(
                server,
                "FINETUNED_SEGFORMER_DISPLAY_NAME",
                "Class-balanced SegFormer-B3",
            ),
        ):
            response = server.app.test_client().get("/api/models")

        models = {model["id"]: model for model in response.get_json()["models"]}
        self.assertEqual(models["segformer"]["name"], "Class-balanced SegFormer-B3")
        self.assertTrue(models["segformer"]["recommended"])
        self.assertFalse(models["classical"]["recommended"])
        self.assertEqual(models["sam"]["name"], "Classical CV (SAM request fallback)")

    def test_private_huggingface_checkpoint_resolution_uses_platform_secret(self):
        from huggingface_hub import hf_hub_download

        with (
            patch.object(server, "SEGFORMER_REPO_ID", "floodsense/class-balanced"),
            patch.object(server, "SEGFORMER_REPO_FILENAME", "segformer_best.pt"),
            patch.object(server, "SEGFORMER_REPO_REVISION", "main"),
            patch.dict(os.environ, {"HF_TOKEN": "test-secret"}, clear=True),
            patch(
                "huggingface_hub.hf_hub_download",
                return_value="/cache/segformer_best.pt",
            ) as download,
        ):
            checkpoint = server.resolve_segformer_checkpoint()

        self.assertEqual(checkpoint, "/cache/segformer_best.pt")
        download.assert_called_once_with(
            repo_id="floodsense/class-balanced",
            filename="segformer_best.pt",
            revision="main",
            token="test-secret",
            cache_dir=None,
        )

    def test_models_endpoint_reports_classical_runtime_without_unverified_metrics(self):
        with (
            patch.object(server, "heavy_cv_disabled", return_value=True),
            patch.object(server, "can_use_finetuned_segformer", return_value=False),
        ):
            response = server.app.test_client().get("/api/models")

        self.assertEqual(response.status_code, 200)
        models = {model["id"]: model for model in response.get_json()["models"]}
        self.assertEqual(models["segformer"]["name"], "Classical CV (SegFormer request fallback)")
        self.assertIsNone(models["segformer"]["mIoU"])
        self.assertIsNone(models["segformer"]["macro_f1"])
        self.assertIsNone(models["segformer"]["latency_ms"])
        self.assertTrue(models["classical"]["recommended"])

    def test_segmentation_response_identifies_classical_model_fallback(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), color="blue").save(image_buffer, format="PNG")
        image_buffer.seek(0)
        class_mask = np.zeros((512, 512), dtype=np.uint8)
        segmenter = Mock()
        segmenter.model_id = "classical"
        segmenter.segment_image.return_value = (None, class_mask)

        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(server, "get_segformer", return_value=segmenter),
                patch.object(server, "OVERLAY_CACHE_DIR", output_dir),
            ):
                response = server.app.test_client().post(
                    "/api/segment",
                    data={
                        "image": (image_buffer, "image.png"),
                        "model": "segformer",
                    },
                    content_type="multipart/form-data",
                )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["requested_model"], "segformer")
        self.assertEqual(payload["model_used"], "classical")
        self.assertTrue(payload["fallback_applied"])
        self.assertEqual(payload["model_display_name"], "Classical CV Multi-Space Thresholding")
        self.assertIsNone(payload["damage_metrics"]["damage_summary"]["total_flood_area_m2"])
        self.assertEqual(
            segmenter.segment_image.call_args.args[0].shape,
            (512, 512, 3),
        )

    def test_offline_follow_up_answers_from_same_image_metrics(self):
        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )
        report = FloodLLMEngine(provider="offline").generate_grounded_report(
            metrics,
            [],
            user_question="How many flood-class pixels are predicted?",
        )

        self.assertIn("4 flood-related pixels", report["follow_up_answer"])
        self.assertIn("## Follow-up question", report["markdown_rendered"])

    def test_offline_report_uses_plain_language_and_safe_evacuation_steps(self):
        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )

        report = FloodLLMEngine(provider="offline").generate_grounded_report(metrics, [])
        incident = report["incident_report"]
        markdown = report["markdown_rendered"]

        self.assertIn("In plain language", markdown)
        self.assertIn("What the model estimated", markdown)
        self.assertIn("If you may need to evacuate", markdown)
        self.assertIn("does not show which roads are open or safe", markdown)
        self.assertIn("Never walk, swim, or drive through floodwater.", markdown)
        self.assertEqual(len(incident["evacuation_guidance"]["steps"]), 3)
        self.assertIn("This image cannot confirm whether a road is open or safe.", incident["logistics_and_lifelines"]["traffic_and_access_routes"])
        self.assertNotIn("Road routes remain largely clear", markdown)

    def test_evacuation_follow_up_does_not_infer_a_route_or_order(self):
        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )

        answer = FloodLLMEngine._generate_grounded_answer(
            "Should I evacuate and which route should I use?",
            metrics,
            [],
        )

        self.assertIn("not an evacuation order", answer)
        self.assertIn("designated by local authorities", answer)
        self.assertIn("Never walk, swim, or drive through floodwater.", answer)
        self.assertNotIn("high-ground relief centers", answer)
        self.assertNotIn("safe road segments", answer)

    def test_route_follow_up_does_not_claim_roads_are_passable(self):
        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )

        answer = FloodLLMEngine._generate_grounded_answer(
            "Which roads are passable?",
            metrics,
            [],
        )

        self.assertIn("not a live road-status check", answer)
        self.assertIn("never enter floodwater", answer)
        self.assertNotIn("appearing dry and passable", answer)

    def test_groq_evacuation_answer_is_replaced_with_safe_guidance(self):
        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )
        generated = {
            "incident_report": {
                "severity_classification": {},
                "damage_assessment": {},
                "prioritized_actions": [],
                "retrieved_citations": [],
            },
            "follow_up_answer": "Evacuate now using the road on the east side.",
        }
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{
                "message": {"content": json.dumps(generated)},
            }],
        }).encode("utf-8")

        with patch(
            "report_generation.llm_engine.urllib.request.urlopen",
            return_value=response,
        ):
            report = FloodLLMEngine(api_key="test-key").generate_grounded_report(
                metrics,
                [],
                user_question="Should I evacuate and which route should I use?",
            )

        answer = report["follow_up_answer"]
        self.assertIn("not an evacuation order", answer)
        self.assertIn("designated by local authorities", answer)
        self.assertNotIn("road on the east side", answer)

    def test_pdf_and_docx_exports_include_evacuation_guidance(self):
        from docx import Document
        from report_generation.export_utils import generate_docx_report, generate_pdf_report

        metrics = server.extract_metrics_from_class_mask(
            np.array([[1, 3, 5, 8, 0]], dtype=np.uint8)
        )
        report = FloodLLMEngine(provider="offline").generate_grounded_report(metrics, [])

        with tempfile.TemporaryDirectory() as output_dir:
            docx_path = os.path.join(output_dir, "report.docx")
            pdf_path = os.path.join(output_dir, "report.pdf")
            generate_docx_report(report, docx_path)
            generate_pdf_report(report, pdf_path)

            exported_docx = Document(docx_path)
            docx_text = " ".join(
                [paragraph.text for paragraph in exported_docx.paragraphs]
                + [
                    cell.text
                    for table in exported_docx.tables
                    for row in table.rows
                    for cell in row.cells
                ]
            )
            with open(pdf_path, "rb") as pdf_file:
                pdf_signature = pdf_file.read(5)

        self.assertIn("Evacuation: follow official instructions", docx_text)
        self.assertIn("Do not enter floodwater", docx_text)
        self.assertEqual(pdf_signature, b"%PDF-")


if __name__ == "__main__":
    unittest.main()
