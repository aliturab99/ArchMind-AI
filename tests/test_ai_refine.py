import base64
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon

from ai_refine import (
    _request_data,
    _normalize_connections,
    _validate_rooms,
    refine_plan,
)
from clean import clean
from render import render_plan


class RefinedRoomValidationTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "outline": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "scale": 1,
            "rooms": [
                [0, [[0, 0], [5, 0], [5, 10], [0, 10]]],
                [2, [[5, 0], [10, 0], [10, 10], [5, 10]]],
            ],
        }

    def test_accepts_valid_rooms_sharing_a_wall(self):
        revised = [
            [0, [[0, 0], [4, 0], [4, 10], [0, 10]]],
            [2, [[4, 0], [10, 0], [10, 10], [4, 10]]],
        ]

        self.assertEqual(_validate_rooms(self.plan, revised), revised)

    def test_rejects_changed_room_type_or_count(self):
        changed_type = [
            [1, [[0, 0], [5, 0], [5, 10], [0, 10]]],
            [2, [[5, 0], [10, 0], [10, 10], [5, 10]]],
        ]

        with self.assertRaisesRegex(ValueError, "type or shape"):
            _validate_rooms(self.plan, changed_type)
        with self.assertRaisesRegex(ValueError, "number of rooms"):
            _validate_rooms(self.plan, changed_type[:1])

    def test_rejects_invalid_or_outside_room_geometry(self):
        outside = [
            [0, [[-2, 0], [5, 0], [5, 10], [-2, 10]]],
            [2, [[5, 0], [10, 0], [10, 10], [5, 10]]],
        ]
        overlapping = [
            [0, [[0, 0], [7, 0], [7, 10], [0, 10]]],
            [2, [[5, 0], [10, 0], [10, 10], [5, 10]]],
        ]

        with self.assertRaisesRegex(ValueError, "outside"):
            _validate_rooms(self.plan, outside)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            _validate_rooms(self.plan, overlapping)

    def test_cleans_overlapping_ai_rooms_before_final_validation(self):
        overlapping = [
            [0, [[0, 0], [7, 0], [7, 10], [0, 10]]],
            [2, [[5, 0], [10, 0], [10, 10], [5, 10]]],
        ]

        validated = _validate_rooms(self.plan, overlapping, allow_overlaps=True)
        cleaned = clean({**self.plan, "rooms": validated})

        self.assertEqual(len(_validate_rooms(self.plan, cleaned["rooms"])), 2)

    def test_validates_door_connections_and_swing_direction(self):
        connections = [{
            "room_a": 0,
            "room_b": 1,
            "kind": "door",
            "swing_into": 1,
        }]

        self.assertEqual(_normalize_connections(2, connections), (connections, []))

    def test_invalid_connections_fall_back_instead_of_failing_refinement(self):
        normalized, warnings = _normalize_connections(
            2,
            [{"room_a": 0, "room_b": 1, "kind": "door", "swing_into": 9}],
        )

        self.assertEqual(normalized[0]["swing_into"], 0)
        self.assertTrue(warnings)

    def test_renderer_returns_connection_aware_png_bytes(self):
        plan = {
            **self.plan,
            "door": [5, 0],
            "connections": [{
                "room_a": 0,
                "room_b": 1,
                "kind": "door",
                "swing_into": 1,
            }],
        }

        image, missing = render_plan(plan)

        self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(missing, [])

    def test_renderer_shows_preview_when_ai_connections_do_not_touch(self):
        plan = {
            "outline": self.plan["outline"],
            "scale": 1,
            "door": [5, 0],
            "rooms": [
                [0, [[0, 0], [4, 0], [4, 4], [0, 4]]],
                [2, [[6, 6], [10, 6], [10, 10], [6, 10]]],
            ],
            "connections": [{
                "room_a": 0,
                "room_b": 1,
                "kind": "door",
                "swing_into": 1,
            }],
        }

        image, missing = render_plan(plan)

        self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(missing)

    def test_refinement_keeps_the_result_in_memory(self):
        revised = {
            "rooms": [
                [0, [[-1, 0], [5, 0], [5, 10], [-1, 10]]],
                self.plan["rooms"][1],
            ],
            "connections": [{
                "room_a": 0,
                "room_b": 1,
                "kind": "door",
                "swing_into": 1,
            }],
        }
        response_body = {
            "choices": [{"message": {"content": json.dumps(revised)}}],
        }

        class MockResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(response_body).encode("utf-8")

        fake_pipeline = types.ModuleType("pipeline")
        fake_pipeline.read_request = lambda requirements: ([], [])
        fake_pipeline.links_of = lambda requirements, wanted: []
        fake_pipeline.check = lambda *args: ([], [])
        requirements = {"rooms": []}

        with tempfile.TemporaryDirectory() as temp_dir:
            plan_path = Path(temp_dir, "plan.json")
            image_path = Path(temp_dir, "plan_arch.png")
            source_plan = {**self.plan, "door": [5, 0]}
            original_json = json.dumps(source_plan)
            plan_path.write_text(original_json, encoding="utf-8")
            image_path.write_bytes(b"source image")
            existing_files = set(Path(temp_dir).iterdir())

            with patch.dict(sys.modules, {"pipeline": fake_pipeline}):
                with patch("ai_refine.urlopen", return_value=MockResponse()):
                    result = refine_plan(
                        {
                            "plan": str(plan_path),
                            "image": str(image_path),
                            "met": [],
                            "not_met": [],
                            "ignored": [],
                        },
                        requirements,
                        "openai",
                        "test-key",
                    )

            self.assertEqual(set(Path(temp_dir).iterdir()), existing_files)
            self.assertEqual(plan_path.read_text(encoding="utf-8"), original_json)
            self.assertTrue(result["image_data"].startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(result["plan_data"]["connections"], revised["connections"])
            outline = Polygon(self.plan["outline"])
            for _, points in result["plan_data"]["rooms"]:
                self.assertTrue(outline.covers(Polygon(points)))

    def test_openai_request_includes_the_plan_and_drawing(self):
        url, headers, body = _request_data(
            "openai", "test-key", b"png-bytes", self.plan, {}, {"rooms": []}
        )

        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        content = body["messages"][0]["content"]
        self.assertIn('"outline"', content[0]["text"])
        self.assertIn('"connections"', content[0]["text"])
        self.assertEqual(
            content[1]["image_url"]["url"],
            "data:image/png;base64," + base64.b64encode(b"png-bytes").decode("ascii"),
        )

    def test_gemini_request_includes_the_plan_and_drawing(self):
        url, headers, body = _request_data(
            "gemini", "test-key", b"png-bytes", self.plan, {}, {"rooms": []}
        )

        self.assertIn("models/gemini-2.5-pro:generateContent", url)
        self.assertEqual(headers["x-goog-api-key"], "test-key")
        parts = body["contents"][0]["parts"]
        self.assertIn('"outline"', parts[0]["text"])
        self.assertEqual(
            parts[1]["inline_data"]["data"],
            base64.b64encode(b"png-bytes").decode("ascii"),
        )


if __name__ == "__main__":
    unittest.main()
