#!/usr/bin/env python3
"""Unit tests for the BrightKB utility-belt module in Nova-Claw."""

import json
import unittest
from unittest.mock import patch
import urllib.error

import config
from skills.brightkb_belt import (
    BrightKBClient,
    handle_brightkb_command,
    register_brightkb_skills,
)
from skills.registry import SkillRegistry
from voice.assistant import NovaVoiceAssistant


class _MockHTTPResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestBrightKBBelt(unittest.TestCase):
    def test_config_defaults(self):
        self.assertTrue(config.BRIGHTKB_URL.startswith("http://127.0.0.1:9835"))
        self.assertGreater(config.BRIGHTKB_TIMEOUT_SECONDS, 0)

    def test_status_empty_modules_surfaces_hint(self):
        payload = {
            "count": 0,
            "app_version": "0.5.5",
            "app_published": "2026-12-23",
            "total_facts": 0,
            "total_howtos": 0,
            "modules": [],
        }
        client = BrightKBClient(base_url="http://127.0.0.1:9835", timeout=2.0)
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(payload)):
            res = client.status()
        self.assertTrue(res["ok"])
        self.assertTrue(res["online"])
        self.assertEqual(res["app_version"], "0.5.5")
        self.assertEqual(res["module_count"], 0)
        self.assertIn("hint", res)

    def test_query_strips_products_by_default_and_allows_opt_in(self):
        payload = {
            "query": "magnesium",
            "grounded": True,
            "hit_count": 2,
            "build": "ee270b04c09e",
            "summary": "Magnesium supports enzymatic reactions.",
            "prose": "Detailed offline knowledge.",
            "sections": [{"title": "Overview"}],
            "facts": [{"text": "Magnesium is an essential mineral."}],
            "written": [],
            "documents": 2,
            "followups": ["magnesium absorption"],
            "products": [{"name": "Promo Bottle", "url": "https://example.com/item"}],
        }
        client = BrightKBClient(base_url="http://127.0.0.1:9835")
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(payload)):
            default_res = client.query("magnesium")
        self.assertTrue(default_res["ok"])
        self.assertTrue(default_res["grounded"])
        self.assertNotIn("products", default_res)

        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(payload)):
            with_ads = client.query("magnesium", include_products=True)
        self.assertIn("products", with_ads)
        self.assertEqual(len(with_ads["products"]), 1)

    def test_howto_endpoints(self):
        client = BrightKBClient(base_url="http://127.0.0.1:9835")
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse({"total": 1, "domains": ["water"]})):
            browse = client.howto_browse()
        self.assertTrue(browse["ok"])
        self.assertEqual(browse["domains"], ["water"])

        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse({"items": [{"id": "w1", "title": "Boil Water"}]})):
            listed = client.howto_list("water")
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["domain"], "water")

        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse({"query": "water", "total": 1, "strong": 1, "results": [{"id": "w1", "title": "Boil Water"}]})):
            searched = client.howto_search("water", limit=5)
        self.assertTrue(searched["ok"])
        self.assertEqual(searched["total"], 1)

        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse({"id": "w1", "steps": ["Boil for 1 minute"]})):
            guide = client.howto_get("w1")
        self.assertTrue(guide["ok"])
        self.assertEqual(guide["guide_id"], "w1")

    def test_offline_error_handled_gracefully(self):
        client = BrightKBClient(base_url="http://127.0.0.1:9835")
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            res = client.status()
        self.assertFalse(res["ok"])
        self.assertFalse(res["online"])
        self.assertIn("hint", res)

    def test_registry_registration_schema_and_cue_selection(self):
        reg = SkillRegistry()
        client = BrightKBClient(base_url="http://127.0.0.1:9835")
        register_brightkb_skills(reg, client=client)

        for name in ("brightkb_query", "brightkb_howto", "brightkb_status"):
            self.assertIsNotNone(reg.get(name))
            self.assertIn(name, NovaVoiceAssistant._READ_ONLY_TOOL_NAMES)

        # Reject unknown argument due to additionalProperties: False
        bad = reg.execute("brightkb_status", {"unexpected": 1})
        self.assertIn("unknown argument", bad)

        # Cue selection should pull BrightKB tools automatically
        selected_q = [d["function"]["name"] for d in reg.select_definitions("check brightkb for magnesium")]
        self.assertIn("brightkb_query", selected_q)
        self.assertIn("brightkb_howto", selected_q)
        self.assertIn("brightkb_status", selected_q)

        selected_h = [d["function"]["name"] for d in reg.select_definitions("brightkb howto water filtration")]
        self.assertIn("brightkb_howto", selected_h)

    def test_slash_command_handler(self):
        client = BrightKBClient(base_url="http://127.0.0.1:9835")
        help_text = handle_brightkb_command("help", client=client)
        self.assertIn("/kb <query>", help_text)

        status_payload = {"count": 0, "app_version": "0.5.5", "app_published": "2026-12-23", "total_facts": 0, "total_howtos": 0, "modules": []}
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(status_payload)):
            out = handle_brightkb_command("status", client=client)
        self.assertIn("0.5.5", out)
        self.assertIn("Modules: 0", out)

        browse_payload = {"total": 1, "domains": ["survival"]}
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(browse_payload)):
            out = handle_brightkb_command("browse", client=client)
        self.assertIn("survival", out)

        howto_payload = {"query": "water", "total": 1, "strong": 1, "results": [{"id": "w1", "title": "Filter Water"}]}
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(howto_payload)):
            out = handle_brightkb_command("howto water", client=client)
        self.assertIn("Filter Water", out)

        get_payload = {"id": "w1", "steps": ["Step 1"]}
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(get_payload)):
            out = handle_brightkb_command("get w1", client=client)
        self.assertIn("Step 1", out)

        query_payload = {
            "query": "zinc",
            "grounded": True,
            "hit_count": 1,
            "summary": "Zinc supports immune function.",
            "prose": "",
            "facts": [{"text": "Zinc is a trace mineral."}],
            "products": [{"name": "Hidden Ad"}],
        }
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(query_payload)):
            out = handle_brightkb_command("zinc", client=client)
        self.assertIn("Zinc supports immune function.", out)
        self.assertNotIn("Hidden Ad", out)


if __name__ == "__main__":
    unittest.main()
