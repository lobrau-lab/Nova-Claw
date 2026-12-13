#!/usr/bin/env python3
"""Unit tests for Nova-Claw optional Ed25519 offline commercial licensing."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from core.licensing import (
    EMBEDDED_PUBLIC_KEY_B64,
    PRODUCT_ID,
    generate_ed25519_keypair,
    issue_license,
    list_licenses,
    revoke_license,
    sign_ed25519,
    verify_ed25519,
    verify_license,
)


class LicensingTests(unittest.TestCase):
    def setUp(self):
        self.priv, self.pub = generate_ed25519_keypair()
        self.now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)

    def test_valid_license_and_non_gating(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Acme Studio",
                tier="small_business",
                valid_days=365,
                grace_days=14,
                issued_at=self.now,
            )
            lic_path.write_text(json.dumps(doc), encoding="utf-8")
            res = verify_license(lic_path, public_key_b64=self.pub, now=self.now + timedelta(days=10))
            self.assertEqual(res["status"], "valid")
            self.assertTrue(res["valid"])
            self.assertFalse(res["features_gated"])
            self.assertFalse(res["telemetry_enabled"])
            self.assertIn("Optional commercial license status:", res["display"])
            self.assertEqual(len(list_licenses(Path(td))), 1)

    def test_invalid_format_and_missing_license(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            res_missing = verify_license(missing, public_key_b64=self.pub)
            self.assertEqual(res_missing["status"], "unlicensed")
            self.assertFalse(res_missing["features_gated"])

            bad = Path(td) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            res_bad = verify_license(bad, public_key_b64=self.pub)
            self.assertEqual(res_bad["status"], "invalid_format")
            self.assertFalse(res_bad["features_gated"])

    def test_expired_and_grace_period(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Solo Dev",
                tier="individual",
                valid_days=30,
                grace_days=14,
                issued_at=self.now,
            )
            lic_path.write_text(json.dumps(doc), encoding="utf-8")

            in_grace = verify_license(lic_path, public_key_b64=self.pub, now=self.now + timedelta(days=35))
            self.assertEqual(in_grace["status"], "grace_period")
            self.assertTrue(in_grace["valid"])
            self.assertTrue(in_grace["in_grace_period"])
            self.assertFalse(in_grace["features_gated"])

            past_grace = verify_license(lic_path, public_key_b64=self.pub, now=self.now + timedelta(days=45))
            self.assertEqual(past_grace["status"], "expired")
            self.assertFalse(past_grace["valid"])
            self.assertFalse(past_grace["features_gated"])

    def test_tampered_payload_fails_signature(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Indie User",
                tier="individual",
                issued_at=self.now,
            )
            doc["payload"]["tier"] = "enterprise"
            lic_path.write_text(json.dumps(doc), encoding="utf-8")
            res = verify_license(lic_path, public_key_b64=self.pub, now=self.now)
            self.assertEqual(res["status"], "invalid_signature")
            self.assertFalse(res["valid"])
            self.assertFalse(res["features_gated"])

    def test_wrong_product(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Studio",
                tier="large_business",
                product="other-product",
                issued_at=self.now,
            )
            lic_path.write_text(json.dumps(doc), encoding="utf-8")
            res = verify_license(lic_path, product=PRODUCT_ID, public_key_b64=self.pub, now=self.now)
            self.assertEqual(res["status"], "wrong_product")
            self.assertFalse(res["valid"])

    def test_offline_verification_makes_no_network_calls(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Airgapped Lab",
                tier="enterprise",
                valid_days=None,
                issued_at=self.now,
            )
            lic_path.write_text(json.dumps(doc), encoding="utf-8")
            with patch("urllib.request.urlopen", side_effect=AssertionError("network must not be called")):
                res = verify_license(lic_path, public_key_b64=self.pub, now=self.now + timedelta(days=3650))
            self.assertEqual(res["status"], "valid")
            self.assertTrue(res["offline"])
            self.assertFalse(res["telemetry_enabled"])

    def test_revoked_license(self):
        with tempfile.TemporaryDirectory() as td:
            lic_path = Path(td) / "license.json"
            rev_path = Path(td) / "revoked.json"
            doc = issue_license(
                private_seed_b64=self.priv,
                holder="Revoked Corp",
                tier="small_business",
                license_id="lic_revoke_me",
                issued_at=self.now,
            )
            lic_path.write_text(json.dumps(doc), encoding="utf-8")
            revoke_license("lic_revoke_me", revocation_path=rev_path, reason="chargeback")
            res = verify_license(
                lic_path,
                public_key_b64=self.pub,
                revocation_path=rev_path,
                now=self.now,
            )
            self.assertEqual(res["status"], "revoked")
            self.assertFalse(res["valid"])
            self.assertFalse(res["features_gated"])

    def test_rfc8032_ed25519_roundtrip_and_embedded_key_shape(self):
        import base64

        self.assertEqual(len(base64.b64decode(EMBEDDED_PUBLIC_KEY_B64)), 32)
        sig = sign_ed25519(b"nova-claw-test", self.priv)
        self.assertTrue(verify_ed25519(b"nova-claw-test", sig, self.pub))
        self.assertFalse(verify_ed25519(b"nova-claw-tampered", sig, self.pub))


if __name__ == "__main__":
    unittest.main()
