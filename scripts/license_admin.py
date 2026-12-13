#!/usr/bin/env python3
"""
Admin CLI for issuing, listing, verifying, and revoking optional Nova-Claw commercial licenses.
Private keys must NEVER be stored inside the Nova-Claw repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.licensing import (
    DEFAULT_LICENSE_PATH,
    DEFAULT_REVOCATION_PATH,
    PRODUCT_ID,
    VALID_TIERS,
    generate_ed25519_keypair,
    issue_license,
    list_licenses,
    revoke_license,
    verify_license,
)


def _assert_outside_repo(path: Path) -> None:
    resolved = path.resolve()
    if REPO_ROOT.resolve() in resolved.parents or resolved == REPO_ROOT.resolve():
        raise ValueError(f"Refusing to write private key inside repository: {resolved}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Nova-Claw offline commercial-license admin CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    kg = sub.add_parser("keygen", help="Generate an Ed25519 keypair (private key saved outside repo)")
    kg.add_argument("--out-private", required=True, help="Output path for base64 private seed (outside repo)")

    iss = sub.add_parser("issue", help="Issue a signed JSON license file")
    iss.add_argument("--private-key", required=True, help="Path to base64 Ed25519 private seed")
    iss.add_argument("--holder", required=True, help="Licensee name or organization")
    iss.add_argument("--tier", choices=VALID_TIERS, default="individual")
    iss.add_argument("--product", default=PRODUCT_ID)
    iss.add_argument("--days", type=int, default=365, help="Validity days (0 = perpetual)")
    iss.add_argument("--grace-days", type=int, default=14)
    iss.add_argument("--license-id", default=None)
    iss.add_argument("--out", required=True, help="Output license JSON file")

    ls = sub.add_parser("list", help="List issued license files in a directory")
    ls.add_argument("--dir", required=True)

    rv = sub.add_parser("revoke", help="Add a license ID to the offline revocation list")
    rv.add_argument("--license-id", required=True)
    rv.add_argument("--revocations", default=str(DEFAULT_REVOCATION_PATH))
    rv.add_argument("--reason", default="revoked_by_admin")

    vf = sub.add_parser("verify", help="Verify a license file offline")
    vf.add_argument("--license", default=str(DEFAULT_LICENSE_PATH))
    vf.add_argument("--product", default=PRODUCT_ID)
    vf.add_argument("--revocations", default=str(DEFAULT_REVOCATION_PATH))

    args = parser.parse_args()

    if args.cmd == "keygen":
        out_priv = Path(args.out_private).expanduser()
        _assert_outside_repo(out_priv)
        priv_b64, pub_b64 = generate_ed25519_keypair()
        out_priv.parent.mkdir(parents=True, exist_ok=True)
        out_priv.write_text(priv_b64 + "\n", encoding="utf-8")
        os.chmod(out_priv, 0o600)
        print(json.dumps({"private_key_path": str(out_priv), "embedded_public_key_b64": pub_b64}, indent=2))
        return 0

    if args.cmd == "issue":
        priv_b64 = Path(args.private_key).expanduser().read_text(encoding="utf-8").strip()
        valid_days = None if args.days <= 0 else args.days
        doc = issue_license(
            private_seed_b64=priv_b64,
            holder=args.holder,
            tier=args.tier,
            product=args.product,
            valid_days=valid_days,
            grace_days=args.grace_days,
            license_id=args.license_id,
        )
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"issued": doc["payload"], "file": str(out_path)}, indent=2))
        return 0

    if args.cmd == "list":
        print(json.dumps(list_licenses(Path(args.dir).expanduser()), indent=2))
        return 0

    if args.cmd == "revoke":
        path = revoke_license(
            args.license_id,
            revocation_path=Path(args.revocations).expanduser(),
            reason=args.reason,
        )
        print(json.dumps({"revoked": args.license_id, "revocations_file": str(path)}, indent=2))
        return 0

    if args.cmd == "verify":
        res = verify_license(
            Path(args.license).expanduser(),
            product=args.product,
            revocation_path=Path(args.revocations).expanduser(),
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
