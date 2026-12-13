#!/usr/bin/env python3
"""
Optional commercial-license verification and offline Ed25519 licensing for Nova-Claw.

- Pure-stdlib RFC 8032 Ed25519 (no external dependencies, no network calls, no telemetry).
- Public key is embedded in the application; the private signing key is NEVER stored in the repo.
- Displays optional commercial license status only; NEVER gates or disables any feature.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

PRODUCT_ID = "nova-claw"

# Embedded Ed25519 public key (32 bytes, base64-encoded).
# Replace with your production public key generated via `scripts/license_admin.py keygen`.
# The corresponding private key must NEVER be committed to this repository or bundled in the app.
EMBEDDED_PUBLIC_KEY_B64 = "lG2Q6yW6+P5X9J7w1nQ4vK8mR2tY5uZ8xC1bN4mP7qA="

VALID_TIERS = (
    "individual",
    "small_business",
    "large_business",
    "enterprise",
    "royalty_10pct",
)

DEFAULT_LICENSE_PATH = Path(
    os.getenv("NOVA_LICENSE_PATH", str(config.APP_DIR / "license.json"))
).expanduser()
DEFAULT_REVOCATION_PATH = Path(
    os.getenv("NOVA_REVOCATIONS_PATH", str(config.APP_DIR / "revoked_licenses.json"))
).expanduser()

# ---------------------------------------------------------------------------
# Minimal pure-Python RFC 8032 Ed25519
# ---------------------------------------------------------------------------
_Q = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _Q - 2, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)
_BY = (4 * pow(5, _Q - 2, _Q)) % _Q


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _Q - 2, _Q)
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = (x * _I) % _Q
    if x % 2 != 0:
        x = _Q - x
    return x


_BX = _xrecover(_BY)
_B = (_BX % _Q, _BY % _Q, 1, (_BX * _BY) % _Q)


def _ed_add(P: tuple[int, int, int, int], Qp: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    X1, Y1, Z1, T1 = P
    X2, Y2, Z2, T2 = Qp
    A = ((Y1 - X1) * (Y2 - X2)) % _Q
    B = ((Y1 + X1) * (Y2 + X2)) % _Q
    C = (T1 * 2 * _D * T2) % _Q
    D = (Z1 * 2 * Z2) % _Q
    E = (B - A) % _Q
    F = (D - C) % _Q
    G = (D + C) % _Q
    H = (B + A) % _Q
    return ((E * F) % _Q, (G * H) % _Q, (F * G) % _Q, (E * H) % _Q)


def _ed_scalarmult(P: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    res = (0, 1, 1, 0)
    cur = P
    while e > 0:
        if e & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        e >>= 1
    return res


def _encodepoint(P: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = P
    zi = pow(z, _Q - 2, _Q)
    x = (x * zi) % _Q
    y = (y * zi) % _Q
    bits = y | ((x & 1) << 255)
    return bits.to_bytes(32, "little")


def _decodepoint(s: bytes) -> Optional[tuple[int, int, int, int]]:
    if len(s) != 32:
        return None
    unclamped = int.from_bytes(s, "little")
    y = unclamped & ((1 << 255) - 1)
    if y >= _Q:
        return None
    x = _xrecover(y)
    if (x & 1) != (unclamped >> 255):
        x = _Q - x
    P = (x, y, 1, (x * y) % _Q)
    # Verify point lies on curve: -x^2 + y^2 == 1 + d*x^2*y^2 (mod q)
    if (-x * x + y * y - 1 - _D * x * x * y * y) % _Q != 0:
        return None
    return P


def _hint(m: bytes) -> int:
    return int.from_bytes(hashlib.sha512(m).digest(), "little")


def _public_from_seed(seed: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _encodepoint(_ed_scalarmult(_B, a))


def generate_ed25519_keypair() -> tuple[str, str]:
    """Return (private_seed_b64, public_key_b64)."""
    seed = secrets.token_bytes(32)
    pub = _public_from_seed(seed)
    return base64.b64encode(seed).decode("ascii"), base64.b64encode(pub).decode("ascii")


def sign_ed25519(message: bytes, private_seed_b64: str) -> str:
    seed = base64.b64decode(private_seed_b64)
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    prefix = h[32:]
    pub = _encodepoint(_ed_scalarmult(_B, a))
    r = _hint(prefix + message) % _L
    R = _encodepoint(_ed_scalarmult(_B, r))
    k = _hint(R + pub + message) % _L
    S = (r + k * a) % _L
    sig = R + S.to_bytes(32, "little")
    return base64.urlsafe_b64encode(sig).decode("ascii")


def verify_ed25519(message: bytes, signature_b64: str, public_key_b64: str) -> bool:
    try:
        sig = base64.urlsafe_b64decode(signature_b64.encode("ascii"))
        pub = base64.b64decode(public_key_b64.encode("ascii"))
    except Exception:
        return False
    if len(sig) != 64 or len(pub) != 32:
        return False
    A = _decodepoint(pub)
    R = _decodepoint(sig[:32])
    if A is None or R is None:
        return False
    S = int.from_bytes(sig[32:], "little")
    if S >= _L:
        return False
    k = _hint(sig[:32] + pub + message) % _L
    left = _ed_scalarmult(_B, S)
    right = _ed_add(R, _ed_scalarmult(A, k))
    return _encodepoint(left) == _encodepoint(right)


# ---------------------------------------------------------------------------
# License Serialization, Revocation & Offline Verification
# ---------------------------------------------------------------------------
def _canonical_payload_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _parse_iso(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_revoked_ids(revocation_path: Optional[Path] = None) -> set[str]:
    path = Path(revocation_path) if revocation_path else DEFAULT_REVOCATION_PATH
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            ids = data.get("revoked_ids", [])
        elif isinstance(data, list):
            ids = data
        else:
            ids = []
        return {str(x).strip() for x in ids if str(x).strip()}
    except Exception:
        return set()


def revoke_license(
    license_id: str,
    *,
    revocation_path: Optional[Path] = None,
    reason: str = "revoked_by_admin",
) -> Path:
    path = Path(revocation_path) if revocation_path else DEFAULT_REVOCATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {"revoked_ids": [], "details": {}}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            pass
    revoked = list(dict.fromkeys([*(existing.get("revoked_ids") or []), license_id]))
    details = dict(existing.get("details") or {})
    details[license_id] = {
        "revoked_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    path.write_text(json.dumps({"revoked_ids": revoked, "details": details}, indent=2) + "\n", encoding="utf-8")
    return path


def issue_license(
    *,
    private_seed_b64: str,
    holder: str,
    tier: str = "individual",
    product: str = PRODUCT_ID,
    valid_days: Optional[int] = 365,
    grace_days: int = 14,
    license_id: Optional[str] = None,
    issued_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    if tier not in VALID_TIERS:
        raise ValueError(f"unsupported tier {tier!r}; expected one of {VALID_TIERS}")
    now = (issued_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires_at = (now + timedelta(days=valid_days)).isoformat() if valid_days is not None else None
    payload: Dict[str, Any] = {
        "license_id": license_id or f"lic_{secrets.token_hex(8)}",
        "product": product,
        "tier": tier,
        "holder": holder.strip(),
        "issued_at": now.isoformat(),
        "expires_at": expires_at,
        "grace_days": max(0, int(grace_days)),
        "offline_only": True,
    }
    sig = sign_ed25519(_canonical_payload_bytes(payload), private_seed_b64)
    return {"payload": payload, "signature": sig}


def verify_license(
    license_path: Optional[Path] = None,
    *,
    product: str = PRODUCT_ID,
    public_key_b64: str = EMBEDDED_PUBLIC_KEY_B64,
    revocation_path: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Verify an optional commercial license file completely offline.
    Always returns `features_gated: False` and `telemetry_enabled: False`.
    """
    target = Path(license_path) if license_path else DEFAULT_LICENSE_PATH
    base = {
        "license_path": str(target),
        "features_gated": False,
        "telemetry_enabled": False,
        "offline": True,
    }
    if not target.is_file():
        return {
            **base,
            "status": "unlicensed",
            "valid": False,
            "tier": None,
            "holder": None,
            "display": "Optional commercial license status: unlicensed (all features enabled; no telemetry)",
        }
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
        payload = doc["payload"]
        signature = str(doc["signature"])
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
    except Exception as exc:
        return {
            **base,
            "status": "invalid_format",
            "valid": False,
            "tier": None,
            "holder": None,
            "error": str(exc),
            "display": f"Optional commercial license status: invalid format ({exc})",
        }

    if not verify_ed25519(_canonical_payload_bytes(payload), signature, public_key_b64):
        return {
            **base,
            "status": "invalid_signature",
            "valid": False,
            "tier": payload.get("tier"),
            "holder": payload.get("holder"),
            "license_id": payload.get("license_id"),
            "display": "Optional commercial license status: invalid or tampered signature",
        }

    if payload.get("product") != product:
        return {
            **base,
            "status": "wrong_product",
            "valid": False,
            "tier": payload.get("tier"),
            "holder": payload.get("holder"),
            "license_id": payload.get("license_id"),
            "display": f"Optional commercial license status: wrong product ({payload.get('product')!r})",
        }

    lic_id = str(payload.get("license_id") or "")
    if lic_id and lic_id in load_revoked_ids(revocation_path):
        return {
            **base,
            "status": "revoked",
            "valid": False,
            "tier": payload.get("tier"),
            "holder": payload.get("holder"),
            "license_id": lic_id,
            "display": f"Optional commercial license status: revoked ({lic_id})",
        }

    check_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires_raw = payload.get("expires_at")
    grace_days = max(0, int(payload.get("grace_days", 14)))
    if expires_raw:
        try:
            expires_dt = _parse_iso(str(expires_raw))
        except Exception as exc:
            return {
                **base,
                "status": "invalid_format",
                "valid": False,
                "error": str(exc),
                "display": "Optional commercial license status: invalid expiration timestamp",
            }
        grace_end = expires_dt + timedelta(days=grace_days)
        if check_time > grace_end:
            return {
                **base,
                "status": "expired",
                "valid": False,
                "tier": payload.get("tier"),
                "holder": payload.get("holder"),
                "license_id": lic_id,
                "expires_at": expires_raw,
                "display": f"Optional commercial license status: expired ({expires_raw})",
            }
        if check_time > expires_dt:
            return {
                **base,
                "status": "grace_period",
                "valid": True,
                "in_grace_period": True,
                "tier": payload.get("tier"),
                "holder": payload.get("holder"),
                "license_id": lic_id,
                "expires_at": expires_raw,
                "grace_ends_at": grace_end.isoformat(),
                "display": f"Optional commercial license status: grace period ({payload.get('tier')} for {payload.get('holder')})",
            }

    return {
        **base,
        "status": "valid",
        "valid": True,
        "in_grace_period": False,
        "tier": payload.get("tier"),
        "holder": payload.get("holder"),
        "license_id": lic_id,
        "expires_at": expires_raw,
        "display": f"Optional commercial license status: valid ({payload.get('tier')} for {payload.get('holder')})",
    }


def list_licenses(directory: Path) -> List[Dict[str, Any]]:
    target = Path(directory)
    if not target.is_dir():
        return []
    results: List[Dict[str, Any]] = []
    for path in sorted(target.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            payload = doc.get("payload") or {}
            if "license_id" in payload:
                results.append({"file": str(path), **payload})
        except Exception:
            continue
    return results
