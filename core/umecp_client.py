"""
core/umecp_client.py — Thin Nova-Claw operator console client for EVR-Universe UMECP (/v1/umecp/*).

Ownership boundary:
  UMECP (in evr-universe) owns model registry, lifecycle state, scheduling, reconciliation, and audit.
  Nova-Claw only displays control-plane state and submits explicit operator-authorized requests.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class UmecpClient:
    def __init__(self, base_url: Optional[str] = None, timeout: float = 2.0) -> None:
        self.base_url = (base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        headers: Dict[str, str] = {}
        tok = os.environ.get("EVR_API_KEY") or os.environ.get("EVR_AUTH_TOKEN") or ""
        if tok.strip():
            headers["Authorization"] = f"Bearer {tok.strip()}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def handle_command(self, args_str: str) -> str:
        parts = (args_str or "").strip().split()
        sub = parts[0].lower() if parts else "status"
        try:
            if sub in ("help", "-h", "--help"):
                return (
                    "**UMECP — Model Engineering Console (`/umecp`):**\n"
                    "  /umecp                    — Registry, hardware nodes, drift & audit summary\n"
                    "  /umecp nodes              — Hardware node capabilities & memory ceilings\n"
                    "  /umecp reconcile          — Desired-vs-observed runtime drift check\n"
                    "  /umecp audit              — Recent governance & approval audit trail\n"
                    "  /umecp promote <model>    — Promote an APPROVED model to RELEASED\n"
                    "  /umecp rollback <model>   — Roll back a RELEASED model to its previous version"
                )
            if sub in ("reconcile", "drift"):
                res = self._request("POST", "/v1/umecp/reconcile", {})
                drift = res.get("drift") or []
                if not drift:
                    return "**UMECP Reconciliation:** `0` drift items — desired and observed runtime state match."
                lines = [f"**UMECP Reconciliation:** `{len(drift)}` drift item(s) detected:"]
                for d in drift:
                    lines.append(f"- `{d.get('kind')}` ({d.get('model_id') or 'node'}): {d.get('detail')}")
                return "\n".join(lines)
            if sub == "promote" and len(parts) >= 2:
                res = self._request("POST", "/v1/umecp/promote", {"model_id": parts[1], "actor": "tanner"})
                return f"**UMECP Promoted:** `{res.get('model_id')}` v`{res.get('version')}` → `{res.get('state')}`."
            if sub == "rollback" and len(parts) >= 2:
                reason = " ".join(parts[2:]) or "operator_rollback"
                res = self._request("POST", "/v1/umecp/rollback", {"model_id": parts[1], "actor": "tanner", "reason": reason})
                return f"**UMECP Rolled Back:** `{res.get('model_id')}` → v`{res.get('version')}` (`{res.get('state')}`)."

            status = self._request("GET", "/v1/umecp/status")
            if sub == "nodes":
                lines = ["**UMECP Hardware Nodes:**"]
                for n in status.get("nodes") or []:
                    fmts = ", ".join(n.get("supported_formats") or [])
                    lines.append(
                        f"- `{n['node_id']}` ({n.get('health')}) · {n.get('role')} · "
                        f"reserved `{n.get('reserved_mb', 0)}/{n.get('safe_ceiling_mb', 0)} MB` · formats: `{fmts}`"
                    )
                return "\n".join(lines)
            if sub == "audit":
                entries = status.get("audit_log") or []
                if not entries:
                    return "**UMECP Governance Audit:** no entries recorded yet."
                lines = ["**UMECP Governance Audit (latest):**"]
                for e in entries[-10:]:
                    lines.append(f"- `{e.get('timestamp')}` · `{e.get('actor')}` · `{e.get('action')}` `{e.get('target')}` → **{e.get('outcome')}** ({e.get('detail', '')})")
                return "\n".join(lines)

            return self.format_status(status)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return f"**UMECP Denied (HTTP {exc.code}):** {body}"
        except Exception as exc:
            return f"**UMECP Offline:** could not reach `{self.base_url}/v1/umecp/*` ({exc})."

    @staticmethod
    def format_status(status: Dict[str, Any]) -> str:
        models = status.get("models") or []
        nodes = status.get("nodes") or []
        drift = status.get("drift") or []
        lines = [
            f"**UMECP — Model Engineering Control Plane** (`{len(models)}` models · `{len(nodes)}` nodes · `{len(drift)}` drift)",
        ]
        for n in nodes:
            lines.append(
                f"- **Node `{n['node_id']}`** ({n.get('health')}): reserved `{n.get('reserved_mb', 0)}/{n.get('safe_ceiling_mb', 0)} MB` safe ceiling"
            )
        top_models = ", ".join(f"`{m['model_id']}`[{m.get('state')}]" for m in models[:8])
        if top_models:
            lines.append(f"- **Registry (sample):** {top_models}")
        if drift:
            lines.append(f"- **Drift Alert:** `{len(drift)}` mismatch(es) — run `/umecp reconcile` for details.")
        else:
            lines.append("- **Reconciliation:** `0` drift (desired == observed).")
        return "\n".join(lines)
