"""Read-only VRChat and Blender inspection adapters."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict

from core.capabilities import CapabilityRegistry, CapabilitySpec
from core.tool_contracts import HealthResult, ToolContext, ToolResult


def _safe_input_path(value: str, context: ToolContext) -> Path:
    path = Path(value).expanduser().resolve()
    roots = [Path(root).expanduser().resolve() for root in context.metadata.get("allowed_roots", [])]
    if not roots or not any(path == root or root in path.parents for root in roots):
        raise PermissionError("input path is outside approved inspection roots")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


class VrchatLogAdapter:
    def healthcheck(self) -> HealthResult:
        return HealthResult(True, "standard-library log inspection")

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult:
        path = _safe_input_path(args["path"], context)
        patterns = args.get("patterns", [r"\[Error\]", r"\[Exception\]", r"OutOfMemoryException", r"Shader compilation failed"])
        compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        matches = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                if any(pattern.search(line) for pattern in compiled):
                    matches.append({"line": line_number, "text": line.rstrip()[:1000]})
        return ToolResult(
            True,
            value={"path": str(path), "matches": matches},
            capability="vrchat.scan_log",
            trace={"mode": "read-only"},
        )


class BlenderInspectionAdapter:
    def healthcheck(self) -> HealthResult:
        executable = shutil.which("blender")
        return HealthResult(bool(executable), executable or "blender executable not found")

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult:
        path = _safe_input_path(args["path"], context)
        executable = shutil.which("blender")
        if not executable:
            return ToolResult(False, error="blender executable not found")
        script = """
import bpy, json
path = {path!r}
bpy.ops.wm.open_mainfile(filepath=path) if path.lower().endswith('.blend') else bpy.ops.import_scene.fbx(filepath=path)
result = {{
  "armatures": [obj.name for obj in bpy.context.scene.objects if obj.type == "ARMATURE"],
  "meshes": [obj.name for obj in bpy.context.scene.objects if obj.type == "MESH"]
}}
print("NOVA_RESULT=" + json.dumps(result))
""".format(path=str(path))
        with tempfile.TemporaryDirectory(prefix="nova-blender-inspect-") as tmp:
            script_path = Path(tmp) / "inspect.py"
            script_path.write_text(script, encoding="utf-8")
            proc = subprocess.run(
                [executable, "--background", "--factory-startup", "--python", str(script_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        marker = next((line for line in proc.stdout.splitlines() if line.startswith("NOVA_RESULT=")), None)
        if proc.returncode != 0 or marker is None:
            detail = (proc.stderr or proc.stdout).strip()[-1000:]
            return ToolResult(False, error=f"blender inspection failed: {detail}")
        return ToolResult(True, {"input": str(path), **json.loads(marker.removeprefix("NOVA_RESULT="))})


def register_inspection_capabilities(registry: CapabilityRegistry) -> None:
    path_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "patterns": {"type": "array"},
        },
        "required": ["path"],
        "additionalProperties": False,
    }
    registry.register(
        CapabilitySpec("vrchat.scan_log", "Read-only scan of a VRChat log.", path_schema, {"type": "object"}, "read", timeout_seconds=10),
        VrchatLogAdapter(),
    )
    registry.register(
        CapabilitySpec("blender.inspect", "Read-only Blender scene or FBX inspection.", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}, {"type": "object"}, "read", platforms=("darwin", "linux", "win32"), timeout_seconds=30),
        BlenderInspectionAdapter(),
    )
