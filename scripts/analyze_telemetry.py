#!/usr/bin/env python3
"""Analyze live evrd + Nova-Claw telemetry and output prioritized improvement insights."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from core.improvement_telemetry import analyze_all_telemetry, format_insights_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print raw JSON report instead of Markdown")
    parser.add_argument("--save-desktop", action="store_true", help="Save Markdown report to ~/Desktop/DeepClaw_Notes/Nova_EVR_Telemetry_Report.md")
    args = parser.parse_args()

    report = analyze_all_telemetry()
    md = format_insights_markdown(report)
    if args.save_desktop:
        out_path = Path.home() / "Desktop" / "DeepClaw_Notes" / "Nova_EVR_Telemetry_Report.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md + "\n", encoding="utf-8")
        print(f"Saved report to {out_path}", file=sys.stderr)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
