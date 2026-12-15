"""Deterministic, side-effect-free adapters for the approved text generators."""

from __future__ import annotations

import random
import textwrap
from typing import Any, Dict

from core.capabilities import CapabilityRegistry, CapabilitySpec
from core.tool_contracts import HealthResult, ToolContext, ToolResult


STYLE_WORDS = {
    "creative": (("shimmering", "ancient", "quiet"), ("forest", "river", "star"), ("whispers", "drifts", "awakens")),
    "16bit": (("pixelated", "glitching", "retro"), ("sprite", "boss", "save point"), ("jumps", "teleports", "respawns")),
    "boring": (("dull", "faded", "plain"), ("room", "chair", "corridor"), ("waits", "rests", "remains")),
    "disney": (("brave", "enchanted", "kind"), ("castle", "kingdom", "adventure"), ("sings", "dances", "discovers")),
    "romantic": (("tender", "radiant", "gentle"), ("heart", "moonlight", "promise"), ("blooms", "cherishes", "shines")),
    "sci_fi": (("quantum", "orbital", "holographic"), ("starship", "android", "colony"), ("orbits", "computes", "navigates")),
    "spooky": (("haunting", "shadowy", "ancient"), ("mansion", "crypt", "forest"), ("lurks", "haunts", "whispers")),
    "wisdom": (("patient", "timeless", "serene"), ("truth", "silence", "journey"), ("reveals", "flows", "connects")),
}


class PureGeneratorAdapter:
    def __init__(self, style: str):
        self.style = style

    def healthcheck(self) -> HealthResult:
        return HealthResult(True, "pure deterministic generator")

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult:
        seed = args.get("seed")
        rng = random.Random(seed)
        length = args.get("length", 1)
        topic = args.get("topic", "").strip()
        adjectives, nouns, verbs = STYLE_WORDS[self.style]
        sentences = []
        for _ in range(length):
            sentence = f"The {rng.choice(adjectives)} {rng.choice(nouns)} {rng.choice(verbs)}"
            if topic:
                sentence += f" near {topic}"
            sentences.append(sentence + ".")
        return ToolResult(True, value="\n".join(sentences), capability=f"creative.generate_{self.style}")


def register_pure_generators(registry: CapabilityRegistry) -> None:
    schema = {
        "type": "object",
        "properties": {
            "seed": {"type": "integer"},
            "length": {"type": "integer", "minimum": 1, "maximum": 20},
            "topic": {"type": "string"},
        },
        "required": [],
        "additionalProperties": False,
    }
    for style in STYLE_WORDS:
        name = f"creative.generate_{style}"
        registry.register(
            CapabilitySpec(
                name=name,
                description=f"Generate deterministic {style} text without filesystem, network, or device access.",
                input_schema=schema,
                output_schema={"type": "string"},
                risk_tier="read",
                timeout_seconds=5,
            ),
            PureGeneratorAdapter(style),
        )
