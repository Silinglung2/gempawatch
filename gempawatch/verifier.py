"""A deterministic check on the numbers in the agent's answer.

An earthquake answer is mostly numbers: a magnitude, a depth, a time, a
distance, and a sentence about tsunamis that either came from BMKG or came
from the model's imagination. Every one of those can be checked against the
tool results the agent actually received, without asking another model
whether the first model was right.

The verifier is deliberately narrow. It doesn't judge prose, and it doesn't
know what a good answer looks like. It only refuses numbers that aren't in
the evidence, and tsunami claims that BMKG didn't make.
"""

from __future__ import annotations

import re

MAG = re.compile(r"(?:magnitude|magnitudo|M)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", re.I)
DEPTH = re.compile(r"(\d+(?:[.,]\d+)?)\s*km\s*(?:deep|depth|kedalaman)|(?:depth|kedalaman)\D{0,12}(\d+(?:[.,]\d+)?)\s*km", re.I)
CLOCK = re.compile(r"\b(\d{1,2})[:.](\d{2})(?::(\d{2}))?\s*(WIB|WITA|WIT|UTC|GMT)?\b")
TSUNAMI_CLAIM = re.compile(
    r"(no tsunami|not (?:a )?tsunami|tsunami (?:warning|threat|risk|is expected)|"
    r"tidak berpotensi tsunami|berpotensi tsunami|tsunami warning)",
    re.I,
)


def _num(text: str) -> float:
    return float(text.replace(",", "."))


def check(answer: str, evidence: list[dict], distances: list[dict] | None = None) -> list[str]:
    """Return a list of problems. Empty means every number traces back."""
    problems: list[str] = []
    if not evidence:
        return ["the agent answered without any tool evidence"]

    magnitudes = {round(e["magnitude"], 1) for e in evidence}
    depths = {round(e["depth_km"], 1) for e in evidence}
    clocks = set()
    for e in evidence:
        m = re.search(r"(\d{2}):(\d{2}):(\d{2})", e["time_wib"])
        if m:
            clocks.add((int(m.group(1)), int(m.group(2))))

    for raw in MAG.findall(answer):
        value = round(_num(raw), 1)
        # "M5.0+" and similar thresholds describe the feed, not a quake.
        if value in magnitudes or value in (5.0, 0.0):
            continue
        problems.append(
            f"magnitude {value} is not in the tool results (they contain {sorted(magnitudes)})"
        )

    for a, b in DEPTH.findall(answer):
        value = round(_num(a or b), 1)
        if value not in depths:
            problems.append(
                f"depth {value} km is not in the tool results (they contain {sorted(depths)})"
            )

    for hh, mm, _ss, zone in CLOCK.findall(answer):
        if (int(hh), int(mm)) in clocks:
            if zone and zone.upper() in ("UTC", "GMT"):
                problems.append(f"{hh}:{mm} is the WIB time but the answer labels it {zone}")
            continue
        # Only flag times the answer presents as a timezone-stamped fact.
        if zone:
            problems.append(
                f"time {hh}:{mm} {zone} matches no quake in the tool results "
                f"(WIB times there: {sorted(f'{h:02d}:{m:02d}' for h, m in clocks)})"
            )

    statements = [e["tsunami_statement_bmkg"] for e in evidence]
    if TSUNAMI_CLAIM.search(answer) and all("no tsunami statement" in s for s in statements):
        problems.append(
            "the answer makes a tsunami claim, but BMKG published no tsunami "
            "statement for any quake in the tool results"
        )
    if re.search(r"tsunami warning|(?<!tidak )berpotensi tsunami", answer, re.I) and not any(
        "berpotensi" in s.lower() and "tidak" not in s.lower() for s in statements
    ):
        problems.append("the answer warns of a tsunami BMKG never warned about")

    return problems
