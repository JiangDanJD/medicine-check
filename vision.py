"""Verify one medicine packet from its photos. Uses only OpenAI: no robot needed.

    uv run vision.py front.jpg back.jpg     verify two saved photos
    uv run vision.py front.jpg              front only
    uv run vision.py front.jpg back.jpg --pre-turn=90  turn the inputs first, to test orientation handling
    uv run vision.py --rule                 show how the tray is chosen, no model call

The photos are first turned upright, whichever way they were taken. Then the model
reads the dispensing label, identifies the product actually in the packet
(from its packaging or from visible medicine), compares the two feature by feature, and
gives a verdict. The tray is
then chosen by the fixed rule in choose_tray(), not by the model.

If reference.md exists next to this file, its text is given to the model as the
list of known medicines and what each should look like.
"""

import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from PIL import Image

from robot import HERE, choose

MIN_CONFIDENCE = 0.7
PROMPT = """You verify a dispensed medicine packet that a robot gripper holds in front of a camera.
You get two photos of the same packet, one of each side. The photos may be rotated or upside
down. Ignore the gripper fingers, the table, other objects and anything in the background.

A dispensed packet carries two things:
- the DISPENSING LABEL: the sticker a pharmacy or clinic prints, with the medicine name,
  strength, dose form, quantity and directions for the patient;
- the PRODUCT actually supplied: either the manufacturer's own packaging (brand, strength, dose
  form, flavour or variant, quantity), or the medicine itself if it is visible through the packet.
Either one may be on either side.

Work through these steps in order and report each one.

1. LABEL. Find the dispensing label and read the medicine name, strength, dose form, variant
   and quantity. Read the medicine name letter by letter: many medicine names look alike, and a
   wrong name is the worst mistake you can make here. Copy only what you can read. If the name
   is cut off by the edge of the photo, blurred, or you are not sure of every part of it, the
   label is not readable. Never include a person's name, address or phone number.
2. EXPECTED. Say what the label says the packet should contain.
3. PRODUCT. Identify what is actually in the packet. For a manufacturer's carton or blister,
   read its printed identity. For loose medicine, describe what is visible: dose form, colour,
   shape, markings, count. If you can do neither, the product is not identified.
4. COMPARISON. Compare label and product feature by feature: name, strength, dose form,
   variant or flavour, quantity. Treat a brand name and its usual abbreviation as the same.
   Mark each feature yes, no, or unknown when one side does not show it.
5. VERDICT.
   - match: the label is readable, the product is identified, the name and the dose form both
     agree, and no feature disagrees.
   - mismatch: at least one feature clearly disagrees.
   - cannot_verify: the label is unreadable, or the product cannot be identified, or the name
     could not be compared.

Never fill in a detail from one side using the other. Give a confidence from 0 to 1 in your
verdict, and explain it in two or three sentences."""

VERDICT = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "label_readable", "label", "expected_contents", "contents_visible",
        "observed_contents", "comparison", "verdict", "confidence", "reasoning",
    ],
    "properties": {
        "label_readable": {"type": "boolean"},
        "label": {"type": "string", "description": "Dispensing label: name, strength, form, variant, quantity. No personal details."},
        "expected_contents": {"type": "string", "description": "What the dispensing label says the packet should contain."},
        "contents_visible": {"type": "boolean", "description": "True if the actual product was identified, from its packaging or from visible medicine."},
        "observed_contents": {"type": "string", "description": "The product actually in the packet, as identified."},
        "comparison": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["feature", "expected", "observed", "agrees"],
                "properties": {
                    "feature": {"type": "string"},
                    "expected": {"type": "string"},
                    "observed": {"type": "string"},
                    "agrees": {"type": "string", "enum": ["yes", "no", "unknown"]},
                },
            },
        },
        "verdict": {"type": "string", "enum": ["match", "mismatch", "cannot_verify"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reasoning": {"type": "string"},
    },
}


def turned(jpeg: bytes, degrees: int) -> bytes:
    """The photo rotated by a multiple of 90 degrees, so printed text reads the right way up.
    The packet turns with the wrist between the two show poses, so the second photo is
    usually upside down, and upside-down text is read less reliably."""
    degrees %= 360
    if degrees == 0:
        return jpeg
    picture = Image.open(io.BytesIO(jpeg)).rotate(degrees, expand=True)
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=92)
    return out.getvalue()


ORIENT_PROMPT = """Each image is a photo of a medicine packet held in a robot gripper. The camera
or the packet may be turned, so the printed text can be sideways or upside down.
For each image, in the order given, say how many degrees the image must be turned clockwise so
that the main printed text on the held packet reads upright, left to right: 0, 90, 180 or 270.
Judge only from the text printed on the packet in the gripper, not from the background."""

ORIENT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["turns"],
    "properties": {"turns": {"type": "array", "items": {"type": "integer", "enum": [0, 90, 180, 270]}}},
}


def small(jpeg: bytes, longest: int = 768) -> bytes:
    """A reduced copy, enough to tell which way up the text is."""
    picture = Image.open(io.BytesIO(jpeg))
    picture.thumbnail((longest, longest))
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=85)
    return out.getvalue()


async def upright(client: AsyncOpenAI, photos: list[bytes]) -> tuple[list[bytes], list[int]]:
    """Turn every photo so its printed text reads the right way up, whatever way the phone
    or the wrist was turned when it was taken. Returns the photos and the clockwise turns used."""
    content = [{"type": "input_text", "text": ORIENT_PROMPT}, *(image_part(small(photo)) for photo in photos)]
    try:
        response = await client.responses.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"),
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "orientation", "strict": True, "schema": ORIENT}},
        )
        turns = json.loads(response.output_text)["turns"]
    except Exception as problem:  # the verdict matters more than the tidy-up, so read them as they are
        print(f"  could not work out the photo orientation ({type(problem).__name__}); reading them as taken")
        turns = []
    if len(turns) != len(photos):
        turns = [0] * len(photos)
    # PIL turns anticlockwise for positive angles, hence the minus sign.
    return [turned(photo, -turn) for photo, turn in zip(photos, turns, strict=True)], turns


def image_part(jpeg: bytes) -> dict:
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}


async def check_packet(front: bytes, back: bytes | None = None) -> dict:
    """Ask the model to verify one packet. Adds the tray and the reason it was chosen."""
    reference = HERE / "reference.md"
    text = PROMPT + (f"\n\nKnown medicines:\n{reference.read_text()}" if reference.exists() else "")
    photos = [front] if back is None else [front, back]
    started = time.monotonic()
    async with AsyncOpenAI() as client:
        photos, turns = await upright(client, photos)
        content = [{"type": "input_text", "text": text}, *(image_part(photo) for photo in photos)]
        response = await client.responses.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"),
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "verification", "strict": True, "schema": VERDICT}},
        )
    verdict = json.loads(response.output_text)
    verdict["photos_turned_clockwise"] = turns
    verdict["seconds"] = round(time.monotonic() - started, 1)
    return with_tray(verdict)


def choose_tray(verdict: dict) -> tuple[str, str]:
    """The sorting rule. MATCH needs every condition; anything else goes to UNMATCH,
    so a packet is never passed on the strength of a guess."""
    if not verdict["label_readable"]:
        return "unmatch", "the label could not be read"
    if not verdict["contents_visible"]:
        return "unmatch", "the product in the packet could not be identified"
    if verdict["verdict"] == "mismatch":
        return "unmatch", "the product does not agree with the dispensing label"
    if verdict["verdict"] != "match":
        return "unmatch", "too little could be checked to verify it"
    if any(item["agrees"] == "no" for item in verdict["comparison"]):
        return "unmatch", "a compared feature disagrees"
    if verdict["confidence"] < MIN_CONFIDENCE:
        return "unmatch", f"confidence {verdict['confidence']:.2f} is below {MIN_CONFIDENCE}"
    return "match", "label readable, product identified, every checked feature agrees"


def with_tray(verdict: dict) -> dict:
    verdict["tray"], verdict["tray_reason"] = choose_tray(verdict)
    return verdict


def typed_verdict(matches: bool, source: str) -> dict:
    """A verdict that did not come from the model: a person's answer or a motion test."""
    return with_tray({
        "label_readable": True, "label": source, "expected_contents": source,
        "contents_visible": True, "observed_contents": source, "comparison": [],
        "verdict": "match" if matches else "mismatch", "confidence": 1.0,
        "reasoning": source, "seconds": 0.0,
    })


def explain(verdict: dict, indent: str = "  ") -> str:
    """The reasoning as lines of text, for the run log."""
    marks = {"yes": "agrees", "no": "DISAGREES", "unknown": "not checkable"}
    lines = [f"photos     turned {verdict['photos_turned_clockwise']} degrees clockwise to read upright"] if verdict.get("photos_turned_clockwise") else []
    lines += [
        f"label      {verdict['label']}" + ("" if verdict["label_readable"] else "  (not readable)"),
        f"expected   {verdict['expected_contents']}",
        f"product    {verdict['observed_contents']}" + ("" if verdict["contents_visible"] else "  (not identified)"),
    ]
    lines += [
        f"compare    {item['feature']}: label {item['expected']}, product {item['observed']} -> {marks[item['agrees']]}"
        for item in verdict["comparison"]
    ]
    lines += [
        f"verdict    {verdict['verdict']} with confidence {verdict['confidence']:.2f}",
        f"reasoning  {verdict['reasoning']}",
        f"tray       {verdict['tray'].upper()}: {verdict['tray_reason']}",
    ]
    return "\n".join(indent + line for line in lines)


RULE_EXAMPLES = [
    ("clear match", dict(label_readable=True, contents_visible=True, verdict="match", confidence=0.92, agrees="yes")),
    ("wrong pills", dict(label_readable=True, contents_visible=True, verdict="mismatch", confidence=0.88, agrees="no")),
    ("unknown product", dict(label_readable=True, contents_visible=False, verdict="cannot_verify", confidence=0.1, agrees="unknown")),
    ("blurred label", dict(label_readable=False, contents_visible=True, verdict="cannot_verify", confidence=0.3, agrees="unknown")),
    ("unsure match", dict(label_readable=True, contents_visible=True, verdict="match", confidence=0.55, agrees="yes")),
]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--rule":
        for name, case in RULE_EXAMPLES:
            agrees = case.pop("agrees")
            case["comparison"] = [{"feature": "dose form", "expected": "", "observed": "", "agrees": agrees}]
            tray, why = choose_tray(case)
            print(f"{name:14} -> {tray.upper():8} {why}")
        raise SystemExit(0)
    choose(sim=True)  # only to load OPENAI_API_KEY from .env; no robot is contacted
    names = [name for name in sys.argv[1:] if not name.startswith("--")][:2]
    photos = [Path(name).read_bytes() for name in names]
    for flag in sys.argv:  # --pre-turn=90 turns every input photo first, to test orientation handling
        if flag.startswith("--pre-turn="):
            photos = [turned(photo, int(flag.split("=")[1])) for photo in photos]
    result = asyncio.run(check_packet(*photos))
    print(explain(result, indent=""))
    print(f"(model answered in {result['seconds']} s)")
