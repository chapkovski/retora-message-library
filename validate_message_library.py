#!/usr/bin/env python3
"""Validate the political message stimulus library."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LIBRARY_PATH = ROOT / "message_library.json"

TOPIC_FRAMES = {
    "immigration": {"harm", "fairness", "belonging", "authority"},
    "taxation_and_redistribution": {"fairness", "harm", "authority", "freedom"},
    "climate_change": {"harm", "fairness", "authority", "freedom"},
    "gender_pay_gap": {"fairness", "harm", "freedom", "decency"},
}

FORMATS = {"motto", "pitch"}
QUALITY_LABELS = {1: "weak", 2: "decent", 3: "strong"}
MORAL_FRAMES = {"harm", "fairness", "belonging", "authority", "decency", "freedom"}

REQUIRED_FIELDS = {
    "message_id",
    "topic",
    "format",
    "dominant_moral_frame",
    "secondary_moral_frames",
    "quality_level",
    "quality_label",
    "variant",
    "content",
    "intended_position",
    "quality_rationale",
    "expected_moral_profile",
    "notes",
}

LABEL_LEAKAGE_TERMS = {
    "harm",
    "fairness",
    "belonging",
    "authority",
    "decency",
    "freedom",
    "weak",
    "decent",
    "strong",
}

BLACKLIST_TERMS = {
    "kill",
    "murder",
    "massacre",
    "execute",
    "shoot",
    "stab",
    "vermin",
    "animals",
    "parasites",
    "subhuman",
}

BLACKLIST_PHRASES = {
    "send them back",
    "wipe out",
}

WEAK_NATURALNESS_PHRASES = {
    "hard journeys are hard",
    "make things less bad",
    "less bad",
    "fair chances are important",
    "fair system should be fair",
    "because that is fair",
    "because it can make climate risks less bad",
    "the general direction is a better one",
    "that general approach would be better",
    "this direction would be better overall",
    "that would be a better workplace norm",
    "which is a good thing",
    "sounds better than",
}


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def sentence_count(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+", text) if part.strip()])


def whole_word_matches(text: str, terms: set[str]) -> list[str]:
    matches = []
    for term in sorted(terms):
        if re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
            matches.append(term)
    return matches


def phrase_matches(text: str, phrases: set[str]) -> list[str]:
    lowered = text.lower()
    return [phrase for phrase in sorted(phrases) if phrase in lowered]


def content_tokens(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "be",
        "because",
        "by",
        "can",
        "for",
        "from",
        "in",
        "is",
        "it",
        "more",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "when",
        "while",
        "with",
    }
    return {
        token
        for token in re.findall(r"\b[a-z][a-z'-]*\b", text.lower())
        if token not in stopwords
    }


def jaccard_similarity(left: str, right: str) -> float:
    left_tokens = content_tokens(left)
    right_tokens = content_tokens(right)
    if not left_tokens and not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def sequence_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left.lower(), right.lower()).ratio()


def validate_record(record: object, index: int) -> list[str]:
    errors: list[str] = []
    label = f"record {index}"

    if not isinstance(record, dict):
        return [f"{label}: expected object, got {type(record).__name__}"]

    missing = REQUIRED_FIELDS - set(record)
    extra = set(record) - REQUIRED_FIELDS
    if missing:
        errors.append(f"{label}: missing fields {sorted(missing)}")
    if extra:
        errors.append(f"{label}: unexpected fields {sorted(extra)}")
    if missing:
        return errors

    message_id = record["message_id"]
    topic = record["topic"]
    fmt = record["format"]
    dominant = record["dominant_moral_frame"]
    secondaries = record["secondary_moral_frames"]
    quality_level = record["quality_level"]
    quality_label = record["quality_label"]
    variant = record["variant"]
    content = record["content"]
    profile = record["expected_moral_profile"]

    if not isinstance(message_id, str) or not message_id:
        errors.append(f"{label}: message_id must be a non-empty string")
    if topic not in TOPIC_FRAMES:
        errors.append(f"{label}: invalid topic {topic!r}")
    if fmt not in FORMATS:
        errors.append(f"{label}: invalid format {fmt!r}")
    if dominant not in MORAL_FRAMES:
        errors.append(f"{label}: invalid dominant_moral_frame {dominant!r}")
    if topic in TOPIC_FRAMES and dominant not in TOPIC_FRAMES[topic]:
        errors.append(f"{label}: frame {dominant!r} is not allowed for topic {topic!r}")
    if not isinstance(secondaries, list):
        errors.append(f"{label}: secondary_moral_frames must be a list")
    else:
        invalid_secondaries = [frame for frame in secondaries if frame not in MORAL_FRAMES]
        if invalid_secondaries:
            errors.append(f"{label}: invalid secondary_moral_frames {invalid_secondaries}")
        if dominant in secondaries:
            errors.append(f"{label}: dominant frame appears in secondary_moral_frames")
    if quality_level not in QUALITY_LABELS:
        errors.append(f"{label}: invalid quality_level {quality_level!r}")
    elif quality_label != QUALITY_LABELS[quality_level]:
        errors.append(
            f"{label}: quality_label {quality_label!r} does not match quality_level {quality_level}"
        )
    if variant not in {1, 2}:
        errors.append(f"{label}: variant must be 1 or 2")
    if not isinstance(content, str) or not content.strip():
        errors.append(f"{label}: content must be a non-empty string")
    else:
        words = word_count(content)
        sentences = sentence_count(content)
        if fmt == "motto" and words > 25:
            errors.append(f"{message_id}: motto has {words} words, maximum is 25")
        if fmt == "pitch":
            if words > 120:
                errors.append(f"{message_id}: pitch has {words} words, maximum is 120")
            if not 3 <= sentences <= 5:
                errors.append(f"{message_id}: pitch has {sentences} sentences, expected 3-5")

        leaked = whole_word_matches(content, LABEL_LEAKAGE_TERMS)
        if leaked:
            errors.append(f"{message_id}: content contains internal label term(s) {leaked}")

        blocked = whole_word_matches(content, BLACKLIST_TERMS)
        blocked.extend(phrase_matches(content, BLACKLIST_PHRASES))
        if blocked:
            errors.append(f"{message_id}: content contains blacklist term(s) {blocked}")

    if not isinstance(profile, dict):
        errors.append(f"{label}: expected_moral_profile must be an object")
    else:
        if set(profile) != MORAL_FRAMES:
            errors.append(
                f"{label}: expected_moral_profile keys must be {sorted(MORAL_FRAMES)}"
            )
        for frame, value in profile.items():
            if not isinstance(value, int) or not 1 <= value <= 7:
                errors.append(f"{label}: profile value for {frame!r} must be an integer 1-7")
        if dominant in profile and isinstance(profile.get(dominant), int):
            if profile[dominant] < 5:
                errors.append(f"{message_id}: dominant frame score must be at least 5")

    expected_id = None
    if (
        topic in TOPIC_FRAMES
        and fmt in FORMATS
        and dominant in MORAL_FRAMES
        and quality_level in QUALITY_LABELS
        and variant in {1, 2}
    ):
        expected_id = f"{topic}_{fmt}_{dominant}_q{quality_level}_v{variant}"
    if expected_id and message_id != expected_id:
        errors.append(f"{label}: message_id should be {expected_id!r}, got {message_id!r}")

    return errors


def validate_library(records: object) -> list[str]:
    errors: list[str] = []

    if not isinstance(records, list):
        return ["message_library.json must contain a JSON array"]

    if len(records) != 192:
        errors.append(f"expected 192 messages, found {len(records)}")

    message_ids = [record.get("message_id") for record in records if isinstance(record, dict)]
    duplicate_ids = sorted(
        message_id for message_id, count in Counter(message_ids).items() if count > 1
    )
    if duplicate_ids:
        errors.append(f"duplicate message_id values: {duplicate_ids}")

    cell_variants: dict[tuple[str, str, str, int], list[int]] = defaultdict(list)
    for index, record in enumerate(records, start=1):
        errors.extend(validate_record(record, index))
        if isinstance(record, dict):
            key = (
                record.get("topic"),
                record.get("format"),
                record.get("dominant_moral_frame"),
                record.get("quality_level"),
            )
            cell_variants[key].append(record.get("variant"))

    expected_cells = {
        (topic, fmt, frame, quality)
        for topic, topic_frames in TOPIC_FRAMES.items()
        for fmt in FORMATS
        for frame in topic_frames
        for quality in QUALITY_LABELS
    }
    actual_cells = set(cell_variants)

    missing_cells = sorted(expected_cells - actual_cells)
    extra_cells = sorted(actual_cells - expected_cells)
    if missing_cells:
        errors.append(f"missing design cells: {missing_cells}")
    if extra_cells:
        errors.append(f"unexpected design cells: {extra_cells}")

    for cell in sorted(expected_cells & actual_cells):
        variants = sorted(cell_variants[cell])
        if variants != [1, 2]:
            errors.append(f"cell {cell} has variants {variants}, expected [1, 2]")

    return errors


def print_count_table(title: str, counter: Counter) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for key in sorted(counter, key=lambda value: str(value)):
        print(f"{key}: {counter[key]}")


def quality_separation_warnings(records: list[dict]) -> list[str]:
    grouped: dict[tuple[str, str, str, int], dict[int, dict]] = defaultdict(dict)
    for record in records:
        key = (
            record["topic"],
            record["format"],
            record["dominant_moral_frame"],
            record["variant"],
        )
        grouped[key][record["quality_level"]] = record

    warnings: list[str] = []
    for key in sorted(grouped):
        ladder = grouped[key]
        if set(ladder) != {1, 2, 3}:
            continue

        word_counts = {
            quality: word_count(ladder[quality]["content"])
            for quality in (1, 2, 3)
        }
        spread = max(word_counts.values()) - min(word_counts.values())
        fmt = key[1]
        if fmt == "motto" and spread > 8:
            warnings.append(f"{key}: motto word-count spread is {spread} words")
        if fmt == "pitch" and spread > 28:
            warnings.append(f"{key}: pitch word-count spread is {spread} words")

        for left_quality, right_quality in ((1, 2), (2, 3)):
            left = ladder[left_quality]["content"]
            right = ladder[right_quality]["content"]
            token_overlap = jaccard_similarity(left, right)
            sequence_overlap = sequence_similarity(left, right)
            token_threshold = 0.42 if fmt == "motto" else 0.34
            sequence_threshold = 0.66 if fmt == "motto" else 0.58
            if token_overlap >= token_threshold:
                warnings.append(
                    f"{key}: q{left_quality}/q{right_quality} token overlap "
                    f"{token_overlap:.2f}"
                )
            if sequence_overlap >= sequence_threshold:
                warnings.append(
                    f"{key}: q{left_quality}/q{right_quality} sequence similarity "
                    f"{sequence_overlap:.2f}"
                )

    return warnings


def print_quality_separation_audit(records: list[dict]) -> None:
    warnings = quality_separation_warnings(records)
    print("\nQuality separation audit")
    print("------------------------")
    if not warnings:
        print("No advisory warnings.")
        return

    print(f"{len(warnings)} advisory warning(s). Review these ladders manually:")
    for warning in warnings:
        print(f"- {warning}")


def weak_naturalness_warnings(records: list[dict]) -> list[str]:
    warnings: list[str] = []
    circular_patterns = {
        "fair": re.compile(r"\bfair\w*\b.{0,35}\bbecause\b.{0,35}\bfair\w*\b", re.IGNORECASE),
        "better": re.compile(
            r"\bbetter\b.{0,35}\bbecause\b.{0,35}\bbetter\b", re.IGNORECASE
        ),
        "good": re.compile(r"\bgood\b.{0,35}\bbecause\b.{0,35}\bgood\b", re.IGNORECASE),
    }

    for record in sorted(records, key=lambda item: item["message_id"]):
        if record["quality_level"] != 1:
            continue

        content = record["content"]
        phrase_hits = phrase_matches(content, WEAK_NATURALNESS_PHRASES)
        if phrase_hits:
            warnings.append(
                f"{record['message_id']}: artificial weak-message phrase(s) {phrase_hits}"
            )

        circular_hits = [
            label for label, pattern in circular_patterns.items() if pattern.search(content)
        ]
        if circular_hits:
            warnings.append(
                f"{record['message_id']}: possible circular weak-message wording "
                f"{circular_hits}"
            )

    return warnings


def print_weak_naturalness_audit(records: list[dict]) -> None:
    warnings = weak_naturalness_warnings(records)
    print("\nWeak-message naturalness audit")
    print("------------------------------")
    if not warnings:
        print("No advisory warnings.")
        return

    print(f"{len(warnings)} advisory warning(s). Review these q1 messages manually:")
    for warning in warnings:
        print(f"- {warning}")


def print_summary(records: list[dict]) -> None:
    print("Validation passed.")
    print_count_table("Counts by topic", Counter(record["topic"] for record in records))
    print_count_table("Counts by format", Counter(record["format"] for record in records))
    print_count_table(
        "Counts by dominant_moral_frame",
        Counter(record["dominant_moral_frame"] for record in records),
    )
    print_count_table(
        "Counts by quality_level",
        Counter(record["quality_level"] for record in records),
    )

    print("\nExample messages by quality_level")
    print("---------------------------------")
    for quality in sorted(QUALITY_LABELS):
        examples = [
            record
            for record in sorted(records, key=lambda item: item["message_id"])
            if record["quality_level"] == quality
        ][:2]
        print(f"\nquality_level {quality} ({QUALITY_LABELS[quality]})")
        for record in examples:
            print(f"- {record['message_id']}: {record['content']}")
    print_quality_separation_audit(records)
    print_weak_naturalness_audit(records)


def main() -> int:
    try:
        records = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"Validation failed: {LIBRARY_PATH} does not exist", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"Validation failed: invalid JSON: {exc}", file=sys.stderr)
        return 1

    errors = validate_library(records)
    if errors:
        print("Validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print_summary(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
