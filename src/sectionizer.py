"""medspaCy section-aware preprocessing for coreference resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
	"""A normalized section object with title and body text."""

	title: str
	body_text: str


def _normalize_inline_whitespace(text: str) -> str:
	return re.sub(r"\s+", " ", text).strip()


def _looks_like_heading(line: str) -> bool:
	clean = _normalize_inline_whitespace(line)
	if not clean:
		return False
	if len(clean.split()) > 12:
		return False
	if clean.endswith((".", "!", "?", ";", ":", ",")):
		return False
	if sum(char.isalpha() for char in clean) < 3:
		return False

	lower = clean.lower()
	if " and " in lower or " was " in lower or " were " in lower or " had " in lower:
		return False

	return True


def _collect_heading_candidates(raw_text: str) -> list[str]:
	"""Collect heading-like lines to improve sectionizer splitting on plain-text papers."""
	headings: list[str] = []
	seen: set[str] = set()

	for line in raw_text.splitlines():
		candidate = _normalize_inline_whitespace(line)
		if not _looks_like_heading(candidate):
			continue

		normalized_key = candidate.casefold()
		if normalized_key in seen:
			continue

		seen.add(normalized_key)
		headings.append(candidate)

	return headings


def _title_to_category(title: str) -> str:
	normalized = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
	return normalized or "section"


def _build_medspacy_nlp(raw_text: str):
	try:
		import medspacy
		from medspacy.section_detection import SectionRule
	except ModuleNotFoundError as exc:
		raise ImportError(
			"Missing dependency 'medspacy'. Install it with: pip install medspacy"
		) from exc

	nlp = medspacy.load(disable=["ner"])
	if "medspacy_sectionizer" not in nlp.pipe_names:
		nlp.add_pipe("medspacy_sectionizer", last=True)

	sectionizer = nlp.get_pipe("medspacy_sectionizer")
	custom_headings = _collect_heading_candidates(raw_text)
	if custom_headings:
		rules = [SectionRule(heading, _title_to_category(heading)) for heading in custom_headings]
		sectionizer.add(rules)

	return nlp


def extract_sections(raw_text: str) -> list[Section]:
	"""Extract section objects from text via medspaCy sectionizer."""
	clean_text = raw_text.strip()
	if not clean_text:
		return []

	nlp = _build_medspacy_nlp(clean_text)
	doc = nlp(clean_text)

	sections: list[Section] = []
	section_titles = getattr(doc._, "section_titles", [])
	section_bodies = getattr(doc._, "section_bodies", [])

	for title_span, body_span in zip(section_titles, section_bodies):
		title = _normalize_inline_whitespace(getattr(title_span, "text", ""))
		body = _normalize_inline_whitespace(getattr(body_span, "text", ""))
		if body:
			sections.append(Section(title=title, body_text=body))

	if sections:
		return sections

	fallback_body = _normalize_inline_whitespace(clean_text)
	return [Section(title="", body_text=fallback_body)] if fallback_body else []


def build_coref_inputs(raw_text: str) -> list[str]:
	"""Create coref chunks as 'title. body_text' from section objects."""
	sections = extract_sections(raw_text)
	if not sections:
		return []

	inputs: list[str] = []
	for section in sections:
		title = _normalize_inline_whitespace(section.title)
		body = _normalize_inline_whitespace(section.body_text)
		if not body:
			continue

		if title and title.casefold() not in body.casefold():
			inputs.append(f"{title}. {body}")
		else:
			inputs.append(body)

	return inputs