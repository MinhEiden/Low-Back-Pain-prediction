"""Evaluate coreference resolution on a Hugging Face dataset."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.coref_engine import CorefResolver


@dataclass(frozen=True)
class DocClusters:
	"""Container for tokenized documents and coref clusters."""

	doc_id: str
	tokens: list[str]
	clusters: list[list[tuple[int, int]]]


def _flatten_sentences(sentences: Iterable[Iterable[str]]) -> list[str]:
	return [token for sentence in sentences for token in sentence]


def _flatten_sentence_dicts(sentences: Iterable[dict]) -> list[str]:
	return [token for sentence in sentences for token in sentence.get("words", [])]


def _build_text_and_token_spans(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
	text_parts: list[str] = []
	spans: list[tuple[int, int]] = []
	cursor = 0

	for token in tokens:
		if text_parts:
			text_parts.append(" ")
			cursor += 1
		start = cursor
		text_parts.append(token)
		cursor += len(token)
		end = cursor
		spans.append((start, end))

	return "".join(text_parts), spans


def _map_char_span_to_token_span(
	span_start: int, span_end: int, token_spans: list[tuple[int, int]]
) -> Optional[tuple[int, int]]:
	start_index: Optional[int] = None
	end_index: Optional[int] = None

	for index, (tok_start, tok_end) in enumerate(token_spans):
		if tok_end <= span_start:
			continue
		if tok_start >= span_end:
			break
		if start_index is None:
			start_index = index
		end_index = index

	if start_index is None or end_index is None:
		return None

	return start_index, end_index


def _extract_gold_clusters(record: dict, token_count: int) -> list[list[tuple[int, int]]]:
	if "sentences" in record and record["sentences"]:
		by_cluster: dict[int, list[tuple[int, int]]] = {}
		offset = 0
		for sentence in record["sentences"]:
			words = sentence.get("words", [])
			for span in sentence.get("coref_spans", []):
				if len(span) < 3:
					continue
				cluster_id, start, end = int(span[0]), int(span[1]), int(span[2])
				by_cluster.setdefault(cluster_id, []).append(
					(start + offset, end + offset)
				)
			offset += len(words)
		return list(by_cluster.values())

	if "clusters" in record and record["clusters"]:
		clusters = []
		for cluster in record["clusters"]:
			clusters.append([tuple(span) for span in cluster])
		return clusters

	if "coref" in record and record["coref"]:
		clusters = []
		for cluster in record["coref"]:
			clusters.append([tuple(span) for span in cluster])
		return clusters

	if "coref_spans" in record and record["coref_spans"]:
		by_cluster: dict[int, list[tuple[int, int]]] = {}
		for span in record["coref_spans"]:
			if len(span) < 3:
				continue
			first, second, third = int(span[0]), int(span[1]), int(span[2])
			# HF conll2012_ontonotesv5 uses [cluster_id, start, end]
			if first >= token_count or third < token_count:
				cluster_id, start, end = first, second, third
			else:
				start, end, cluster_id = first, second, third
			by_cluster.setdefault(int(cluster_id), []).append((int(start), int(end)))
		return list(by_cluster.values())

	raise KeyError("Gold clusters not found in dataset record.")


def _extract_tokens(record: dict) -> list[str]:
	if "sentences" in record and record["sentences"]:
		if isinstance(record["sentences"][0], dict):
			return _flatten_sentence_dicts(record["sentences"])
		return _flatten_sentences(record["sentences"])
	if "words" in record and record["words"]:
		return list(record["words"])
	if "tokens" in record and record["tokens"]:
		return list(record["tokens"])
	raise KeyError("No tokens or sentences field found in dataset record.")


def _extract_doc_id(record: dict, fallback_index: int) -> str:
	for key in ("document_id", "doc_id", "id"):
		if key in record and record[key]:
			return str(record[key])
	return f"doc_{fallback_index:06d}"


def _predict_clusters(
	resolver: CorefResolver, text: str, token_spans: list[tuple[int, int]]
) -> list[list[tuple[int, int]]]:
	doc = resolver.nlp(text, component_cfg={"fastcoref": {"resolve_text": False}})
	clusters = []
	for cluster in doc._.coref_clusters:
		mentions: list[tuple[int, int]] = []
		for span in cluster:
			if hasattr(span, "start_char") and hasattr(span, "end_char"):
				span_start, span_end = span.start_char, span.end_char
			elif isinstance(span, tuple) and len(span) == 2:
				span_start, span_end = span
			else:
				continue
			mapped = _map_char_span_to_token_span(span_start, span_end, token_spans)
			if mapped is None:
				continue
			mentions.append(mapped)
		if mentions:
			clusters.append(mentions)
	return clusters


def _write_jsonl(path: Path, docs: Iterable[DocClusters]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		for doc in docs:
			payload = {
				"doc_id": doc.doc_id,
				"tokens": doc.tokens,
				"clusters": [[list(span) for span in cluster] for cluster in doc.clusters],
			}
			handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def run_evaluation(
	dataset_name: str,
	config_name: Optional[str],
	split: str,
	output_dir: Path,
	limit: int,
) -> None:
	config_display = config_name or "default"
	print(f"[EVAL] Loading dataset: {dataset_name} ({config_display}, {split})")
	if config_name:
		dataset = load_dataset(dataset_name, config_name, split=split)
	else:
		dataset = load_dataset(dataset_name, split=split)

	resolver = CorefResolver()
	gold_docs: list[DocClusters] = []
	pred_docs: list[DocClusters] = []

	for index, record in enumerate(dataset):
		if limit > 0 and index >= limit:
			break
		tokens = _extract_tokens(record)
		text, token_spans = _build_text_and_token_spans(tokens)
		doc_id = _extract_doc_id(record, index)

		gold_clusters = _extract_gold_clusters(record, len(tokens))
		pred_clusters = _predict_clusters(resolver, text, token_spans)

		gold_docs.append(DocClusters(doc_id=doc_id, tokens=tokens, clusters=gold_clusters))
		pred_docs.append(DocClusters(doc_id=doc_id, tokens=tokens, clusters=pred_clusters))

		if (index + 1) % 50 == 0:
			print(f"[EVAL] Processed {index + 1} documents...")

	gold_path = output_dir / "gold.jsonl"
	pred_path = output_dir / "pred.jsonl"
	_write_jsonl(gold_path, gold_docs)
	_write_jsonl(pred_path, pred_docs)

	print("[EVAL] Export complete:")
	print(f"[EVAL] Gold: {gold_path}")
	print(f"[EVAL] Pred: {pred_path}")
	print("[EVAL] Use coval or another scorer to compute CoNLL metrics.")


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Evaluate coreference on HF dataset.")
	parser.add_argument(
		"--dataset",
		default="conll2012_ontonotesv5",
		help="Hugging Face dataset name (default: conll2012_ontonotesv5).",
	)
	parser.add_argument(
		"--config",
		default="english_v4",
		help="Dataset config name (default: english_v4).",
	)
	parser.add_argument(
		"--split",
		default="test",
		help="Dataset split to evaluate (default: test).",
	)
	parser.add_argument(
		"--output-dir",
		default="tests/eval_outputs",
		help="Directory to write JSONL outputs.",
	)
	parser.add_argument(
		"--limit",
		type=int,
		default=0,
		help="Limit number of documents (0 = no limit).",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = _parse_args()
	run_evaluation(args.dataset, args.config, args.split, Path(args.output_dir), args.limit)
