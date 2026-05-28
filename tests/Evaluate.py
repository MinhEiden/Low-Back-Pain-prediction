"""Compute coreference metrics from gold/pred JSONL files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

Span = tuple[int, int]
Cluster = list[Span]


def _load_jsonl(path: Path) -> dict[str, dict]:
	data: dict[str, dict] = {}
	with path.open("r", encoding="utf-8") as handle:
		for line_num, line in enumerate(handle, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				row = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON at {path} line {line_num}") from exc
			doc_id = row.get("doc_id")
			if not doc_id:
				raise ValueError(f"Missing doc_id at {path} line {line_num}")
			data[str(doc_id)] = row
	return data


def _normalize_clusters(raw_clusters: Iterable[Iterable[Iterable[int]]]) -> list[Cluster]:
	clusters: list[Cluster] = []
	for cluster in raw_clusters:
		norm: list[Span] = []
		for span in cluster:
			if len(span) != 2:
				continue
			start, end = int(span[0]), int(span[1])
			if end < start:
				start, end = end, start
			norm.append((start, end))
		unique = sorted(set(norm))
		if unique:
			clusters.append(unique)
	return clusters


def _build_mention_map(clusters: list[Cluster]) -> dict[Span, int]:
	mention_to_cluster: dict[Span, int] = {}
	for cluster_index, cluster in enumerate(clusters):
		for mention in cluster:
			mention_to_cluster[mention] = cluster_index
	return mention_to_cluster


def _filter_clusters_to_mentions(
	clusters: list[Cluster], keep_mentions: set[Span]
) -> list[Cluster]:
	filtered: list[Cluster] = []
	for cluster in clusters:
		kept = [mention for mention in cluster if mention in keep_mentions]
		if kept:
			filtered.append(sorted(set(kept)))
	return filtered


def _safe_div(numerator: float, denominator: float) -> float:
	if denominator == 0:
		return 0.0
	return numerator / denominator


def _muc_counts(gold: list[Cluster], pred: list[Cluster]) -> tuple[int, int, int, int]:
	gold_mentions = {mention for cluster in gold for mention in cluster}
	pred = _filter_clusters_to_mentions(pred, gold_mentions)

	gold_map = _build_mention_map(gold)
	pred_map = _build_mention_map(pred)

	p_num = 0
	p_den = 0
	for cluster in pred:
		if len(cluster) <= 1:
			continue
		p_den += len(cluster) - 1
		partitions = set()
		for mention in cluster:
			partitions.add(gold_map.get(mention, ("missing", mention)))
		p_num += len(cluster) - len(partitions)

	r_num = 0
	r_den = 0
	for cluster in gold:
		if len(cluster) <= 1:
			continue
		r_den += len(cluster) - 1
		partitions = set()
		for mention in cluster:
			partitions.add(pred_map.get(mention, ("missing", mention)))
		r_num += len(cluster) - len(partitions)

	return p_num, p_den, r_num, r_den


def _b3_counts(gold: list[Cluster], pred: list[Cluster]) -> tuple[float, float, float, float]:
	gold_mentions = {mention for cluster in gold for mention in cluster}
	pred = _filter_clusters_to_mentions(pred, gold_mentions)

	if not gold_mentions:
		return 0.0, 0.0, 0.0, 0.0

	gold_map = _build_mention_map(gold)
	pred_map = _build_mention_map(pred)
	gold_sets = [set(cluster) for cluster in gold]
	pred_sets = [set(cluster) for cluster in pred]

	p_sum = 0.0
	r_sum = 0.0
	for mention in gold_mentions:
		gold_idx = gold_map.get(mention)
		pred_idx = pred_map.get(mention)
		gold_set = gold_sets[gold_idx] if gold_idx is not None else {mention}
		pred_set = pred_sets[pred_idx] if pred_idx is not None else {mention}
		intersect = len(gold_set & pred_set)
		p_sum += _safe_div(intersect, len(pred_set))
		r_sum += _safe_div(intersect, len(gold_set))

	den = float(len(gold_mentions))
	return p_sum, den, r_sum, den


def _hungarian_min(cost: list[list[float]]) -> tuple[list[int], float]:
	n = len(cost)
	m = len(cost[0]) if cost else 0
	if n == 0 or m == 0:
		return [], 0.0

	u = [0.0] * (n + 1)
	v = [0.0] * (m + 1)
	p = [0] * (m + 1)
	way = [0] * (m + 1)

	for i in range(1, n + 1):
		p[0] = i
		j0 = 0
		minv = [math.inf] * (m + 1)
		used = [False] * (m + 1)
		while True:
			used[j0] = True
			i0 = p[j0]
			delta = math.inf
			j1 = 0
			for j in range(1, m + 1):
				if used[j]:
					continue
				cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
				if cur < minv[j]:
					minv[j] = cur
					way[j] = j0
				if minv[j] < delta:
					delta = minv[j]
					j1 = j
			for j in range(0, m + 1):
				if used[j]:
					u[p[j]] += delta
					v[j] -= delta
				else:
					minv[j] -= delta
			j0 = j1
			if p[j0] == 0:
				break
		while True:
			j1 = way[j0]
			p[j0] = p[j1]
			j0 = j1
			if j0 == 0:
				break

	assignment = [-1] * n
	for j in range(1, m + 1):
		if p[j] != 0:
			assignment[p[j] - 1] = j - 1
	return assignment, -v[0]


def _hungarian_max(sim: list[list[int]]) -> int:
	if not sim:
		return 0
	rows = len(sim)
	cols = len(sim[0])
	max_dim = max(rows, cols)
	max_val = max((max(row) for row in sim), default=0)

	cost: list[list[float]] = []
	for i in range(max_dim):
		row: list[float] = []
		for j in range(max_dim):
			value = sim[i][j] if i < rows and j < cols else 0
			row.append(float(max_val - value))
		cost.append(row)

	assignment, _ = _hungarian_min(cost)

	score = 0
	for i, j in enumerate(assignment):
		if i < rows and j < cols and j >= 0:
			score += sim[i][j]
	return score


def _ceafe_counts(gold: list[Cluster], pred: list[Cluster]) -> tuple[int, int, int, int]:
	gold_mentions = {mention for cluster in gold for mention in cluster}
	pred = _filter_clusters_to_mentions(pred, gold_mentions)

	gold_sets = [set(cluster) for cluster in gold if cluster]
	pred_sets = [set(cluster) for cluster in pred if cluster]

	if not gold_sets and not pred_sets:
		return 0, 0, 0, 0

	if not gold_sets or not pred_sets:
		p_den = sum(len(cluster) for cluster in pred_sets)
		r_den = sum(len(cluster) for cluster in gold_sets)
		return 0, p_den, 0, r_den

	sim = [[len(g & p) for p in pred_sets] for g in gold_sets]
	match_score = _hungarian_max(sim)
	return match_score, sum(len(c) for c in pred_sets), match_score, sum(
		len(c) for c in gold_sets
	)


def _f1(precision: float, recall: float) -> float:
	if precision + recall == 0:
		return 0.0
	return 2 * precision * recall / (precision + recall)


def getmetric(gold_path: Path, pred_path: Path, coNLL: bool = False) -> None:
	gold_data = _load_jsonl(gold_path)
	pred_data = _load_jsonl(pred_path)

	gold_ids = set(gold_data)
	pred_ids = set(pred_data)
	common_ids = sorted(gold_ids & pred_ids)

	missing_preds = sorted(gold_ids - pred_ids)
	extra_preds = sorted(pred_ids - gold_ids)
	if missing_preds:
		print(f"[WARN] Missing predictions for {len(missing_preds)} doc_ids")
	if extra_preds:
		print(f"[WARN] Extra predictions for {len(extra_preds)} doc_ids")

	muc_p_num = 0
	muc_p_den = 0
	muc_r_num = 0
	muc_r_den = 0

	b3_p_num = 0.0
	b3_p_den = 0.0
	b3_r_num = 0.0
	b3_r_den = 0.0

	ceaf_p_num = 0
	ceaf_p_den = 0
	ceaf_r_num = 0
	ceaf_r_den = 0

	for doc_id in common_ids:
		gold_clusters = _normalize_clusters(gold_data[doc_id].get("clusters", []))
		pred_clusters = _normalize_clusters(pred_data[doc_id].get("clusters", []))

		p_num, p_den, r_num, r_den = _muc_counts(gold_clusters, pred_clusters)
		muc_p_num += p_num
		muc_p_den += p_den
		muc_r_num += r_num
		muc_r_den += r_den

		p_num_f, p_den_f, r_num_f, r_den_f = _b3_counts(gold_clusters, pred_clusters)
		b3_p_num += p_num_f
		b3_p_den += p_den_f
		b3_r_num += r_num_f
		b3_r_den += r_den_f

		p_num_i, p_den_i, r_num_i, r_den_i = _ceafe_counts(gold_clusters, pred_clusters)
		ceaf_p_num += p_num_i
		ceaf_p_den += p_den_i
		ceaf_r_num += r_num_i
		ceaf_r_den += r_den_i

	muc_p = _safe_div(muc_p_num, muc_p_den)
	muc_r = _safe_div(muc_r_num, muc_r_den)
	muc_f1 = _f1(muc_p, muc_r)

	b3_p = _safe_div(b3_p_num, b3_p_den)
	b3_r = _safe_div(b3_r_num, b3_r_den)
	b3_f1 = _f1(b3_p, b3_r)

	ceaf_p = _safe_div(ceaf_p_num, ceaf_p_den)
	ceaf_r = _safe_div(ceaf_r_num, ceaf_r_den)
	ceaf_f1 = _f1(ceaf_p, ceaf_r)

	print(f"total_muc_f1 = {muc_f1:.6f}")
	print(f"total_b3_f1 = {b3_f1:.6f}")
	print(f"total_ceafe_f1 = {ceaf_f1:.6f}")

	conll_f1 = (muc_f1 + b3_f1 + ceaf_f1) / 3.0
	print(f"total_conll_f1 = {conll_f1:.6f}")


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Compute MUC/B3/CEAF_e metrics from JSONL clusters."
	)
	parser.add_argument(
		"--gold",
		default="tests/eval_outputs/gold.jsonl",
		help="Path to gold JSONL file.",
	)
	parser.add_argument(
		"--pred",
		default="tests/eval_outputs/pred.jsonl",
		help="Path to predicted JSONL file.",
	)
	parser.add_argument(
		"--conll",
		action="store_true",
		help="Retained for compatibility; CoNLL F1 is always printed.",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = _parse_args()
	getmetric(Path(args.gold), Path(args.pred), args.conll)
