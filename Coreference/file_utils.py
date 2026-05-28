"""Utility helpers for safe text file I/O."""

import re
from pathlib import Path


def clean_noisy_text(text: str) -> str:
	"""Remove common UI/metadata noise from raw extracted papers."""
	# Remove duplicated standalone "Fig. X." lines
	cleaned = re.sub(r"^(?:Fig\.\s*\d+\.\s*\n*)+", "", text, flags=re.MULTILINE)
	
	# Remove "Open in a new tab"
	cleaned = re.sub(r"^\s*Open in a new tab\s*$", "", cleaned, flags=re.MULTILINE)
	
	# Remove inline Figure and Table references like (Fig. 1), [Figure 2a]
	cleaned = re.sub(r"[\(\[]\s*(?:[Ff]ig(?:ure)?\.?|[Tt]able)\s*\d+[a-zA-Z]*\s*[\)\]]", "", cleaned)
	
	# Remove inline (arrow) or (arrows)
	cleaned = re.sub(r"[\(\[]\s*arrows?\s*[\)\]]", "", cleaned, flags=re.IGNORECASE)
	
	# Clean up leftover multiple empty lines
	cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
	
	return cleaned.strip()


def read_text_file(file_path: str, clean_noise: bool = True) -> str:
	"""Read and return UTF-8 text from a file path.
	
	Args:
		file_path: Path to the target text file.
		clean_noise: If True, cleans typical webpage parsing artifacts (e.g. "Fig. 1.", "Open in a new tab").

	Raises:
		FileNotFoundError: If the input file does not exist.
		IsADirectoryError: If the given path is a directory.
		RuntimeError: If the file cannot be read.
	"""
	path = Path(file_path)

	if not path.exists():	
		raise FileNotFoundError(f"Input file not found: {path}")
	if path.is_dir():
		raise IsADirectoryError(f"Expected a file but got directory: {path}")

	try:
		content = path.read_text(encoding="utf-8")
		if clean_noise:
			content = clean_noisy_text(content)
		return content
	except OSError as exc:
		raise RuntimeError(f"Failed to read file: {path}") from exc


def write_text_file(file_path: str, content: str) -> None:
	"""Write UTF-8 text to file, creating parent directories if needed."""
	path = Path(file_path)
	path.parent.mkdir(parents=True, exist_ok=True)

	try:
		path.write_text(content, encoding="utf-8")
	except OSError as exc:
		raise RuntimeError(f"Failed to write file: {path}") from exc
