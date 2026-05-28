"""Entry point for streaming coreference resolution over input files."""

from pathlib import Path
if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "Coreference"
from .coref_engine import CorefResolver
from .file_utils import read_text_file, write_text_file
from .sectionizer import build_coref_inputs


def run() -> None:
	project_root = Path(__file__).resolve().parent
	input_dir = project_root / "data" / "input_raw"
	output_dir = project_root / "data" / "output_resolved"

	print("[INIT] Starting OSRE coreference pipeline...")
	print("[INIT] Loading spaCy model and fastcoref pipeline...")
	try:
		resolver = CorefResolver()
	except Exception as exc:
		print(f"[INIT-ERROR] Failed to initialize resolver: {exc}")
		print("[INIT-ERROR] Install dependencies and model, then run again.")
		print("[INIT-ERROR] Example: pip install -r requirements.txt")
		print("[INIT-ERROR] Example: python -m spacy download en_core_web_sm")
		return
	print("[INIT] Coreference resolver is ready.")

	files = sorted(path for path in input_dir.rglob('*.txt') if path.is_file()) if input_dir.exists() else []

	if not files:
		print(f"[INFO] No input files found in: {input_dir}")
		return

	print(f"[INFO] Found {len(files)} file(s) to process in: {input_dir}")

	success_count = 0
	failed_count = 0

	# Streaming approach: process each file independently in sequence.
	for index, input_file in enumerate(files, start=1):
		output_file = output_dir / f"resolved_{input_file.name}"

		print(f"[PROCESS {index}/{len(files)}] Reading: {input_file.name}")
		try:
			raw_text = read_text_file(str(input_file))
			coref_inputs = build_coref_inputs(raw_text)
			if not coref_inputs:
				raise ValueError("No valid section content found for coreference resolution")

			print(f"[PROCESS {index}/{len(files)}] Resolving coreferences...")
			resolved_chunks = [resolver.resolve_text(chunk) for chunk in coref_inputs]
			resolved_text = "\n\n".join(resolved_chunks)

			print(f"[PROCESS {index}/{len(files)}] Writing: {output_file.name}")
			write_text_file(str(output_file), resolved_text)

			success_count += 1
			print(f"[DONE {index}/{len(files)}] Completed: {input_file.name}")
		except Exception as exc:  # Keep pipeline running on per-file failure.
			failed_count += 1
			print(f"[ERROR {index}/{len(files)}] Failed: {input_file.name} | {exc}")

	print("[SUMMARY] Processing finished.")
	print(f"[SUMMARY] Success: {success_count}")
	print(f"[SUMMARY] Failed: {failed_count}")
	print(f"[SUMMARY] Output directory: {output_dir}")


if __name__ == "__main__":
	run()
