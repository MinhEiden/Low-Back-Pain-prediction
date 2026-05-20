"""Coreference resolution engine built on spaCy + fastcoref."""

import re

import spacy


class CorefResolver:
	"""Resolve coreferences in text using the fastcoref spaCy component."""

	def __init__(self, model_name: str = "en_core_web_sm") -> None:
		try:
			import fastcoref.spacy_component  # noqa: F401
		except ModuleNotFoundError as exc:
			raise ImportError(
				"Missing dependency 'fastcoref'. Install it with: pip install fastcoref"
			) from exc

		self.nlp = spacy.load(model_name)

		if "fastcoref" not in self.nlp.pipe_names:
			try:
				self.nlp.add_pipe("fastcoref")
			except ValueError as exc:
				raise RuntimeError(
					"spaCy could not find the 'fastcoref' factory. "
					"Make sure fastcoref is installed in the same Python environment."
				) from exc

	def resolve_text(self, text: str) -> str:
		"""Return text with resolved coreferences."""
		doc = self.nlp(text, component_cfg={"fastcoref": {"resolve_text": True}})
		return self._cleanup_artifacts(doc._.resolved_text)

	@staticmethod
	def _cleanup_artifacts(text: str) -> str:
		"""Remove common possessive artifacts introduced by auto replacement."""
		cleaned = re.sub(r"\b([A-Za-z]+)'s's\b", r"\1's", text)
		cleaned = re.sub(
			r"\b(the [A-Za-z]+)'s\s+(remained|was|were|is|are|had|have)\b",
			r"\1 \2",
			cleaned,
			flags=re.IGNORECASE,
		)
		return cleaned
