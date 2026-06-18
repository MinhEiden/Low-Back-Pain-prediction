#!/usr/bin/env python3
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "input_raw" / "PUBMED TEXT"
LABEL_DIR = ROOT / "data" / "label_json"

CATEGORIES = [
    "Informational_Data",
    "Clinical_Symptom",
    "Past_Medical_History_and_Underlying_Disease",
    "Medication_and_Allergy_History",
    "Examination_and_Treatment",
    "Final_Diagnosis",
]

INFO_RE = re.compile(
    r"\b(?:A|An|The)\s+"
    r"(?:\d{1,3}\s*[-‐‑‒–—−]?\s*year\s*[-‐‑‒–—−]?\s*old|neonate|newborn|infant)\s*,?\s*"
    r"(?:(?:asian|black|white|caucasian|african|chinese|japanese|korean|ethiopian|somali|hispanic|latino|arab)\s+){0,3}"
    r"(?:male|female|man|woman|boy|girl)?"
    r"(?:\s+(?:college student|student|worker|laborer|teacher|farmer|driver|nurse|physician|doctor|engineer|employee|parturient|athlete|soldier|retiree|housewife))?",
    re.I,
)

OCCUPATION_RE = [
    re.compile(r"\b(?:worked|working)\s+as\s+(?:a|an)\s+([^.;,]{2,60})", re.I),
    re.compile(r"\b(?:occupation|profession)\s+(?:was|is)\s+([^.;,]{2,60})", re.I),
]

SYMPTOM_WORDS = (
    "presented", "complain", "complained", "reported", "symptom", "pain",
    "weakness", "numbness", "fever", "headache", "dizziness", "vomiting",
    "nausea", "swelling", "tenderness", "limp", "claudication", "radicular",
    "paresthesia", "retention", "difficulty", "deficit", "sensory", "motor",
    "gait", "dyspnea", "shock", "pallor", "cyanosis", "blurry", "radiating",
    "decreased sensation", "limited range", "loss of", "unable", "worsening",
)

HISTORY_WORDS = (
    "history", "past medical", "surgical history", "previous", "prior",
    "underwent", "status post", "known", "comorbid", "hypertension",
    "diabetes", "dyslipidemia", "copd", "smoking", "fall", "injury",
    "trauma", "cancer", "malignancy", "disease", "syndrome",
)

MED_WORDS = (
    "antibiotic", "antibiotics", "therapy", "treated with", "treatment with",
    "medication", "drug", "analgesic", "steroid", "injection", "transfused",
    "rifamp", "isoniazid", "ethambutol", "pyrazinamide", "azithromycin",
    "vancomycin", "non-steroidal", "nsaid", "plavix", "chemotherapy",
    "radiotherapy", "antiplatelet", "anticoag", "allergy",
)

EXAM_WORDS = (
    "examination", "physical", "neurological", "laboratory", "tests",
    "mri", "magnetic resonance", "ct", "computed tomography", "x-ray",
    "x ray", "radiograph", "ultrasound", "angiography", "biopsy",
    "histological", "pathology", "culture", "pcr", "genexpert", "revealed",
    "showed", "demonstrated", "confirmed", "performed", "procedure",
    "surgery", "surgical", "laminectomy", "fusion", "discectomy",
    "decompression", "drainage", "resection", "excision", "stent",
    "follow-up", "follow up", "scan", "imaging", "endoscopy",
)

DIAG_WORDS = (
    "diagnosis", "diagnosed", "consistent with", "findings were consistent",
    "confirmed the diagnosis", "final diagnosis", "suggesting", "indicative",
    "compatible with", "represented", "was made", "revealed a", "identified",
)


def normalize(text):
    text = text.replace("\u00a0", " ")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00d7", "x").replace("\u03bc", "micro")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text):
    text = normalize(text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
    sentences = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > 650:
            chunks = re.split(r"(?<=,)\s+(?=(?:and|with|which|showing|revealing|followed|the patient|he|she)\b)", part, flags=re.I)
            sentences.extend(chunk.strip() for chunk in chunks if chunk.strip())
        else:
            sentences.append(part)
    return sentences


def contains(sentence, words):
    low = sentence.lower()
    return any(word in low for word in words)


def unique_append(items, sentence, limit):
    sentence = sentence.strip()
    if sentence and sentence not in items and len(items) < limit:
        items.append(sentence)


def demographic_key(phrase):
    if phrase.lower().startswith("occupation:"):
        return phrase.lower()
    age_match = re.search(r"\b(\d{1,3})-year-old\b", phrase, re.I)
    age = age_match.group(1) if age_match else phrase.lower()
    low = phrase.lower()
    if re.search(r"\b(?:female|woman|girl)\b", low):
        gender = "female"
    elif re.search(r"\b(?:male|man|boy)\b", low):
        gender = "male"
    else:
        gender = ""
    return f"{age}:{gender}"


def dedupe_demographics(items):
    deduped = []
    seen = set()
    for item in items:
        key = demographic_key(item)
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def infer_info(text, sentences):
    info = []
    for match in INFO_RE.finditer(text):
        phrase = normalize(match.group(0)).rstrip(",;:")
        phrase = re.sub(r"\s*[-‐‑‒–—−]\s*", "-", phrase)
        phrase = re.sub(r"\byear\s+old\b", "year-old", phrase, flags=re.I)
        if phrase and phrase not in info:
            info.append(phrase)
        if len(info) >= 3:
            break
    for pattern in OCCUPATION_RE:
        for match in pattern.finditer(text):
            occupation = normalize(match.group(1)).rstrip(",;:")
            if len(occupation.split()) <= 6:
                phrase = f"Occupation: {occupation}"
                if phrase not in info:
                    info.append(phrase)
            if len(info) >= 4:
                break
    return dedupe_demographics(info)


def label_text(document_id, text):
    text = normalize(text)
    sentences = split_sentences(text)
    result = {category: [] for category in CATEGORIES}
    result["Informational_Data"] = infer_info(text, sentences)

    for sentence in sentences:
        low = sentence.lower()
        if contains(sentence, SYMPTOM_WORDS):
            unique_append(result["Clinical_Symptom"], sentence, 10)
        if contains(sentence, HISTORY_WORDS) and not low.startswith(("magnetic resonance", "computed tomography")):
            unique_append(result["Past_Medical_History_and_Underlying_Disease"], sentence, 6)
        if contains(sentence, MED_WORDS):
            unique_append(result["Medication_and_Allergy_History"], sentence, 6)
        if contains(sentence, EXAM_WORDS):
            unique_append(result["Examination_and_Treatment"], sentence, 12)
        if contains(sentence, DIAG_WORDS):
            unique_append(result["Final_Diagnosis"], sentence, 4)

    if not result["Clinical_Symptom"] and sentences:
        unique_append(result["Clinical_Symptom"], sentences[0], 10)
    if not result["Final_Diagnosis"]:
        for sentence in reversed(sentences):
            if contains(sentence, EXAM_WORDS):
                unique_append(result["Final_Diagnosis"], sentence, 4)
                break

    return {"document_id": document_id, **result}


def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    input_files = sorted(INPUT_DIR.glob("PMID*.txt"))
    target_files = input_files[8:100]
    written = []
    skipped = []
    for path in target_files:
        document_id = path.stem
        out_path = LABEL_DIR / f"{document_id}.json"
        if out_path.exists():
            skipped.append(document_id)
            continue
        labeled = label_text(document_id, path.read_text(encoding="utf-8", errors="replace"))
        out_path.write_text(json.dumps(labeled, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        written.append(document_id)
    print(json.dumps({"written": written, "skipped": skipped, "total_written": len(written), "total_skipped": len(skipped)}, indent=2))


if __name__ == "__main__":
    main()
