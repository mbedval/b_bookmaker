"""Language profiles, Unicode/IAST detection heuristics, and OCR code mapping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .models import LanguageCode, LanguageDetectionResult


@dataclass(frozen=True)
class LanguageProfile:
    code: str
    label: str
    short_label: str
    script: str
    tesseract_codes: tuple[str, ...]  # Preferred first, fallback later
    easyocr_codes: tuple[str, ...]
    notes: str = ""


LANGUAGE_PROFILES: dict[str, LanguageProfile] = {
    LanguageCode.ENG.value: LanguageProfile(
        code=LanguageCode.ENG.value,
        label="English",
        short_label="EN",
        script="latin",
        tesseract_codes=("eng",),
        easyocr_codes=("en",),
        notes="Standard Latin script English text.",
    ),
    LanguageCode.HIN.value: LanguageProfile(
        code=LanguageCode.HIN.value,
        label="Hindi (Devanagari)",
        short_label="HI",
        script="devanagari",
        tesseract_codes=("hin",),
        easyocr_codes=("hi",),
        notes="Devanagari script Hindi literature.",
    ),
    LanguageCode.SAN.value: LanguageProfile(
        code=LanguageCode.SAN.value,
        label="Sanskrit (Devanagari)",
        short_label="SA",
        script="devanagari",
        tesseract_codes=("san", "hin"),
        easyocr_codes=("hi",),
        notes="Devanagari script Sanskrit; Tesseract 'san' traineddata recommended.",
    ),
    LanguageCode.SAN_IAST.value: LanguageProfile(
        code=LanguageCode.SAN_IAST.value,
        label="Sanskrit (IAST)",
        short_label="IAST",
        script="latin_iast",
        tesseract_codes=("lat", "eng"),
        easyocr_codes=("la", "en"),
        notes="Romanized Sanskrit with diacritics (ā, ī, ū, ṛ, ṃ, ḥ, ṭ, ḍ, ṇ, ś, ṣ).",
    ),
}

# IAST characters (lowercase + uppercase) outside basic ASCII
IAST_DIACRITICS = set(
    "āīūṛṝḷḹṃḥṅñṭḍṇśṣ"
    "ĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ"
    "ēō"  # Occasionally seen in scholarly transliteration
)

# Common Hindi-only / Hindi-dominant tokens in Devanagari
HINDI_MARKERS = {
    "है", "हैं", "था", "थी", "थे", "हूँ", "हूं", "का", "की", "के", "को", "से",
    "में", "पर", "और", "लेकिन", "किंतु", "परंतु", "नहीं", "नहि", "कर", "करना",
    "करते", "करती", "किया", "गया", "गयी", "गई", "गये", "गए", "होता", "होती",
    "होते", "यह", "वह", "ये", "वे", "इस", "उस", "इन", "उन", "जो", "तो", "भी",
    "ही", "एक", "लिए", "साथ", "कहा", "कहते", "बात", "अपने", "अपनी", "अपना",
}

# Common Sanskrit-dominant tokens / particles in Devanagari
SANSKRIT_MARKERS = {
    "इति", "अस्ति", "भवति", "भवन्ति", "सन्ति", "नास्ति", "तथा", "यथा", "तत्र",
    "यत्र", "अत्र", "सर्व", "तत्", "यत्", "एतत्", "अहम्", "त्वम्", "सः", "सा",
    "ते", "च", "तु", "हि", "अपि", "एव", "नमो", "नमः", "श्री", "ॐ", "अथ", "उवाच",
    "श्लोकः", "सूत्रम्", "भाष्यम्", "प्रकरणम्", "अध्यायः", "स्वाहा", "इत्येवम्",
    "किम्", "कथम्", "कुत्र", "यस्मात्", "तस्मात्", "यदि", "चेत्", "वा",
}

# Characters strongly characteristic of Sanskrit (visarga, avagraha, Vedic/classical marks)
SANSKRIT_SPECIAL_CHARS = set("ःऽॐॠॡऌॢॣ")
# Nukta characters common in Hindi/Urdu loanwords
HINDI_NUKTA_CHARS = set("क़ख़ग़ज़ड़ढ़फ़य़़")

DEVANAGARI_TOKEN_RE = re.compile(r"[\u0900-\u097F]+")
LATIN_TOKEN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+")

COMMON_ENGLISH_WORDS = {
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "are",
    "on", "be", "this", "by", "from", "or", "an", "at", "was", "not", "it",
    "which", "have", "has", "chapter", "book", "page", "translation", "text",
}


def list_language_profiles() -> list[dict[str, object]]:
    return [
        {
            "code": p.code,
            "label": p.label,
            "short_label": p.short_label,
            "script": p.script,
            "tesseract_codes": list(p.tesseract_codes),
            "easyocr_codes": list(p.easyocr_codes),
            "notes": p.notes,
        }
        for p in LANGUAGE_PROFILES.values()
    ]


def normalize_languages(codes: Iterable[str]) -> list[str]:
    """Normalize, deduplicate, and validate language codes."""
    alias_map = {
        "en": LanguageCode.ENG.value,
        "english": LanguageCode.ENG.value,
        "eng": LanguageCode.ENG.value,
        "hi": LanguageCode.HIN.value,
        "hindi": LanguageCode.HIN.value,
        "hin": LanguageCode.HIN.value,
        "sa": LanguageCode.SAN.value,
        "sanskrit": LanguageCode.SAN.value,
        "san": LanguageCode.SAN.value,
        "iast": LanguageCode.SAN_IAST.value,
        "san-iast": LanguageCode.SAN_IAST.value,
        "san_iast": LanguageCode.SAN_IAST.value,
        "sanskrit_iast": LanguageCode.SAN_IAST.value,
        "lat": LanguageCode.SAN_IAST.value,
    }
    normalized: list[str] = []
    for raw in codes:
        for part in re.split(r"[+,\s]+", str(raw).strip().lower()):
            if not part:
                continue
            mapped = alias_map.get(part)
            if not mapped:
                valid = ", ".join(LANGUAGE_PROFILES.keys())
                raise ValueError(f"Unsupported language code '{part}'. Valid codes: {valid}")
            if mapped not in normalized:
                normalized.append(mapped)
    if not normalized:
        return [LanguageCode.ENG.value]
    return normalized


def format_languages_human(codes: Iterable[str]) -> str:
    labels = []
    for code in codes:
        profile = LANGUAGE_PROFILES.get(code)
        labels.append(profile.label if profile else code)
    return " + ".join(labels)


def resolve_tesseract_langs(
    selected_codes: Iterable[str],
    available_tess_langs: set[str],
) -> tuple[str, list[str]]:
    """Map selected logical language codes to Tesseract `+` string and warnings."""
    resolved: list[str] = []
    warnings: list[str] = []

    for code in selected_codes:
        profile = LANGUAGE_PROFILES.get(code)
        if not profile:
            if code in available_tess_langs and code not in resolved:
                resolved.append(code)
            continue

        chosen: str | None = None
        for candidate in profile.tesseract_codes:
            if not available_tess_langs or candidate in available_tess_langs:
                chosen = candidate
                break

        if chosen:
            if chosen != profile.tesseract_codes[0]:
                warnings.append(
                    f"Tesseract traineddata '{profile.tesseract_codes[0]}' not found for "
                    f"{profile.label}; falling back to '{chosen}'."
                )
            if chosen not in resolved:
                resolved.append(chosen)
        else:
            fallback = profile.tesseract_codes[0]
            warnings.append(
                f"Tesseract traineddata '{fallback}' is not installed for {profile.label}. "
                f"Run 'bookmaker setup-tessdata' to download it."
            )
            if fallback not in resolved:
                resolved.append(fallback)

    # For IAST, pairing lat+eng improves recognition of both diacritics and English notes
    selected_set = set(selected_codes)
    if LanguageCode.SAN_IAST.value in selected_set and "lat" in resolved and "eng" not in resolved:
        if not available_tess_langs or "eng" in available_tess_langs:
            resolved.append("eng")

    if not resolved:
        resolved = ["eng"]
    return "+".join(resolved), warnings


def resolve_easyocr_langs(selected_codes: Iterable[str]) -> tuple[list[str], list[str]]:
    """Map selected logical language codes to EasyOCR list and warnings."""
    resolved: list[str] = []
    warnings: list[str] = []

    for code in selected_codes:
        profile = LANGUAGE_PROFILES.get(code)
        if not profile:
            continue
        if code == LanguageCode.SAN.value:
            warnings.append(
                "EasyOCR does not ship a dedicated Sanskrit model; using Hindi Devanagari ('hi'). "
                "For best Sanskrit accuracy, install Tesseract with 'san' traineddata."
            )
        if code == LanguageCode.SAN_IAST.value:
            warnings.append(
                "EasyOCR has limited diacritic accuracy for Sanskrit IAST; using Latin ('la') + English ('en')."
            )
        for eco in profile.easyocr_codes:
            if eco not in resolved:
                resolved.append(eco)

    # EasyOCR requires 'en' compatibility alongside some scripts; harmless to ensure no empties
    if not resolved:
        resolved = ["en"]
    return resolved, warnings


def detect_languages_from_text(text: str) -> LanguageDetectionResult:
    """Detect English, Hindi, Sanskrit (Devanagari), and Sanskrit (IAST) from text."""
    if not text or not text.strip():
        return LanguageDetectionResult(
            languages=[LanguageCode.ENG.value],
            confidence=0.0,
            rationale="No extractable text available for language detection.",
        )

    devanagari_chars = 0
    latin_chars = 0
    iast_diacritics = 0
    visarga_avagraha = 0
    nukta_hits = 0

    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            devanagari_chars += 1
            if ch in SANSKRIT_SPECIAL_CHARS:
                visarga_avagraha += 1
            if ch in HINDI_NUKTA_CHARS:
                nukta_hits += 1
        elif ch in IAST_DIACRITICS:
            latin_chars += 1
            iast_diacritics += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin_chars += 1

    total_script_chars = devanagari_chars + latin_chars
    if total_script_chars == 0:
        return LanguageDetectionResult(
            languages=[LanguageCode.ENG.value],
            confidence=0.1,
            rationale="Text contains mostly symbols/digits with no strong script signal.",
        )

    deva_share = devanagari_chars / total_script_chars
    latin_share = latin_chars / total_script_chars

    detected: list[str] = []
    reasons: list[str] = []

    # 1) Devanagari analysis: Hindi vs Sanskrit
    if deva_share >= 0.12 or devanagari_chars >= 25:
        deva_tokens = DEVANAGARI_TOKEN_RE.findall(text)
        hindi_score = sum(1 for tok in deva_tokens if tok in HINDI_MARKERS) * 2.0
        sanskrit_score = sum(1 for tok in deva_tokens if tok in SANSKRIT_MARKERS) * 2.5

        # Morphological/orthographic signals
        if visarga_avagraha > 0:
            sanskrit_score += min(visarga_avagraha * 1.2, 20.0)
        if nukta_hits > 0:
            hindi_score += min(nukta_hits * 1.5, 12.0)

        # Virama (halant) endings (e.g. तत्, अस्ति, अहम्) are notably denser in Sanskrit
        virama_count = text.count("\u094D")
        if deva_tokens:
            virama_ending = sum(1 for tok in deva_tokens if tok.endswith("\u094D"))
            sanskrit_score += virama_ending * 1.5
            avg_token_len = sum(len(t) for t in deva_tokens) / max(len(deva_tokens), 1)
            if avg_token_len >= 6.8:
                sanskrit_score += 3.0
            if virama_count / max(devanagari_chars, 1) > 0.085:
                sanskrit_score += 2.5

        if hindi_score == 0 and sanskrit_score == 0:
            # Ambiguous Devanagari snippet: default to Sanskrit+Hindi? Keep both safe or san
            detected.append(LanguageCode.HIN.value)
            detected.append(LanguageCode.SAN.value)
            reasons.append("Devanagari script detected; both Hindi and Sanskrit look plausible.")
        elif sanskrit_score >= hindi_score * 1.25:
            detected.append(LanguageCode.SAN.value)
            reasons.append(
                f"Devanagari classified as Sanskrit (score {sanskrit_score:.1f} vs Hindi {hindi_score:.1f}; "
                f"visarga/avagraha={visarga_avagraha})."
            )
            if hindi_score >= 6.0 and hindi_score >= sanskrit_score * 0.45:
                detected.append(LanguageCode.HIN.value)
                reasons.append("Significant Hindi commentary markers also present.")
        elif hindi_score >= sanskrit_score * 1.25:
            detected.append(LanguageCode.HIN.value)
            reasons.append(
                f"Devanagari classified as Hindi (score {hindi_score:.1f} vs Sanskrit {sanskrit_score:.1f})."
            )
            if sanskrit_score >= 5.0 and sanskrit_score >= hindi_score * 0.45:
                detected.append(LanguageCode.SAN.value)
                reasons.append("Sanskrit verses/markers also present.")
        else:
            detected.extend([LanguageCode.SAN.value, LanguageCode.HIN.value])
            reasons.append(
                f"Mixed Devanagari Hindi/Sanskrit markers (Hindi {hindi_score:.1f}, Sanskrit {sanskrit_score:.1f})."
            )

    # 2) Latin analysis: English vs Sanskrit (IAST)
    if latin_share >= 0.12 or latin_chars >= 40:
        latin_tokens = [t.lower() for t in LATIN_TOKEN_RE.findall(text)]
        en_hits = sum(1 for tok in latin_tokens if tok in COMMON_ENGLISH_WORDS)
        iast_ratio = iast_diacritics / max(latin_chars, 1)

        is_iast = iast_diacritics >= 4 or (latin_chars >= 60 and iast_ratio >= 0.012)
        if is_iast:
            detected.append(LanguageCode.SAN_IAST.value)
            reasons.append(
                f"IAST diacritics detected ({iast_diacritics} chars, {iast_ratio * 100:.1f}% of Latin text)."
            )
            if en_hits >= 5 or (len(latin_tokens) >= 20 and en_hits / max(len(latin_tokens), 1) >= 0.06):
                detected.append(LanguageCode.ENG.value)
                reasons.append(f"English prose/translation also detected ({en_hits} stop-word hits).")
        else:
            detected.append(LanguageCode.ENG.value)
            reasons.append("Standard Latin script detected (English).")

    if not detected:
        detected = [LanguageCode.ENG.value]
        reasons.append("Defaulted to English due to minimal text signal.")

    # Estimate confidence
    confidence = 0.55
    if total_script_chars >= 300:
        confidence += 0.25
    elif total_script_chars >= 100:
        confidence += 0.15
    if iast_diacritics >= 10 or visarga_avagraha >= 5:
        confidence += 0.12
    if len(detected) == 1:
        confidence += 0.05
    confidence = min(confidence, 0.98)

    return LanguageDetectionResult(
        languages=detected,
        confidence=round(confidence, 2),
        script_shares={
            "devanagari": round(deva_share, 3),
            "latin": round(latin_share, 3),
        },
        iast_diacritic_count=iast_diacritics,
        devanagari_char_count=devanagari_chars,
        latin_char_count=latin_chars,
        rationale=" ".join(reasons),
    )
