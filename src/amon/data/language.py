"""WildChat language agreement. fastText lid.176 against the source language name.

The name-to-code map is the one the A7 audit used. Twelve WildChat names have
no code in that map, so those rows do not agree. C-code does not use the rule.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# WildChat's `language` field uses these English names. fastText lid.176 uses the codes.
NAME_TO_ISO = {
    "English": "en",
    "Chinese": "zh",
    "Russian": "ru",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Arabic": "ar",
    "Portuguese": "pt",
    "Turkish": "tr",
    "Italian": "it",
    "Vietnamese": "vi",
    "Persian": "fa",
    "Polish": "pl",
    "Japanese": "ja",
    "Korean": "ko",
    "Dutch": "nl",
    "Indonesian": "id",
    "Ukrainian": "uk",
    "Hebrew": "he",
    "Swedish": "sv",
    "Czech": "cs",
    "Greek": "el",
    "Thai": "th",
    "Romanian": "ro",
    "Hungarian": "hu",
    "Danish": "da",
    "Finnish": "fi",
    "Norwegian": "no",
    "Bulgarian": "bg",
    "Hindi": "hi",
    "Bengali": "bn",
    "Tamil": "ta",
    "Urdu": "ur",
    "Malay": "ms",
    "Catalan": "ca",
    "Croatian": "hr",
    "Serbian": "sr",
    "Slovak": "sk",
    "Slovenian": "sl",
    "Lithuanian": "lt",
    "Latvian": "lv",
    "Estonian": "et",
    "Filipino": "tl",
    "Tagalog": "tl",
    "Swahili": "sw",
    "Afrikaans": "af",
    "Albanian": "sq",
    "Armenian": "hy",
    "Azerbaijani": "az",
    "Basque": "eu",
    "Belarusian": "be",
    "Bosnian": "bs",
    "Welsh": "cy",
    "Galician": "gl",
    "Georgian": "ka",
    "Gujarati": "gu",
    "Hausa": "ha",
    "Icelandic": "is",
    "Irish": "ga",
    "Javanese": "jv",
    "Kannada": "kn",
    "Kazakh": "kk",
    "Khmer": "km",
    "Lao": "lo",
    "Latin": "la",
    "Macedonian": "mk",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Mongolian": "mn",
    "Nepali": "ne",
    "Punjabi": "pa",
    "Sinhala": "si",
    "Somali": "so",
    "Telugu": "te",
    "Uzbek": "uz",
    "Yiddish": "yi",
    "Zulu": "zu",
    "Nolang": None,
    "Unknown": None,
}

_ISO_CODES = frozenset(code for code in NAME_TO_ISO.values() if code)
_MODEL = None
_MODEL_PATH = None


def language_code(name: str) -> str | None:
    """Map a WildChat language name, or an already-short code, to a lid code."""
    text = str(name or "").strip()
    if not text or text.lower() in {"nolang", "unknown", "nan", "none"}:
        return None
    if text in NAME_TO_ISO:
        return NAME_TO_ISO[text]
    titled = text.title()
    if titled in NAME_TO_ISO:
        return NAME_TO_ISO[titled]
    lowered = text.lower()
    if lowered in {"en", "eng", "english"}:
        return "en"
    if lowered in _ISO_CODES:
        return lowered
    return None


def apply_language_agreement(frame: pd.DataFrame, lid_fn=None) -> pd.DataFrame:
    """Set `lang_lid` and `lang_agree`. A supplied model replaces any stored lid."""
    out = frame.copy()
    if lid_fn is not None:
        if "_source_request" in out.columns:
            texts = out["_source_request"].fillna("").astype(str).tolist()
        else:
            texts = [""] * len(out)
        predicted = list(lid_fn(texts))
        if len(predicted) != len(out):
            raise ValueError("the language model returned a different number of labels than rows")
        out["lang_lid"] = predicted
    elif "lang_lid" not in out.columns:
        raise ValueError("WildChat language agreement needs lang_lid or a lid model")
    mapped = out["lang"].map(language_code)
    lid = out["lang_lid"].fillna("").astype(str)
    out["lang_lid"] = lid
    out["lang_agree"] = mapped.notna().to_numpy() & (mapped.fillna("").to_numpy() == lid.to_numpy())
    return out


def english_keep(frame: pd.DataFrame) -> pd.Series:
    """Both the source label and the lid say English."""
    mapped = frame["lang"].map(language_code)
    return frame["lang_agree"].astype(bool) & mapped.eq("en") & frame["lang_lid"].astype(str).eq("en")


def other_language_keep(frame: pd.DataFrame) -> pd.Series:
    """Both labels name the same non-English language."""
    mapped = frame["lang"].map(language_code)
    lid = frame["lang_lid"].astype(str)
    return frame["lang_agree"].astype(bool) & mapped.notna() & mapped.ne("en") & mapped.eq(lid)


def predict_lid(texts: list[str], model_path: Path) -> list[str]:
    """fastText lid.176 codes, without the `__label__` prefix. Newlines are flattened."""
    if not texts:
        return []
    model = _load(Path(model_path))
    cleaned = [(text or " ").replace("\n", " ")[:2000] or " " for text in texts]
    labels: list[str] = []
    for start in range(0, len(cleaned), 20000):
        batch = cleaned[start : start + 20000]
        predicted, _probs = model.predict(batch)
        labels.extend(row[0].replace("__label__", "") for row in predicted)
    return labels


def _load(path: Path):
    global _MODEL, _MODEL_PATH
    if _MODEL is not None and _MODEL_PATH == path:
        return _MODEL
    import fasttext

    fasttext.FastText.eprint = lambda *_args, **_kwargs: None
    if not path.is_file():
        raise FileNotFoundError(f"fastText lid.176 is not at {path}")
    _MODEL = fasttext.load_model(str(path))
    _MODEL_PATH = path
    return _MODEL
