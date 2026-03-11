#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence

import fitz  # PyMuPDF
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from ebooklib import epub
import requests

try:
    from google import genai as google_genai
    from google.genai import types as google_genai_types
except ImportError:
    google_genai = None
    google_genai_types = None


ENGLISH_LETTER_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[\u3400-\u9FFF]")
WHITESPACE_RE = re.compile(r"\s+")
SPACED_LATIN_RE = re.compile(r"(?:[A-Za-z]\s+){3,}[A-Za-z]")
LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|[A-Za-z][.)])\s+")
TOC_LINE_RE = re.compile(r".+\s+\d{1,4}$")
ROMAN_NUMERAL_RE = re.compile(r"^[ivxlcdm]+$", re.IGNORECASE)
CODE_LINE_HINT_RE = re.compile(
    r"^\s*(?:from\s+\w+|import\s+\w+|def\s+\w+|class\s+\w+|if\b|for\b|while\b|return\b|"
    r"const\b|let\b|var\b|function\b|public\b|private\b|protected\b|#|//|/\*|\*|```|[{}\[\]])"
)
CODE_FONT_HINT_RE = re.compile(r"(mono|courier|consolas|menlo|code|monaco)", re.IGNORECASE)
TOC_REF_KEYWORDS = (
    "table of contents",
    "contents",
    "references",
    "bibliography",
    "resources",
    "resources and references",
)
DEFAULT_PDF_FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]
DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_GLOSSARY: Dict[str, str] = {
    "LLM": "大语言模型",
    "LLMs": "大语言模型",
    "Large Language Model": "大语言模型",
    "Large Language Models": "大语言模型",
    "agent": "智能体",
}

load_dotenv()


@dataclass
class TextBlock:
    page_index: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    column: int = 0


@dataclass
class RetouchBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    lines: List[str]
    fonts: List[str]
    font_size: float
    cjk_count: int
    latin_count: int
    column: int = 0


@dataclass
class Insertion:
    y: float
    x0: float
    x1: float
    text: str
    height: float
    font_size: float
    line_count: int
    source_height: float
    source_y0: float
    source_y1: float
    column: int


@dataclass
class InsertionGroup:
    y: float
    insertions: List[Insertion]
    band_height: float


@dataclass
class PdfFontConfig:
    fontname: str
    fontfile: str | None
    font: fitz.Font


class TranslationCache:
    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.data: Dict[str, str] = {}
        if cache_file.exists():
            try:
                self.data = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def put(self, key: str, value: str) -> None:
        self.data[key] = value

    def save(self) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class Translator:
    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        *,
        backend: str = "gemini",
        sleep_seconds: float = 0.0,
        llm_model: str | None = None,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        gemini_model: str | None = None,
        gemini_api_key: str | None = None,
        glossary: Dict[str, str] | None = None,
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.backend = backend
        self.sleep_seconds = sleep_seconds
        self.glossary = glossary or dict(DEFAULT_GLOSSARY)
        self.engine: GoogleTranslator | None = None
        self.gemini_client = None

        if backend == "google":
            self.engine = GoogleTranslator(source=source_lang, target=target_lang)
            self.llm_model = None
            self.llm_api_key = None
            self.llm_base_url = None
            self.gemini_model = None
            self.gemini_api_key = None
        elif backend == "gemini":
            self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
            self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
            self.llm_model = None
            self.llm_api_key = None
            self.llm_base_url = None
            if google_genai is None:
                raise RuntimeError(
                    "Gemini backend requires google-genai package. Install dependencies from requirements.txt."
                )
        elif backend == "llm":
            self.llm_model = llm_model or os.getenv("OPENAI_MODEL") or DEFAULT_LLM_MODEL
            self.llm_api_key = llm_api_key or os.getenv("OPENAI_API_KEY")
            self.llm_base_url = (llm_base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_LLM_BASE_URL).rstrip("/")
            self.gemini_model = None
            self.gemini_api_key = None
        else:
            raise ValueError(f"Unsupported translator backend: {backend}")

    def _llm_system_prompt(self) -> str:
        glossary_lines = "\n".join(f"- {k} -> {v}" for k, v in self.glossary.items())
        return (
            "You are a high-precision English-to-Simplified-Chinese technical translator.\n"
            "Translate faithfully and naturally for engineering readers.\n"
            "Rules:\n"
            "1) Keep structure, bullets, numbering, punctuation style when possible.\n"
            "2) Keep product/library/proper names unless natural Chinese conventions require transliteration.\n"
            "3) Keep technical acronyms when useful, optionally adding Chinese explanation.\n"
            "4) NEVER translate LLM/LLMs into law degree terms; use 大语言模型.\n"
            "5) Output translation text only, no commentary.\n"
            "Terminology constraints:\n"
            f"{glossary_lines}"
        )

    def _strip_wrapping(self, text: str) -> str:
        t = text.strip()
        if t.startswith("```"):
            t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
            t = re.sub(r"\n?```$", "", t)
        return t.strip()

    def _translate_with_llm(self, text: str) -> str:
        if not self.llm_api_key:
            raise RuntimeError(
                "LLM translator requires OPENAI_API_KEY or --llm-api-key. "
                "You can fallback with --translator-backend gemini or google."
            )
        url = f"{self.llm_base_url}/chat/completions"
        payload = {
            "model": self.llm_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self._llm_system_prompt()},
                {
                    "role": "user",
                    "content": (
                        f"Translate from {self.source_lang} to {self.target_lang}.\n"
                        "Return only translated text.\n\n"
                        f"Source:\n{text}"
                    ),
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return self._strip_wrapping(content)

    def _translate_with_gemini(self, text: str) -> str:
        if not self.gemini_api_key:
            raise RuntimeError("Gemini backend requires GEMINI_API_KEY or --gemini-api-key.")
        prompt = (
            f"{self._llm_system_prompt()}\n\n"
            f"Translate from {self.source_lang} to {self.target_lang}.\n"
            "Return only translated text.\n\n"
            f"Source:\n{text}"
        )
        content = self._generate_with_gemini_http(prompt)
        if not content:
            raise RuntimeError("Gemini returned empty content.")
        return self._strip_wrapping(content)

    def _generate_with_gemini_http(self, prompt: str) -> str:
        if not self.gemini_api_key:
            raise RuntimeError("Gemini backend requires GEMINI_API_KEY or --gemini-api-key.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0},
        }
        last_exc: Exception | None = None
        data: Dict[str, object] | None = None
        for attempt in range(1):
            try:
                resp = requests.post(url, json=payload, timeout=(5, 20))
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    raise
                time.sleep(1.0 + attempt)
        if data is None:
            if last_exc:
                raise last_exc
            raise RuntimeError("Gemini HTTP call failed without response data.")
        parts: List[str] = []
        for candidate in data.get("candidates", []):
            content_obj = candidate.get("content", {}) if isinstance(candidate, dict) else {}
            for part in content_obj.get("parts", []):
                if isinstance(part, dict):
                    part_text = part.get("text")
                    if part_text:
                        parts.append(part_text)
            if parts:
                break
        return "\n".join(parts).strip()

    def _extract_batch_translations(self, content: str, expected: int) -> List[str]:
        cleaned = self._strip_wrapping(content)
        candidates = [cleaned]

        if "{" in cleaned and "}" in cleaned:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if 0 <= start < end:
                candidates.append(cleaned[start : end + 1])
        if "[" in cleaned and "]" in cleaned:
            start = cleaned.find("[")
            end = cleaned.rfind("]")
            if 0 <= start < end:
                candidates.append(cleaned[start : end + 1])

        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except Exception:
                continue
            if isinstance(data, dict):
                payload = data.get("translations")
                if isinstance(payload, list):
                    items = [str(x).strip() for x in payload]
                    if len(items) == expected:
                        return items
            if isinstance(data, list):
                items = [str(x).strip() for x in data]
                if len(items) == expected:
                    return items

        raise RuntimeError("Failed to parse batch translations from model response.")

    def _translate_batch_with_gemini(self, texts: Sequence[str]) -> List[str]:
        if not self.gemini_api_key:
            raise RuntimeError("Gemini backend requires GEMINI_API_KEY or --gemini-api-key.")

        src_lines = []
        for i, text in enumerate(texts):
            src_lines.append(f"[{i}]")
            src_lines.append(text)
            src_lines.append("")

        prompt = (
            f"{self._llm_system_prompt()}\n\n"
            f"Translate from {self.source_lang} to {self.target_lang}.\n"
            "Translate each segment independently and preserve the original order.\n"
            "Return STRICT JSON only with this schema:\n"
            '{"translations":["..."]}\n'
            f"The translations array length must be exactly {len(texts)}.\n"
            "Do not include markdown fences.\n\n"
            "Segments:\n"
            + "\n".join(src_lines)
        )

        content = self._generate_with_gemini_http(prompt)
        if not content:
            raise RuntimeError("Gemini batch translation returned empty content.")
        return self._extract_batch_translations(content, len(texts))

    def _apply_term_fixups(self, source: str, translated: str) -> str:
        fixed = translated
        if re.search(r"\bLLMs?\b", source):
            fixed = fixed.replace("法学硕士", "大语言模型")
            fixed = fixed.replace("法学硕士学位", "大语言模型")
        return fixed

    def translate(self, text: str, retries: int = 1) -> str:
        for i in range(retries):
            try:
                if self.backend == "google":
                    assert self.engine is not None
                    translated = self.engine.translate(text)
                elif self.backend == "gemini":
                    translated = self._translate_with_gemini(text)
                else:
                    translated = self._translate_with_llm(text)

                translated = self._apply_term_fixups(text, translated)
                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)
                return translated
            except Exception:
                if i == retries - 1:
                    raise
                time.sleep(1.0 + i)
        return text

    def translate_batch(self, texts: Sequence[str], retries: int = 1) -> List[str]:
        if not texts:
            return []

        for i in range(retries):
            try:
                if self.backend == "google":
                    assert self.engine is not None
                    if hasattr(self.engine, "translate_batch"):
                        translated = self.engine.translate_batch(list(texts))
                    else:
                        translated = [self.engine.translate(t) for t in texts]
                elif self.backend == "gemini":
                    translated = self._translate_batch_with_gemini(texts)
                else:
                    translated = [self._translate_with_llm(t) for t in texts]

                if len(translated) != len(texts):
                    raise RuntimeError(
                        f"Batch translation size mismatch: got {len(translated)}, expected {len(texts)}"
                    )
                normalized = [self._apply_term_fixups(src, dst) for src, dst in zip(texts, translated)]
                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)
                return normalized
            except Exception:
                if i == retries - 1:
                    raise
                time.sleep(1.0 + i)
        return [str(t) for t in texts]


def resolve_pdf_font(font_file: str | None) -> PdfFontConfig:
    if font_file:
        custom_path = Path(font_file).expanduser()
        if not custom_path.exists():
            raise FileNotFoundError(f"Font file not found: {custom_path}")
        return PdfFontConfig(
            fontname="zhmix",
            fontfile=str(custom_path),
            font=fitz.Font(fontfile=str(custom_path)),
        )

    for candidate in DEFAULT_PDF_FONT_CANDIDATES:
        p = Path(candidate)
        if not p.exists():
            continue
        try:
            return PdfFontConfig(
                fontname="zhmix",
                fontfile=str(p),
                font=fitz.Font(fontfile=str(p)),
            )
        except Exception:
            continue

    # Fallback to built-in CJK font if no system font is available.
    return PdfFontConfig(fontname="china-s", fontfile=None, font=fitz.Font("china-s"))


def load_glossary(glossary_file: Path | None) -> Dict[str, str]:
    glossary = dict(DEFAULT_GLOSSARY)
    if not glossary_file:
        return glossary
    if not glossary_file.exists():
        raise FileNotFoundError(f"Glossary file not found: {glossary_file}")
    loaded = json.loads(glossary_file.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Glossary file must be a JSON object map: {\"source\": \"target\"}")
    for k, v in loaded.items():
        if isinstance(k, str) and isinstance(v, str):
            glossary[k] = v
    return glossary


def normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s+", "", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def sanitize_error_message(exc: Exception) -> str:
    message = str(exc)
    message = re.sub(r"(key=)[^&\s)]+", r"\1***", message)
    return message


def looks_like_untranslated(source: str, target: str) -> bool:
    source_norm = normalize_text(source)
    target_norm = normalize_text(target)
    if not source_norm or not target_norm:
        return True
    if "[zh]" in target_norm.lower():
        return True

    source_letters = len(ENGLISH_LETTER_RE.findall(source_norm))
    target_has_cjk = bool(CJK_RE.search(target_norm))

    if source_letters >= 14 and not target_has_cjk:
        # If translated output is effectively unchanged English, treat as cache miss and retry later.
        source_fold = source_norm.lower().replace(" ", "")
        target_fold = target_norm.lower().replace(" ", "")
        if source_fold == target_fold:
            return True
        overlap = sum(1 for ch in target_fold if ch in source_fold)
        if source_fold and overlap / len(source_fold) > 0.92:
            return True
    return False


def is_translatable_english(text: str, min_letters: int = 3) -> bool:
    if not text:
        return False
    letters = len(ENGLISH_LETTER_RE.findall(text))
    if letters < min_letters:
        return False
    cjk = len(CJK_RE.findall(text))
    if cjk > letters:
        return False
    alnum = sum(ch.isalnum() for ch in text)
    if alnum > 0 and letters / max(alnum, 1) < 0.25:
        return False
    compact = text.strip()
    if compact.isnumeric():
        return False
    return True


def is_zh_dominant_text(text: str) -> bool:
    if not text:
        return False
    cjk = len(CJK_RE.findall(text))
    latin = len(ENGLISH_LETTER_RE.findall(text))
    if cjk < 2:
        return False
    return cjk >= max(3, int(latin * 0.55))


def is_en_dominant_text(text: str) -> bool:
    if not text:
        return False
    cjk = len(CJK_RE.findall(text))
    latin = len(ENGLISH_LETTER_RE.findall(text))
    if latin < 3:
        return False
    return cjk * 1.8 <= latin


def is_ignorable_english_text(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return True
    folded = re.sub(r"[^A-Za-z0-9]", "", norm)
    if not folded:
        return True
    if folded.isdigit():
        return True
    if len(folded) <= 4 and ROMAN_NUMERAL_RE.fullmatch(folded):
        return True
    return False


def extract_retouch_blocks(page: fitz.Page) -> List[RetouchBlock]:
    raw = page.get_text("dict")
    blocks: List[RetouchBlock] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue

        lines: List[str] = []
        fonts: List[str] = []
        span_sizes: List[float] = []

        for line in block.get("lines", []):
            line_parts: List[str] = []
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if span_text:
                    line_parts.append(span_text)
                span_font = span.get("font", "")
                if span_font:
                    fonts.append(span_font)
                span_size = span.get("size")
                if isinstance(span_size, (int, float)):
                    span_sizes.append(float(span_size))
            line_text = "".join(line_parts).rstrip()
            if line_text.strip():
                lines.append(line_text)

        if not lines:
            continue

        text = normalize_text(" ".join(line.strip() for line in lines))
        if not text:
            continue

        x0, y0, x1, y1 = block["bbox"]
        cjk_count = len(CJK_RE.findall(text))
        latin_count = len(ENGLISH_LETTER_RE.findall(text))
        font_size = round(mean(span_sizes), 2) if span_sizes else 10.0
        blocks.append(
            RetouchBlock(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=text,
                lines=lines,
                fonts=fonts,
                font_size=font_size,
                cjk_count=cjk_count,
                latin_count=latin_count,
                column=0,
            )
        )

    assign_columns_to_retouch_blocks(blocks, page.rect.width)
    blocks.sort(key=lambda b: (b.column, round(b.y0, 2), round(b.x0, 2)))
    return blocks


def assign_columns_to_retouch_blocks(blocks: Sequence[RetouchBlock], page_width: float) -> None:
    if not blocks:
        return
    tolerance = max(40.0, page_width * 0.08)
    centers: List[float] = []
    grouped: List[List[RetouchBlock]] = []

    for block in sorted(blocks, key=lambda b: b.x0):
        matched_idx = -1
        best_dist = float("inf")
        for idx, center in enumerate(centers):
            dist = abs(block.x0 - center)
            if dist <= tolerance and dist < best_dist:
                matched_idx = idx
                best_dist = dist
        if matched_idx < 0:
            centers.append(block.x0)
            grouped.append([block])
        else:
            grouped[matched_idx].append(block)
            centers[matched_idx] = (
                centers[matched_idx] * (len(grouped[matched_idx]) - 1) + block.x0
            ) / len(grouped[matched_idx])

    zipped = list(zip(centers, grouped))
    zipped.sort(key=lambda item: item[0])
    for col_idx, (_, col_blocks) in enumerate(zipped):
        for block in col_blocks:
            block.column = col_idx


def clean_visible_lines(lines: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    for line in lines:
        norm = normalize_text(line)
        if norm:
            cleaned.append(norm)
    return cleaned


def is_probably_code_block(lines: Sequence[str], fonts: Sequence[str]) -> bool:
    if any(CODE_FONT_HINT_RE.search(font) for font in fonts):
        return True

    non_empty = [ln.rstrip() for ln in lines if ln.strip()]
    if len(non_empty) < 2:
        return False

    score = 0.0
    for line in non_empty:
        stripped = line.strip()
        if CODE_LINE_HINT_RE.search(stripped):
            score += 1.0
        if re.search(r"[{}();=<>\[\]]", stripped):
            score += 0.35
        if re.search(r"\"[^\"]+\"\\s*:\\s*", stripped):
            score += 0.75
        if stripped.startswith((">>>", "...")):
            score += 0.7
    brace_lines = sum(1 for ln in non_empty if "{" in ln or "}" in ln)
    if brace_lines >= 2 and len(non_empty) >= 2:
        score += 1.0
    return score >= max(2.2, len(non_empty) * 0.72)


def extract_code_comment_lines(lines: Sequence[str]) -> List[str]:
    comments: List[str] = []
    in_block_comment = False

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        if in_block_comment:
            if "*/" in stripped:
                part = stripped.split("*/", 1)[0].strip("* ").strip()
                if part:
                    comments.append(part)
                in_block_comment = False
                continue
            part = stripped.strip("* ").strip()
            if part:
                comments.append(part)
            continue

        if stripped.startswith("#"):
            part = stripped[1:].strip()
            if part:
                comments.append(part)
            continue

        if "//" in stripped and "http://" not in stripped and "https://" not in stripped:
            part = stripped.split("//", 1)[1].strip()
            if part:
                comments.append(part)
            continue

        if "/*" in stripped:
            right = stripped.split("/*", 1)[1]
            if "*/" in right:
                part = right.split("*/", 1)[0].strip("* ").strip()
                if part:
                    comments.append(part)
            else:
                part = right.strip("* ").strip()
                if part:
                    comments.append(part)
                in_block_comment = True
    return comments


def is_toc_or_reference_block(lines: Sequence[str], page_context_lower: str) -> bool:
    cleaned = clean_visible_lines(lines)
    if not cleaned:
        return False

    has_keyword = any(keyword in page_context_lower for keyword in TOC_REF_KEYWORDS)
    toc_hits = sum(1 for ln in cleaned if TOC_LINE_RE.search(ln) or "..." in ln)
    short_hits = sum(1 for ln in cleaned if len(ln) <= 90)

    if has_keyword and len(cleaned) >= 2:
        return True
    if len(cleaned) >= 5 and toc_hits >= 2 and short_hits / len(cleaned) >= 0.6:
        return True
    return False


def is_code_like_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(("{", "}", "[", "]", "```")):
        return True
    if re.search(r"\"[^\"]+\"\\s*:\\s*", stripped):
        return True
    if re.search(r"^['\"A-Za-z0-9_\\-]+\\s*:\\s*['\"A-Za-z0-9_\\-\\[{].*", stripped):
        return True
    if any(ch in stripped for ch in "{}[]") and not re.search(r"[。.!?]$", stripped):
        return True
    return False


def split_list_items(lines: Sequence[str]) -> List[str]:
    cleaned = clean_visible_lines(lines)
    if not cleaned:
        return []

    items: List[str] = []
    current: List[str] = []
    for line in cleaned:
        if LIST_PREFIX_RE.match(line):
            if current:
                items.append(normalize_text(" ".join(current)))
            current = [line]
        else:
            if current:
                current.append(line)
            else:
                current = [line]
    if current:
        items.append(normalize_text(" ".join(current)))

    marker_count = sum(1 for item in items if LIST_PREFIX_RE.match(item))
    if len(items) >= 2 and marker_count >= 2:
        return [item for item in items if item]

    # Fallback: some PDFs flatten multiple bullets into a single visual line.
    merged = " ".join(cleaned)
    bullet_chunks = re.findall(r"[•●◦▪]\s*[^•●◦▪]+", merged)
    if len(bullet_chunks) >= 2:
        rebuilt = [normalize_text(chunk) for chunk in bullet_chunks if normalize_text(chunk)]
        if len(rebuilt) >= 2:
            return rebuilt
    return []


def split_paragraphs_from_lines(lines: Sequence[str]) -> List[str]:
    paragraphs: List[str] = []
    current: List[str] = []
    prev = ""

    for raw in lines:
        if not raw.strip():
            if current:
                paragraphs.append(normalize_text(" ".join(current)))
                current = []
            prev = ""
            continue

        norm = normalize_text(raw)
        if not norm:
            continue

        starts_list = bool(LIST_PREFIX_RE.match(norm))
        starts_indented = raw.startswith("  ") or raw.startswith("\t")
        start_new = False
        if current:
            if starts_list:
                start_new = True
            elif starts_indented and re.search(r"[.!?。！？\"”)]$", prev):
                start_new = True

        if start_new:
            paragraphs.append(normalize_text(" ".join(current)))
            current = [norm]
        else:
            current.append(norm)
        prev = norm

    if current:
        paragraphs.append(normalize_text(" ".join(current)))
    return [p for p in paragraphs if p]


def validate_translated_segments(
    source_segments: Sequence[str],
    translated_segments: Sequence[str],
) -> List[str] | None:
    if len(source_segments) != len(translated_segments):
        return None
    validated: List[str] = []
    for src, tgt in zip(source_segments, translated_segments):
        cleaned = normalize_text(tgt)
        if not cleaned:
            return None
        if looks_like_untranslated(src, cleaned):
            return None
        validated.append(cleaned)
    return validated


def parse_page_selection(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    selected: set[int] = set()
    for chunk in spec.split(","):
        token = chunk.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if start > end:
                start, end = end, start
            for page in range(start, end + 1):
                selected.add(page)
        else:
            selected.add(int(token))
    return selected if selected else None


def build_retouch_text_for_pair(
    en_blocks: Sequence[RetouchBlock],
    zh_block: RetouchBlock,
    page_context_lower: str,
    translator: Translator,
    cache: TranslationCache,
    dry_run: bool,
) -> tuple[str | None, str]:
    avg_zh_line_len = len(zh_block.text) / max(len(zh_block.lines), 1)
    force_block_split = len(en_blocks) > 1 and (
        len(zh_block.lines) <= max(3, len(en_blocks)) or avg_zh_line_len > 38
    )
    parts: List[str] = []
    modes: List[str] = []
    clear_code_block = False

    for block in en_blocks:
        lines = [ln for ln in block.lines if ln.strip()]
        if not lines:
            continue

        if is_probably_code_block(lines, block.fonts):
            comment_lines = extract_code_comment_lines(lines)
            if not comment_lines:
                clear_code_block = True
                modes.append("code")
                continue
            translated = translate_many_with_cache(translator, cache, comment_lines, dry_run=dry_run)
            valid = validate_translated_segments(comment_lines, translated)
            if not valid:
                return None, "skip"
            comment_text = "\n".join(f"# {text}" for text in valid)
            if comment_text:
                parts.append(comment_text)
                modes.append("code")
            continue

        filtered_lines = [ln for ln in lines if not is_code_like_line(ln)]
        if not filtered_lines:
            continue

        if is_toc_or_reference_block(filtered_lines, page_context_lower):
            toc_titles: List[str] = []
            toc_suffixes: List[str] = []
            for ln in clean_visible_lines(filtered_lines):
                match = re.match(r"^(.*?)(\s+\d{1,4})$", ln)
                if match:
                    toc_titles.append(match.group(1).strip())
                    toc_suffixes.append(match.group(2).strip())
                else:
                    toc_titles.append(ln)
                    toc_suffixes.append("")
            translated_titles = translate_many_with_cache(translator, cache, toc_titles, dry_run=dry_run)
            valid_titles = validate_translated_segments(toc_titles, translated_titles)
            if not valid_titles:
                return None, "skip"
            rebuilt = []
            for title_zh, suffix in zip(valid_titles, toc_suffixes):
                line = title_zh
                if suffix:
                    line = f"{line} {suffix}".strip()
                rebuilt.append(line)
            toc_text = "\n".join(line for line in rebuilt if line)
            if toc_text:
                parts.append(toc_text)
                modes.append("toc_ref")
            continue

        list_items = split_list_items(filtered_lines)
        if list_items:
            translated_items = translate_many_with_cache(translator, cache, list_items, dry_run=dry_run)
            valid_items = validate_translated_segments(list_items, translated_items)
            if not valid_items:
                return None, "skip"
            list_text = "\n".join(valid_items)
            if list_text:
                parts.append(list_text)
                modes.append("list")
            continue

        paragraphs = split_paragraphs_from_lines(filtered_lines)
        if not paragraphs:
            continue

        if force_block_split or len(paragraphs) > 1:
            translated_paragraphs = translate_many_with_cache(translator, cache, paragraphs, dry_run=dry_run)
            valid_paragraphs = validate_translated_segments(paragraphs, translated_paragraphs)
            if not valid_paragraphs:
                return None, "skip"
            para_text = "\n".join(valid_paragraphs)
            if para_text:
                parts.append(para_text)
                modes.append("paragraph")
            continue

    if not parts:
        if clear_code_block:
            return "", "code"
        return None, "skip"

    suspicious_spacing = bool(re.search(r"(?:^|\s)[•\-]\s+.+\s{6,}[•\-]\s+", zh_block.text))
    should_update = suspicious_spacing or force_block_split or any(mode in {"code", "toc_ref", "list", "paragraph"} for mode in modes)
    if not should_update:
        return None, "skip"

    mode = "paragraph"
    if "code" in modes:
        mode = "code"
    elif "toc_ref" in modes:
        mode = "toc_ref"
    elif "list" in modes:
        mode = "list"
    return "\n".join(parts).strip(), mode


def draw_wrapped_text_in_rect(
    page: fitz.Page,
    text: str,
    rect: fitz.Rect,
    pdf_font: PdfFontConfig,
    preferred_font_size: float,
    min_font_size: float,
    line_height: float,
    bg_opacity: float,
) -> bool:
    page.draw_rect(rect, color=None, fill=(1, 1, 1), fill_opacity=1.0, overlay=True)
    cleaned = text.strip()
    if not cleaned:
        return False

    inset = 0.8
    inner = fitz.Rect(rect.x0 + inset, rect.y0 + inset, rect.x1 - inset, rect.y1 - inset)
    available_height = max(2.0, inner.height)
    width = max(10.0, inner.width)
    font_size = max(min(11.0, preferred_font_size), min_font_size)
    lines, text_height = layout_text(cleaned, width, pdf_font.font, font_size, line_height)

    while text_height > available_height and font_size > min_font_size:
        font_size = max(min_font_size, font_size - 0.4)
        lines, text_height = layout_text(cleaned, width, pdf_font.font, font_size, line_height)

    truncated = False
    if text_height > available_height and lines:
        max_lines = max(1, int(available_height / max(font_size * line_height, 1.0)))
        lines = lines[:max_lines]
        if lines:
            last = lines[-1].rstrip()
            if last:
                lines[-1] = f"{last}..."
        truncated = True

    page.draw_rect(rect, color=None, fill=(1, 1, 1), fill_opacity=bg_opacity, overlay=True)
    baseline = inner.y0 + font_size
    for line in lines:
        page.insert_text(
            (inner.x0, baseline),
            line,
            fontname=pdf_font.fontname,
            fontsize=font_size,
            color=(0.12, 0.12, 0.12),
            overlay=True,
        )
        baseline += font_size * line_height
        if baseline > inner.y1 + font_size:
            break
    return truncated


def retouch_existing_bilingual_pdf(
    *,
    input_pdf: Path,
    output_pdf: Path,
    cache_file: Path,
    source_lang: str,
    target_lang: str,
    translator_backend: str,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_base_url: str | None,
    gemini_model: str | None,
    gemini_api_key: str | None,
    glossary: Dict[str, str],
    line_height: float,
    min_font_size: float,
    bg_opacity: float,
    sleep_seconds: float,
    dry_run: bool,
    max_pages: int | None,
    page_selection: set[int] | None,
    font_file: str | None,
    report_file: Path | None = None,
) -> Dict[str, object]:
    cache = TranslationCache(cache_file)
    translator = Translator(
        source_lang=source_lang,
        target_lang=target_lang,
        backend=translator_backend,
        sleep_seconds=sleep_seconds,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        glossary=glossary,
    )
    pdf_font = resolve_pdf_font(font_file)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    use_existing_output = input_pdf.resolve() != output_pdf.resolve() and output_pdf.exists()
    working_pdf = output_pdf if use_existing_output else input_pdf
    doc = fitz.open(working_pdf)
    page_count = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    selected_pages = set(page_selection or [])
    updated_blocks = 0
    truncated_blocks = 0
    mode_counts: Dict[str, int] = {"paragraph": 0, "list": 0, "toc_ref": 0, "code": 0}
    page_results: List[Dict[str, object]] = []

    try:
        for i in range(page_count):
            page_number = i + 1
            if selected_pages and page_number not in selected_pages:
                page_results.append(
                    {
                        "page_index": page_number,
                        "updated_blocks": 0,
                        "truncated_blocks": 0,
                        "skipped": True,
                    }
                )
                continue

            page = doc[i]
            if pdf_font.fontfile:
                try:
                    page.insert_font(fontname=pdf_font.fontname, fontfile=pdf_font.fontfile)
                except Exception:
                    pass

            blocks = extract_retouch_blocks(page)
            page_context_lower = " ".join(
                b.text for b in blocks if is_en_dominant_text(b.text) and not is_ignorable_english_text(b.text)
            ).lower()

            page_updated = 0
            page_truncated = 0
            columns = sorted(set(block.column for block in blocks))
            for column in columns:
                col_blocks = sorted(
                    [block for block in blocks if block.column == column],
                    key=lambda b: (round(b.y0, 2), round(b.x0, 2)),
                )
                en_buffer: List[RetouchBlock] = []

                for idx, block in enumerate(col_blocks):
                    if is_en_dominant_text(block.text) and not is_ignorable_english_text(block.text):
                        if en_buffer and block.y0 - en_buffer[-1].y1 > 70:
                            en_buffer = []
                        en_buffer.append(block)
                        continue

                    if is_zh_dominant_text(block.text):
                        if not en_buffer:
                            continue
                        source_en_blocks = list(en_buffer)
                        new_text, mode = build_retouch_text_for_pair(
                            en_blocks=source_en_blocks,
                            zh_block=block,
                            page_context_lower=page_context_lower,
                            translator=translator,
                            cache=cache,
                            dry_run=dry_run,
                        )
                        en_buffer = []
                        if new_text is None:
                            continue

                        preferred_font_size = block.font_size
                        if source_en_blocks:
                            en_avg_size = mean(b.font_size for b in source_en_blocks)
                            preferred_font_size = max(preferred_font_size, min(11.5, en_avg_size))
                        if mode in {"toc_ref", "list"}:
                            preferred_font_size = max(preferred_font_size, 8.8)

                        rect = fitz.Rect(block.x0 - 1.2, block.y0 - 1.2, block.x1 + 1.2, block.y1 + 1.2)
                        if mode in {"toc_ref", "list"} and source_en_blocks:
                            left = min([b.x0 for b in source_en_blocks] + [block.x0]) - 1.2
                            right = max([b.x1 for b in source_en_blocks] + [block.x1]) + 1.2
                            rect = fitz.Rect(left, rect.y0, right, rect.y1)
                        if mode in {"toc_ref", "list"} and new_text.strip():
                            # TOC/list text often gets flattened into a tiny Chinese bbox.
                            # Expand downward within this column up to the next block boundary.
                            next_y = page.rect.height - 6.0
                            for probe in col_blocks[idx + 1 :]:
                                if probe.y0 > block.y1 + 0.8:
                                    next_y = max(block.y1 + 2.0, probe.y0 - 1.0)
                                    break
                            current_h = max(4.0, rect.height)
                            grow_factor = 8.0 if mode == "toc_ref" else 3.5
                            target_h = current_h * grow_factor
                            max_h = max(current_h, next_y - rect.y0)
                            desired_h = min(max_h, max(current_h, target_h))
                            if desired_h > current_h + 2.0:
                                rect = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + desired_h)
                        truncated = draw_wrapped_text_in_rect(
                            page=page,
                            text=new_text,
                            rect=rect,
                            pdf_font=pdf_font,
                            preferred_font_size=preferred_font_size,
                            min_font_size=min_font_size,
                            line_height=line_height,
                            bg_opacity=bg_opacity,
                        )
                        page_updated += 1
                        if truncated:
                            page_truncated += 1
                        mode_counts[mode] = mode_counts.get(mode, 0) + 1
                        continue

                    if en_buffer and block.y0 - en_buffer[-1].y1 > 80:
                        en_buffer = []

            updated_blocks += page_updated
            truncated_blocks += page_truncated
            page_results.append(
                {
                    "page_index": page_number,
                    "updated_blocks": page_updated,
                    "truncated_blocks": page_truncated,
                }
            )
            print(f"[retouch] page {page_number}/{page_count}, updated={page_updated}, truncated={page_truncated}")
            if (i + 1) % 5 == 0:
                cache.save()

        save_target = output_pdf
        if input_pdf.resolve() == output_pdf.resolve():
            save_target = output_pdf.with_suffix(".retouch.tmp.pdf")
        if save_target.exists():
            save_target.unlink()
        doc.save(save_target)
        if save_target != output_pdf:
            if output_pdf.exists():
                output_pdf.unlink()
            shutil.move(str(save_target), str(output_pdf))

        cache.save()
        report: Dict[str, object] = {
            "input": str(input_pdf),
            "output": str(output_pdf),
            "translator_backend": translator_backend,
            "translator_model": (
                (gemini_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL)
                if translator_backend == "gemini"
                else (llm_model or os.getenv("OPENAI_MODEL") or DEFAULT_LLM_MODEL)
            ),
            "font_file": pdf_font.fontfile or "builtin:china-s",
            "line_height": line_height,
            "min_font_size": min_font_size,
            "bg_opacity": bg_opacity,
            "updated_blocks": updated_blocks,
            "truncated_blocks": truncated_blocks,
            "mode_counts": mode_counts,
            "selected_pages": sorted(selected_pages) if selected_pages else None,
            "pages": page_results,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if report_file:
            write_quality_report(report_file, report)
        return report
    finally:
        try:
            doc.close()
        except Exception:
            pass


def extract_raw_text_blocks(page: fitz.Page, page_index: int) -> List[TextBlock]:
    raw = page.get_text("dict")
    blocks: List[TextBlock] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: List[str] = []
        for line in block.get("lines", []):
            line_parts: List[str] = []
            for span in line.get("spans", []):
                t = span.get("text", "")
                if t.strip():
                    line_parts.append(t.strip())
            if line_parts:
                lines.append(" ".join(line_parts))
        text = normalize_text(" ".join(lines))
        if not is_translatable_english(text):
            continue
        x0, y0, x1, y1 = block["bbox"]
        blocks.append(TextBlock(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1, text=text, column=0))
    blocks.sort(key=lambda b: (round(b.x0, 2), round(b.y0, 2)))
    return blocks


def cluster_blocks_into_columns(blocks: Sequence[TextBlock], page_width: float) -> List[List[TextBlock]]:
    if not blocks:
        return []

    tolerance = max(40.0, page_width * 0.08)
    centers: List[float] = []
    grouped: List[List[TextBlock]] = []

    for block in blocks:
        matched_idx = -1
        best_dist = float("inf")
        for idx, center in enumerate(centers):
            dist = abs(block.x0 - center)
            if dist <= tolerance and dist < best_dist:
                matched_idx = idx
                best_dist = dist

        if matched_idx < 0:
            centers.append(block.x0)
            grouped.append([block])
        else:
            grouped[matched_idx].append(block)
            centers[matched_idx] = (centers[matched_idx] * (len(grouped[matched_idx]) - 1) + block.x0) / len(grouped[matched_idx])

    zipped = list(zip(centers, grouped))
    zipped.sort(key=lambda item: item[0])
    return [col_blocks for _, col_blocks in zipped]


def horizontal_overlap_ratio(a: TextBlock, b: TextBlock) -> float:
    inter = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    min_width = max(1.0, min(a.x1 - a.x0, b.x1 - b.x0))
    return inter / min_width


def merge_column_blocks(column_blocks: Sequence[TextBlock], merge_gap: float, x_tolerance: float, column_index: int) -> List[TextBlock]:
    if not column_blocks:
        return []

    ordered = sorted(column_blocks, key=lambda b: (round(b.y0, 2), round(b.x0, 2)))
    merged: List[TextBlock] = []
    current: TextBlock | None = None

    for block in ordered:
        block.column = column_index
        if current is None:
            current = TextBlock(**block.__dict__)
            continue

        vertical_gap = block.y0 - current.y1
        x_aligned = abs(block.x0 - current.x0) <= x_tolerance
        overlap_ok = horizontal_overlap_ratio(current, block) >= 0.3

        if vertical_gap <= merge_gap and x_aligned and overlap_ok:
            current.text = normalize_text(f"{current.text} {block.text}")
            current.x0 = min(current.x0, block.x0)
            current.y0 = min(current.y0, block.y0)
            current.x1 = max(current.x1, block.x1)
            current.y1 = max(current.y1, block.y1)
        else:
            merged.append(current)
            current = TextBlock(**block.__dict__)

    if current is not None:
        merged.append(current)
    return merged


def extract_text_blocks(page: fitz.Page, page_index: int, order: str = "visual") -> List[TextBlock]:
    raw_blocks = extract_raw_text_blocks(page, page_index)
    columns = cluster_blocks_into_columns(raw_blocks, page.rect.width)

    merged: List[TextBlock] = []
    for col_idx, col_blocks in enumerate(columns):
        merged.extend(
            merge_column_blocks(
                col_blocks,
                merge_gap=7.0,
                x_tolerance=max(24.0, page.rect.width * 0.06),
                column_index=col_idx,
            )
        )

    if order == "column":
        merged.sort(key=lambda b: (b.column, round(b.y0, 2), round(b.x0, 2)))
    else:
        merged.sort(key=lambda b: (round(b.y0, 2), round(b.x0, 2)))
    return merged


def wrap_text_lines(text: str, max_width: float, font: fitz.Font, font_size: float) -> List[str]:
    # Mixed English / Chinese line-wrapping with basic punctuation-aware split.
    tokens: List[str] = []
    buffer = ""
    for ch in text:
        if ch.isspace():
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(" ")
        elif "\u4e00" <= ch <= "\u9fff":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(ch)
        else:
            buffer += ch
    if buffer:
        tokens.append(buffer)

    lines: List[str] = []
    current = ""

    def width(s: str) -> float:
        return font.text_length(s, fontsize=font_size)

    for token in tokens:
        if token == " ":
            if current and not current.endswith(" "):
                current += " "
            continue

        proposed = current + token
        if not current:
            current = token
            continue

        if width(proposed) <= max_width:
            current = proposed
            continue

        lines.append(current.rstrip())
        if width(token) <= max_width:
            current = token
            continue

        # Extremely long token fallback: split by char.
        piece = ""
        for ch in token:
            if width(piece + ch) <= max_width:
                piece += ch
            else:
                if piece:
                    lines.append(piece)
                piece = ch
        current = piece

    if current.strip():
        lines.append(current.rstrip())
    return lines


def layout_text(text: str, width: float, font: fitz.Font, font_size: float, line_height: float) -> tuple[List[str], float]:
    if width <= 0:
        return [], 0.0
    segments = [seg.strip() for seg in text.split("\n") if seg.strip()]
    if not segments:
        return [], 0.0
    all_lines: List[str] = []
    for seg in segments:
        lines = wrap_text_lines(seg, width, font, font_size)
        if lines:
            all_lines.extend(lines)
        else:
            all_lines.append(seg)
    return all_lines, len(all_lines) * font_size * line_height


def translate_with_cache(
    translator: Translator,
    cache: TranslationCache,
    text: str,
    dry_run: bool = False,
) -> str:
    cached = cache.get(text)
    if cached and not looks_like_untranslated(text, cached):
        return cached
    if dry_run:
        translated = f"[ZH] {text}"
    else:
        try:
            translated = translator.translate(text)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and ("OPENAI_API_KEY" in str(exc) or "GEMINI_API_KEY" in str(exc)):
                raise
            print(
                f"[warn] translation failed, fallback to source text: {sanitize_error_message(exc)}",
                file=sys.stderr,
            )
            return text

    if not looks_like_untranslated(text, translated):
        cache.put(text, translated)
    return translated


def translate_many_with_cache(
    translator: Translator,
    cache: TranslationCache,
    texts: Sequence[str],
    dry_run: bool = False,
) -> List[str]:
    if not texts:
        return []

    results: Dict[int, str] = {}
    missing_indexes: List[int] = []
    missing_texts: List[str] = []
    seen_missing: set[str] = set()

    for idx, text in enumerate(texts):
        cached = cache.get(text)
        if cached and not looks_like_untranslated(text, cached):
            results[idx] = cached
            continue
        if text in seen_missing:
            continue
        seen_missing.add(text)
        missing_indexes.append(idx)
        missing_texts.append(text)

    translated_map: Dict[str, str] = {}
    if missing_texts:
        if dry_run:
            translated_batch = [f"[ZH] {text}" for text in missing_texts]
        else:
            try:
                translated_batch = []
                batch_size = 8
                for start in range(0, len(missing_texts), batch_size):
                    batch = missing_texts[start : start + batch_size]
                    translated_batch.extend(translator.translate_batch(batch))
            except Exception as exc:
                if isinstance(exc, RuntimeError) and ("OPENAI_API_KEY" in str(exc) or "GEMINI_API_KEY" in str(exc)):
                    raise
                print(
                    f"[warn] batch translation failed, fallback to single-segment translation: {sanitize_error_message(exc)}",
                    file=sys.stderr,
                )
                translated_batch = []
                for source in missing_texts:
                    try:
                        translated_batch.append(translator.translate(source, retries=3))
                    except Exception:
                        translated_batch.append(source)

        for source, translated in zip(missing_texts, translated_batch):
            translated = translated.strip()
            if translated and looks_like_untranslated(source, translated):
                try:
                    translated = translator.translate(source, retries=3).strip()
                except Exception:
                    pass
            if translated and not looks_like_untranslated(source, translated):
                cache.put(source, translated)
                translated_map[source] = translated
            else:
                translated_map[source] = source

    output: List[str] = []
    for idx, text in enumerate(texts):
        if idx in results:
            output.append(results[idx])
            continue
        cached = cache.get(text)
        if cached and not looks_like_untranslated(text, cached):
            output.append(cached)
            continue
        output.append(translated_map.get(text, text))
    return output


def build_insertions_for_page(
    page: fitz.Page,
    blocks: Sequence[TextBlock],
    translator: Translator,
    cache: TranslationCache,
    pdf_font: PdfFontConfig,
    font_size: float,
    min_font_size: float,
    max_para_ratio: float,
    min_width: float,
    line_height: float,
    horizontal_padding: float,
    dry_run: bool,
) -> List[Insertion]:
    page_width = page.rect.width
    insertions: List[Insertion] = []
    block_texts = [block.text for block in blocks]
    translated_texts = translate_many_with_cache(translator, cache, block_texts, dry_run=dry_run)

    for block, zh_text in zip(blocks, translated_texts):
        zh = zh_text.strip()
        if not zh:
            continue

        x0 = max(horizontal_padding, block.x0)
        x1 = min(page_width - horizontal_padding, block.x1)
        if x1 - x0 < min_width:
            x1 = min(page_width - horizontal_padding, x0 + min_width)
            if x1 - x0 < min_width:
                x0 = max(horizontal_padding, x1 - min_width)

        width = x1 - x0
        if width <= 40:
            continue

        chosen_font_size = font_size
        lines, h = layout_text(zh, width, pdf_font.font, chosen_font_size, line_height)
        source_height = max(1.0, block.y1 - block.y0)
        ratio = h / source_height

        while ratio > max_para_ratio and chosen_font_size > min_font_size:
            chosen_font_size = max(min_font_size, chosen_font_size - 0.5)
            lines, h = layout_text(zh, width, pdf_font.font, chosen_font_size, line_height)
            ratio = h / source_height

        if h <= 0:
            continue

        insertions.append(
            Insertion(
                y=max(0.0, min(page.rect.height, block.y1)),
                x0=x0,
                x1=x1,
                text=zh,
                height=h,
                font_size=chosen_font_size,
                line_count=max(1, len(lines)),
                source_height=source_height,
                source_y0=max(0.0, block.y0),
                source_y1=max(0.0, min(page.rect.height, block.y1)),
                column=block.column,
            )
        )

    insertions.sort(key=lambda ins: (round(ins.y, 2), round(ins.x0, 2)))
    return insertions


def group_insertions(insertions: Sequence[Insertion], gap_before: float, gap_after: float, y_tolerance: float = 14.0) -> List[InsertionGroup]:
    if not insertions:
        return []

    ordered = sorted(insertions, key=lambda ins: (round(ins.y, 2), round(ins.x0, 2)))
    groups: List[InsertionGroup] = []
    current_items: List[Insertion] = [ordered[0]]
    current_y = ordered[0].y

    for ins in ordered[1:]:
        if abs(ins.y - current_y) <= y_tolerance:
            current_items.append(ins)
            current_y = max(current_y, ins.y)
        else:
            band_height = gap_before + max(item.height for item in current_items) + gap_after
            groups.append(InsertionGroup(y=current_y, insertions=current_items, band_height=band_height))
            current_items = [ins]
            current_y = ins.y

    band_height = gap_before + max(item.height for item in current_items) + gap_after
    groups.append(InsertionGroup(y=current_y, insertions=current_items, band_height=band_height))
    return groups


def merge_intervals(intervals: Sequence[tuple[float, float]]) -> List[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals)
    merged: List[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def build_forbidden_cut_intervals(insertions: Sequence[Insertion], margin: float = 1.2) -> List[tuple[float, float]]:
    intervals = [
        (max(0.0, ins.source_y0 - margin), max(0.0, ins.source_y1 + margin))
        for ins in insertions
    ]
    return merge_intervals(intervals)


def adjust_cut_y(y: float, forbidden_intervals: Sequence[tuple[float, float]], page_height: float) -> float:
    adjusted = max(0.0, min(page_height, y))
    for _ in range(40):
        moved = False
        for start, end in forbidden_intervals:
            if start <= adjusted <= end:
                adjusted = min(page_height, end + 0.8)
                moved = True
                break
        if not moved:
            break
    return adjusted


def stitch_page_with_insertions(
    src_doc: fitz.Document,
    src_page_index: int,
    dst_doc: fitz.Document,
    insertions: Sequence[Insertion],
    pdf_font: PdfFontConfig,
    line_height: float,
    gap_before: float,
    gap_after: float,
    group_y_tolerance: float,
    bg_opacity: float,
) -> List[InsertionGroup]:
    src_page = src_doc[src_page_index]
    page_rect = src_page.rect
    w = page_rect.width
    h = page_rect.height

    groups = group_insertions(
        insertions,
        gap_before=gap_before,
        gap_after=gap_after,
        y_tolerance=group_y_tolerance,
    )
    forbidden_intervals = build_forbidden_cut_intervals(insertions)
    total_extra = sum(group.band_height for group in groups)
    dst_page = dst_doc.new_page(width=w, height=h + total_extra)
    if pdf_font.fontfile:
        try:
            dst_page.insert_font(fontname=pdf_font.fontname, fontfile=pdf_font.fontfile)
        except Exception:
            pass

    prev_y = 0.0
    shift = 0.0

    for group in groups:
        target_y = adjust_cut_y(group.y, forbidden_intervals, h)
        y = max(prev_y, min(h, target_y))

        if y > prev_y:
            src_clip = fitz.Rect(0, prev_y, w, y)
            dst_rect = fitz.Rect(0, prev_y + shift, w, y + shift)
            dst_page.show_pdf_page(dst_rect, src_doc, src_page_index, clip=src_clip)

        text_top = y + shift + gap_before
        band_rect = fitz.Rect(0, y + shift, w, y + shift + group.band_height)
        dst_page.draw_rect(band_rect, color=None, fill=(1, 1, 1), fill_opacity=1.0, overlay=True)
        for ins in group.insertions:
            text_width = max(10.0, ins.x1 - ins.x0)
            lines, measured_height = layout_text(ins.text, text_width, pdf_font.font, ins.font_size, line_height)
            if not lines:
                continue

            text_height = max(ins.height, measured_height)
            bg_rect = fitz.Rect(ins.x0 - 1.5, text_top - 1.5, ins.x1 + 1.5, text_top + text_height + 1.5)
            dst_page.draw_rect(bg_rect, color=None, fill=(1, 1, 1), fill_opacity=bg_opacity, overlay=True)

            baseline_y = text_top + ins.font_size
            for line in lines:
                dst_page.insert_text(
                    (ins.x0, baseline_y),
                    line,
                    fontname=pdf_font.fontname,
                    fontsize=ins.font_size,
                    color=(0.12, 0.12, 0.12),
                    overlay=True,
                )
                baseline_y += ins.font_size * line_height

        shift += group.band_height
        prev_y = y

    if prev_y < h:
        src_clip = fitz.Rect(0, prev_y, w, h)
        dst_rect = fitz.Rect(0, prev_y + shift, w, h + shift)
        dst_page.show_pdf_page(dst_rect, src_doc, src_page_index, clip=src_clip)
    return groups


def summarize_layout(
    page_index: int,
    page_height: float,
    insertions: Sequence[Insertion],
    groups: Sequence[InsertionGroup],
) -> Dict[str, float | int]:
    extra_height = sum(group.band_height for group in groups)
    expansion_ratio = extra_height / max(page_height, 1.0)
    multi_column_groups = [g for g in groups if len(g.insertions) > 1]
    if multi_column_groups:
        imbalance_values: List[float] = []
        for g in multi_column_groups:
            heights = [item.height for item in g.insertions]
            max_h = max(heights)
            min_h = min(heights)
            imbalance_values.append((max_h - min_h) / max(max_h, 1.0))
        column_imbalance = mean(imbalance_values)
    else:
        column_imbalance = 0.0

    cramped = 0
    spaced_latin = 0
    shrink_count = 0
    for ins in insertions:
        if ins.height / max(ins.source_height, 1.0) > 3.2:
            cramped += 1
        if SPACED_LATIN_RE.search(ins.text):
            spaced_latin += 1
        if ins.font_size < 9.5:
            shrink_count += 1

    return {
        "page_index": page_index,
        "insertions": len(insertions),
        "groups": len(groups),
        "extra_height": round(extra_height, 2),
        "expansion_ratio": round(expansion_ratio, 4),
        "column_imbalance": round(column_imbalance, 4),
        "cramped_insertions": cramped,
        "spaced_latin_insertions": spaced_latin,
        "shrunk_insertions": shrink_count,
    }


def compute_quality_score(report: Dict[str, object]) -> float:
    pages = report.get("pages", [])
    if not isinstance(pages, list) or not pages:
        return 9999.0

    expansions = [float(p.get("expansion_ratio", 0.0)) for p in pages if isinstance(p, dict)]
    imbalances = [float(p.get("column_imbalance", 0.0)) for p in pages if isinstance(p, dict)]
    cramped_total = sum(int(p.get("cramped_insertions", 0)) for p in pages if isinstance(p, dict))
    spaced_total = sum(int(p.get("spaced_latin_insertions", 0)) for p in pages if isinstance(p, dict))
    shrunk_total = sum(int(p.get("shrunk_insertions", 0)) for p in pages if isinstance(p, dict))
    insertion_total = max(1, sum(int(p.get("insertions", 0)) for p in pages if isinstance(p, dict)))

    avg_expansion = mean(expansions) if expansions else 0.0
    p90_expansion = sorted(expansions)[int(0.9 * (len(expansions) - 1))] if expansions else 0.0
    avg_imbalance = mean(imbalances) if imbalances else 0.0
    cramped_ratio = cramped_total / insertion_total
    spaced_ratio = spaced_total / insertion_total
    shrink_ratio = shrunk_total / insertion_total

    score = (
        avg_expansion * 45.0
        + p90_expansion * 30.0
        + avg_imbalance * 20.0
        + cramped_ratio * 20.0
        + spaced_ratio * 120.0
        + shrink_ratio * 35.0
    )
    return round(score, 3)


def write_quality_report(report_file: Path, report: Dict[str, object]) -> None:
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def convert_and_score_pdf(
    *,
    input_pdf: Path,
    output_pdf: Path,
    cache_file: Path,
    source_lang: str,
    target_lang: str,
    translator_backend: str,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_base_url: str | None,
    gemini_model: str | None,
    gemini_api_key: str | None,
    glossary: Dict[str, str],
    font_size: float,
    min_font_size: float,
    max_para_ratio: float,
    line_height: float,
    min_width: float,
    gap_before: float,
    gap_after: float,
    group_y_tolerance: float,
    horizontal_padding: float,
    bg_opacity: float,
    sleep_seconds: float,
    dry_run: bool,
    max_pages: int | None,
    font_file: str | None,
    start_page: int = 1,
    end_page: int | None = None,
    report_file: Path | None = None,
    quiet: bool = False,
) -> Dict[str, object]:
    report = convert_pdf_to_bilingual_pdf(
        input_pdf=input_pdf,
        output_pdf=output_pdf,
        cache_file=cache_file,
        source_lang=source_lang,
        target_lang=target_lang,
        translator_backend=translator_backend,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        glossary=glossary,
        font_size=font_size,
        min_font_size=min_font_size,
        max_para_ratio=max_para_ratio,
        line_height=line_height,
        min_width=min_width,
        gap_before=gap_before,
        gap_after=gap_after,
        group_y_tolerance=group_y_tolerance,
        horizontal_padding=horizontal_padding,
        bg_opacity=bg_opacity,
        sleep_seconds=sleep_seconds,
        dry_run=dry_run,
        max_pages=max_pages,
        start_page=start_page,
        end_page=end_page,
        font_file=font_file,
        quality_report_file=report_file,
        quiet=quiet,
    )
    report["quality_score"] = compute_quality_score(report)
    if report_file:
        write_quality_report(report_file, report)
    return report


def convert_pdf_to_bilingual_pdf(
    input_pdf: Path,
    output_pdf: Path,
    cache_file: Path,
    source_lang: str,
    target_lang: str,
    translator_backend: str,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_base_url: str | None,
    gemini_model: str | None,
    gemini_api_key: str | None,
    glossary: Dict[str, str],
    font_size: float,
    min_font_size: float,
    max_para_ratio: float,
    line_height: float,
    min_width: float,
    gap_before: float,
    gap_after: float,
    group_y_tolerance: float,
    horizontal_padding: float,
    bg_opacity: float,
    sleep_seconds: float,
    dry_run: bool,
    max_pages: int | None,
    font_file: str | None,
    start_page: int = 1,
    end_page: int | None = None,
    quality_report_file: Path | None = None,
    quiet: bool = False,
) -> Dict[str, object]:
    cache = TranslationCache(cache_file)
    translator = Translator(
        source_lang=source_lang,
        target_lang=target_lang,
        backend=translator_backend,
        sleep_seconds=sleep_seconds,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        glossary=glossary,
    )
    pdf_font = resolve_pdf_font(font_file)

    src_doc = fitz.open(input_pdf)
    dst_doc = fitz.open()
    page_reports: List[Dict[str, float | int]] = []

    try:
        total_pages = src_doc.page_count
        bounded_total = total_pages if max_pages is None else min(total_pages, max_pages)
        start_idx = max(0, start_page - 1)
        end_idx = bounded_total - 1 if end_page is None else min(bounded_total - 1, end_page - 1)
        if start_idx > end_idx:
            raise ValueError(f"Invalid page range: start_page={start_page}, end_page={end_page}, max_pages={max_pages}")

        for i in range(start_idx, end_idx + 1):
            page = src_doc[i]
            blocks = extract_text_blocks(page, page_index=i, order="visual")
            insertions = build_insertions_for_page(
                page=page,
                blocks=blocks,
                translator=translator,
                cache=cache,
                pdf_font=pdf_font,
                font_size=font_size,
                min_font_size=min_font_size,
                max_para_ratio=max_para_ratio,
                min_width=min_width,
                line_height=line_height,
                horizontal_padding=horizontal_padding,
                dry_run=dry_run,
            )
            groups = stitch_page_with_insertions(
                src_doc=src_doc,
                src_page_index=i,
                dst_doc=dst_doc,
                insertions=insertions,
                pdf_font=pdf_font,
                line_height=line_height,
                gap_before=gap_before,
                gap_after=gap_after,
                group_y_tolerance=group_y_tolerance,
                bg_opacity=bg_opacity,
            )
            page_reports.append(
                summarize_layout(
                    page_index=i + 1,
                    page_height=page.rect.height,
                    insertions=insertions,
                    groups=groups,
                )
            )
            if (i + 1) % 5 == 0:
                cache.save()
            if not quiet:
                print(f"[pdf] page {i + 1}/{bounded_total}, paragraphs={len(insertions)}")

        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        dst_doc.save(output_pdf)
        cache.save()
        report: Dict[str, object] = {
            "input": str(input_pdf),
            "output": str(output_pdf),
            "translator_backend": translator_backend,
            "translator_model": (
                (gemini_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL)
                if translator_backend == "gemini"
                else (llm_model or os.getenv("OPENAI_MODEL") or DEFAULT_LLM_MODEL)
            ),
            "font_file": pdf_font.fontfile or "builtin:china-s",
            "font_size": font_size,
            "min_font_size": min_font_size,
            "max_para_ratio": max_para_ratio,
            "line_height": line_height,
            "min_width": min_width,
            "gap_before": gap_before,
            "gap_after": gap_after,
            "group_y_tolerance": group_y_tolerance,
            "horizontal_padding": horizontal_padding,
            "bg_opacity": bg_opacity,
            "start_page": start_idx + 1,
            "end_page": end_idx + 1,
            "pages": page_reports,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        report["quality_score"] = compute_quality_score(report)
        if quality_report_file:
            write_quality_report(quality_report_file, report)
        return report
    finally:
        src_doc.close()
        dst_doc.close()


def default_refine_profiles() -> List[Dict[str, float | str]]:
    return [
        {
            "name": "balanced",
            "font_size": 10.0,
            "min_font_size": 8.8,
            "max_para_ratio": 3.0,
            "line_height": 1.32,
            "min_width": 170.0,
            "gap_before": 3.0,
            "gap_after": 4.0,
            "group_y_tolerance": 14.0,
            "horizontal_padding": 20.0,
            "bg_opacity": 1.0,
        },
        {
            "name": "compact",
            "font_size": 9.2,
            "min_font_size": 8.8,
            "max_para_ratio": 3.0,
            "line_height": 1.24,
            "min_width": 160.0,
            "gap_before": 2.0,
            "gap_after": 3.0,
            "group_y_tolerance": 13.0,
            "horizontal_padding": 18.0,
            "bg_opacity": 1.0,
        },
        {
            "name": "readable",
            "font_size": 10.6,
            "min_font_size": 9.0,
            "max_para_ratio": 3.2,
            "line_height": 1.36,
            "min_width": 182.0,
            "gap_before": 4.0,
            "gap_after": 6.0,
            "group_y_tolerance": 15.0,
            "horizontal_padding": 20.0,
            "bg_opacity": 1.0,
        },
        {
            "name": "tight_spacing",
            "font_size": 9.6,
            "min_font_size": 8.4,
            "max_para_ratio": 2.9,
            "line_height": 1.26,
            "min_width": 165.0,
            "gap_before": 2.5,
            "gap_after": 3.5,
            "group_y_tolerance": 12.0,
            "horizontal_padding": 18.0,
            "bg_opacity": 1.0,
        },
    ]


def refine_pdf_layout(
    *,
    input_pdf: Path,
    output_pdf: Path,
    cache_file: Path,
    source_lang: str,
    target_lang: str,
    translator_backend: str,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_base_url: str | None,
    gemini_model: str | None,
    gemini_api_key: str | None,
    glossary: Dict[str, str],
    sleep_seconds: float,
    dry_run: bool,
    max_pages: int | None,
    font_file: str | None,
    report_file: Path | None,
) -> Dict[str, object]:
    refine_dir = output_pdf.parent / f".{output_pdf.stem}.refine"
    refine_dir.mkdir(parents=True, exist_ok=True)
    profiles = default_refine_profiles()
    candidate_results: List[Dict[str, object]] = []

    for profile in profiles:
        profile_name = str(profile["name"])
        candidate_output = refine_dir / f"{profile_name}.pdf"
        candidate_report_file = refine_dir / f"{profile_name}.report.json"

        report = convert_and_score_pdf(
            input_pdf=input_pdf,
            output_pdf=candidate_output,
            cache_file=cache_file,
            source_lang=source_lang,
            target_lang=target_lang,
            translator_backend=translator_backend,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            glossary=glossary,
            font_size=float(profile["font_size"]),
            min_font_size=float(profile["min_font_size"]),
            max_para_ratio=float(profile["max_para_ratio"]),
            line_height=float(profile["line_height"]),
            min_width=float(profile["min_width"]),
            gap_before=float(profile["gap_before"]),
            gap_after=float(profile["gap_after"]),
            group_y_tolerance=float(profile["group_y_tolerance"]),
            horizontal_padding=float(profile["horizontal_padding"]),
            bg_opacity=float(profile["bg_opacity"]),
            sleep_seconds=sleep_seconds,
            dry_run=dry_run,
            max_pages=max_pages,
            font_file=font_file,
            report_file=candidate_report_file,
            quiet=True,
        )
        score = float(report.get("quality_score", 9999.0))
        candidate_results.append(
            {
                "name": profile_name,
                "score": score,
                "output": str(candidate_output),
                "report": str(candidate_report_file),
                "params": profile,
            }
        )
        print(f"[refine] profile={profile_name} score={score}")

    best = min(candidate_results, key=lambda item: float(item["score"]))
    best_output = Path(str(best["output"]))
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_output, output_pdf)

    summary = {
        "input": str(input_pdf),
        "output": str(output_pdf),
        "best_profile": best["name"],
        "best_score": best["score"],
        "candidates": candidate_results,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if report_file:
        write_quality_report(report_file, summary)
    return summary


def audit_bilingual_pdf(
    *,
    bilingual_pdf: Path,
    screenshot_dir: Path,
    audit_report_file: Path,
    layout_report_file: Path | None,
    render_scale: float,
    max_pages: int | None,
) -> Dict[str, object]:
    doc = fitz.open(bilingual_pdf)
    layout_pages: Dict[int, Dict[str, object]] = {}
    if layout_report_file and layout_report_file.exists():
        try:
            loaded = json.loads(layout_report_file.read_text(encoding="utf-8"))
            for p in loaded.get("pages", []):
                if isinstance(p, dict) and "page_index" in p:
                    layout_pages[int(p["page_index"])] = p
        except Exception:
            layout_pages = {}

    screenshot_dir.mkdir(parents=True, exist_ok=True)
    page_count = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    page_results: List[Dict[str, object]] = []
    issue_pages: List[int] = []

    try:
        for i in range(page_count):
            page = doc[i]
            png_path = screenshot_dir / f"page_{i + 1:03d}.png"
            pix = page.get_pixmap(matrix=fitz.Matrix(render_scale, render_scale), alpha=False)
            pix.save(str(png_path))

            lines = [ln.strip() for ln in page.get_text("text").splitlines() if ln.strip()]
            cjk_lines = [ln for ln in lines if CJK_RE.search(ln)]
            en_lines = [ln for ln in lines if ENGLISH_LETTER_RE.search(ln)]
            spaced_lines = [ln for ln in cjk_lines if SPACED_LATIN_RE.search(ln)]

            layout = layout_pages.get(i + 1, {})
            expansion_ratio = float(layout.get("expansion_ratio", 0.0)) if layout else 0.0
            imbalance = float(layout.get("column_imbalance", 0.0)) if layout else 0.0

            flags: List[str] = []
            if len(en_lines) >= 4 and len(cjk_lines) == 0:
                flags.append("missing_chinese")
            if spaced_lines:
                flags.append("spaced_latin")
            if expansion_ratio > 1.0:
                flags.append("high_expansion")
            if imbalance > 0.62:
                flags.append("column_imbalance")

            if flags:
                issue_pages.append(i + 1)

            page_results.append(
                {
                    "page_index": i + 1,
                    "screenshot": str(png_path),
                    "line_count": len(lines),
                    "english_line_count": len(en_lines),
                    "chinese_line_count": len(cjk_lines),
                    "spaced_latin_line_count": len(spaced_lines),
                    "expansion_ratio": expansion_ratio,
                    "column_imbalance": imbalance,
                    "flags": flags,
                }
            )
            print(f"[audit] page {i + 1}/{page_count}, flags={','.join(flags) if flags else 'ok'}")
    finally:
        doc.close()

    report: Dict[str, object] = {
        "input_pdf": str(bilingual_pdf),
        "screenshot_dir": str(screenshot_dir),
        "page_count": page_count,
        "issue_pages": issue_pages,
        "pages": page_results,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_quality_report(audit_report_file, report)
    return report


def convert_pdf_to_bilingual_epub(
    input_pdf: Path,
    output_epub: Path,
    cache_file: Path,
    source_lang: str,
    target_lang: str,
    translator_backend: str,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_base_url: str | None,
    gemini_model: str | None,
    gemini_api_key: str | None,
    glossary: Dict[str, str],
    title: str,
    author: str,
    sleep_seconds: float,
    dry_run: bool,
    max_pages: int | None,
):
    cache = TranslationCache(cache_file)
    translator = Translator(
        source_lang=source_lang,
        target_lang=target_lang,
        backend=translator_backend,
        sleep_seconds=sleep_seconds,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        glossary=glossary,
    )

    doc = fitz.open(input_pdf)
    book = epub.EpubBook()
    book.set_identifier(str(int(time.time())))
    book.set_title(title)
    book.set_language("zh")
    book.add_author(author)

    style = """
body { font-family: 'Helvetica', sans-serif; line-height: 1.6; padding: 1rem; }
h2 { margin: 1.2rem 0 0.8rem 0; border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }
.para { margin: 0.8rem 0 1rem 0; }
.en { margin: 0; color: #111; }
.zh { margin: 0.35rem 0 0 0; color: #1f4f8c; }
""".strip()

    nav_items = []
    spine_items = ["nav"]
    style_item = epub.EpubItem(uid="style_main", file_name="style/main.css", media_type="text/css", content=style)
    book.add_item(style_item)

    try:
        page_count = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
        for i in range(page_count):
            page = doc[i]
            blocks = extract_text_blocks(page, page_index=i, order="column")
            parts = [f"<h2>Page {i + 1}</h2>"]

            for b in blocks:
                zh = translate_with_cache(translator, cache, b.text, dry_run=dry_run)
                parts.append(
                    "<div class='para'>"
                    f"<p class='en'>{html.escape(b.text)}</p>"
                    f"<p class='zh'>{html.escape(zh)}</p>"
                    "</div>"
                )

            chapter = epub.EpubHtml(
                title=f"Page {i + 1}",
                file_name=f"page_{i + 1}.xhtml",
                lang="zh",
            )
            chapter.content = (
                "<html><head><link rel='stylesheet' type='text/css' href='style/main.css'/></head>"
                "<body>"
                + "\n".join(parts)
                + "</body></html>"
            )
            chapter.add_item(style_item)

            book.add_item(chapter)
            nav_items.append(chapter)
            spine_items.append(chapter)
            print(f"[epub] page {i + 1}/{page_count}, paragraphs={len(blocks)}")

        book.toc = tuple(nav_items)
        book.spine = spine_items
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())

        output_epub.parent.mkdir(parents=True, exist_ok=True)
        epub.write_epub(str(output_epub), book)
        cache.save()
    finally:
        doc.close()


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert English PDFs into bilingual Chinese versions (PDF / EPUB).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", type=Path, help="Input PDF path")
    common.add_argument("output", type=Path, help="Output file path")
    common.add_argument(
        "--cache",
        type=Path,
        default=Path(".cache/translation_cache_enzh.json"),
        help="Translation cache JSON path",
    )
    common.add_argument("--source-lang", default="en", help="Source language code")
    common.add_argument("--target-lang", default="zh-CN", help="Target language code")
    common.add_argument(
        "--translator-backend",
        choices=["gemini", "llm", "google"],
        default=os.getenv("TRANSLATOR_BACKEND", "gemini"),
        help="Translation backend. Default: gemini",
    )
    common.add_argument("--llm-model", default=os.getenv("OPENAI_MODEL", DEFAULT_LLM_MODEL), help="LLM model name")
    common.add_argument("--llm-api-key", default=None, help="LLM API key (fallback to OPENAI_API_KEY env)")
    common.add_argument(
        "--llm-base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_LLM_BASE_URL),
        help="LLM API base URL (OpenAI compatible)",
    )
    common.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL), help="Gemini model name")
    common.add_argument("--gemini-api-key", default=None, help="Gemini API key (fallback to GEMINI_API_KEY env)")
    common.add_argument(
        "--glossary-file",
        type=Path,
        default=None,
        help="Optional glossary JSON file: {\"source_term\": \"target_term\"}",
    )
    common.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between translation requests")
    common.add_argument("--dry-run", action="store_true", help="Skip remote translation and use placeholder text")
    common.add_argument("--max-pages", type=int, default=None, help="Limit pages for quick testing")

    pdf_parser = sub.add_parser("pdf", parents=[common], help="Create bilingual PDF")
    pdf_parser.add_argument("--font-size", type=float, default=10.0)
    pdf_parser.add_argument("--min-font-size", type=float, default=8.5)
    pdf_parser.add_argument("--max-para-ratio", type=float, default=3.0)
    pdf_parser.add_argument("--line-height", type=float, default=1.35)
    pdf_parser.add_argument("--min-width", type=float, default=180.0)
    pdf_parser.add_argument("--gap-before", type=float, default=4.0)
    pdf_parser.add_argument("--gap-after", type=float, default=6.0)
    pdf_parser.add_argument("--group-y-tolerance", type=float, default=14.0)
    pdf_parser.add_argument("--horizontal-padding", type=float, default=20.0)
    pdf_parser.add_argument("--bg-opacity", type=float, default=1.0)
    pdf_parser.add_argument("--font-file", default=None, help="Custom CJK font file path (.ttf/.otf/.ttc)")
    pdf_parser.add_argument("--quality-report", type=Path, default=None, help="Write layout quality report JSON")
    pdf_parser.add_argument("--start-page", type=int, default=1, help="Start page (1-based, inclusive)")
    pdf_parser.add_argument("--end-page", type=int, default=None, help="End page (1-based, inclusive)")

    epub_parser = sub.add_parser("epub", parents=[common], help="Create bilingual EPUB")
    epub_parser.add_argument("--title", default="Bilingual PDF Conversion")
    epub_parser.add_argument("--author", default="PDFParaTranslate")

    refine_parser = sub.add_parser("refine", parents=[common], help="Auto-tune layout and output best bilingual PDF")
    refine_parser.add_argument("--font-file", default=None, help="Custom CJK font file path (.ttf/.otf/.ttc)")
    refine_parser.add_argument("--quality-report", type=Path, default=None, help="Write refine summary JSON")

    retouch_parser = sub.add_parser(
        "retouch",
        parents=[common],
        help="Refine an existing bilingual PDF by rewriting Chinese blocks in place",
    )
    retouch_parser.add_argument("--line-height", type=float, default=1.33)
    retouch_parser.add_argument("--min-font-size", type=float, default=6.6)
    retouch_parser.add_argument("--bg-opacity", type=float, default=1.0)
    retouch_parser.add_argument(
        "--pages",
        default=None,
        help="Optional page selection like 1-5,8,10-12",
    )
    retouch_parser.add_argument("--font-file", default=None, help="Custom CJK font file path (.ttf/.otf/.ttc)")
    retouch_parser.add_argument("--quality-report", type=Path, default=None, help="Write retouch summary JSON")

    audit_parser = sub.add_parser("audit", help="Audit bilingual PDF by page and export screenshots")
    audit_parser.add_argument("input", type=Path, help="Bilingual PDF to audit")
    audit_parser.add_argument(
        "--screenshot-dir",
        type=Path,
        default=Path(".cache/page_screenshots"),
        help="Directory for per-page PNG files",
    )
    audit_parser.add_argument(
        "--audit-report",
        type=Path,
        default=Path(".cache/layout_audit.json"),
        help="Audit report JSON path",
    )
    audit_parser.add_argument(
        "--layout-report",
        type=Path,
        default=None,
        help="Layout report JSON produced by pdf/refine commands",
    )
    audit_parser.add_argument("--render-scale", type=float, default=1.5)
    audit_parser.add_argument("--max-pages", type=int, default=None)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    glossary = load_glossary(args.glossary_file) if args.command in {"pdf", "epub", "refine", "retouch"} else {}

    if args.command == "pdf":
        report = convert_pdf_to_bilingual_pdf(
            input_pdf=args.input,
            output_pdf=args.output,
            cache_file=args.cache,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            translator_backend=args.translator_backend,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            llm_base_url=args.llm_base_url,
            gemini_model=args.gemini_model,
            gemini_api_key=args.gemini_api_key,
            glossary=glossary,
            font_size=args.font_size,
            min_font_size=args.min_font_size,
            max_para_ratio=args.max_para_ratio,
            line_height=args.line_height,
            min_width=args.min_width,
            gap_before=args.gap_before,
            gap_after=args.gap_after,
            group_y_tolerance=args.group_y_tolerance,
            horizontal_padding=args.horizontal_padding,
            bg_opacity=args.bg_opacity,
            sleep_seconds=args.sleep,
            dry_run=args.dry_run,
            max_pages=args.max_pages,
            start_page=args.start_page,
            end_page=args.end_page,
            font_file=args.font_file,
            quality_report_file=args.quality_report,
        )
        print(f"[pdf] quality_score={report.get('quality_score')}")
        return 0

    if args.command == "epub":
        convert_pdf_to_bilingual_epub(
            input_pdf=args.input,
            output_epub=args.output,
            cache_file=args.cache,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            translator_backend=args.translator_backend,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            llm_base_url=args.llm_base_url,
            gemini_model=args.gemini_model,
            gemini_api_key=args.gemini_api_key,
            glossary=glossary,
            title=args.title,
            author=args.author,
            sleep_seconds=args.sleep,
            dry_run=args.dry_run,
            max_pages=args.max_pages,
        )
        return 0

    if args.command == "refine":
        summary = refine_pdf_layout(
            input_pdf=args.input,
            output_pdf=args.output,
            cache_file=args.cache,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            translator_backend=args.translator_backend,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            llm_base_url=args.llm_base_url,
            gemini_model=args.gemini_model,
            gemini_api_key=args.gemini_api_key,
            glossary=glossary,
            sleep_seconds=args.sleep,
            dry_run=args.dry_run,
            max_pages=args.max_pages,
            font_file=args.font_file,
            report_file=args.quality_report,
        )
        print(f"[refine] best_profile={summary['best_profile']} best_score={summary['best_score']}")
        return 0

    if args.command == "retouch":
        report = retouch_existing_bilingual_pdf(
            input_pdf=args.input,
            output_pdf=args.output,
            cache_file=args.cache,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            translator_backend=args.translator_backend,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            llm_base_url=args.llm_base_url,
            gemini_model=args.gemini_model,
            gemini_api_key=args.gemini_api_key,
            glossary=glossary,
            line_height=args.line_height,
            min_font_size=args.min_font_size,
            bg_opacity=args.bg_opacity,
            sleep_seconds=args.sleep,
            dry_run=args.dry_run,
            max_pages=args.max_pages,
            page_selection=parse_page_selection(args.pages),
            font_file=args.font_file,
            report_file=args.quality_report,
        )
        print(
            f"[retouch] updated_blocks={report.get('updated_blocks')} "
            f"truncated_blocks={report.get('truncated_blocks')}"
        )
        return 0

    if args.command == "audit":
        report = audit_bilingual_pdf(
            bilingual_pdf=args.input,
            screenshot_dir=args.screenshot_dir,
            audit_report_file=args.audit_report,
            layout_report_file=args.layout_report,
            render_scale=args.render_scale,
            max_pages=args.max_pages,
        )
        print(f"[audit] issue_pages={report['issue_pages']}")
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
