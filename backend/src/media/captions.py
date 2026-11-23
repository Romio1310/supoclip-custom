import time as _time
"""Captions helpers for the video pipeline."""

import unicodedata
from typing import Any
from typing import Dict
from typing import Iterable
from ..font_registry import FONTS_DIR
from typing import List
from typing import Optional
from ..emoji_captions import POWER_WORDS
from pathlib import Path
from typing import Tuple
from ..emoji_captions import annotate_caption_words
from ..font_registry import find_font_path
from ..font_registry import get_font_advance_metrics
from ..font_registry import get_font_codepoints
from ..font_registry import get_font_family_name
from ..caption_templates import get_template
from ..clip_source_map import normalize_source_ranges
from ..emoji_captions import normalize_token
import cv2
import numpy as np
import tempfile
from .common import (
    EMOJI_FONT_NAME,
    HOOK_TITLE_MIN_SECONDS,
    HOOK_TITLE_SECONDS,
    HOOK_TITLE_SIDE_MARGIN_FRAC,
    HOOK_TITLE_TOP_MARGIN_FRAC,
    _EMOJI_SUPPORT_CACHE,
    logger,
)
from .ffmpeg import (
    rendered_ranges_duration,
    run_ffmpeg_command,
    subtitles_filter_fragment,
)
from .transcription import (
    load_cached_transcript_data,
)
from .timeline import (
    get_absolute_words_in_range,
    get_words_for_keep_ranges,
    get_words_in_range,
)


import json as _json
import os as _os
import urllib.request as _urllib_request

_DEVANAGARI_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "अः": "ah", "ऑ": "o",
}
_DEVANAGARI_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ं": "n", "ँ": "n", "ः": "h",
}
_DEVANAGARI_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "क्ष": "ksh", "त्र": "tr", "ज्ञ": "gy",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}

def _fallback_devanagari_to_hinglish(word: str) -> str:
    if not any("\u0900" <= ch <= "\u097F" for ch in word):
        return word
    norm = unicodedata.normalize("NFC", word)
    out = []
    n = len(norm)
    i = 0
    while i < n:
        ch = norm[i]
        nxt = norm[i + 1] if i + 1 < n else ""
        if ch in _DEVANAGARI_VOWELS:
            out.append(_DEVANAGARI_VOWELS[ch])
            i += 1
        elif ch in _DEVANAGARI_CONSONANTS:
            base = _DEVANAGARI_CONSONANTS[ch]
            if nxt == "्":
                out.append(base)
                i += 2
            elif nxt in _DEVANAGARI_MATRAS:
                out.append(base + _DEVANAGARI_MATRAS[nxt])
                i += 2
            else:
                is_word_end = (i == n - 1) or (not ("\u0900" <= nxt <= "\u097F"))
                out.append(base if (is_word_end and len(out) > 0) else base + "a")
                i += 1
        elif ch in _DEVANAGARI_MATRAS:
            out.append(_DEVANAGARI_MATRAS[ch])
            i += 1
        elif ch == "्":
            i += 1
        else:
            out.append(ch)
            i += 1
    res = "".join(out)
    if res.endswith("aa") and len(res) > 2:
        res = res[:-1]
    return res

def _get_active_gemini_models(api_key: str) -> List[str]:
    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
    ]
    try:
        req = _urllib_request.Request(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
        with _urllib_request.urlopen(req, timeout=10) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
        available = [
            m["name"].split("/")[-1]
            for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
            and "tts" not in m["name"] and "image" not in m["name"] and "embedding" not in m["name"]
        ]
        ordered = [m for m in preferred if m in available]
        for m in available:
            if "flash" in m and m not in ordered:
                ordered.append(m)
        if ordered:
            return ordered[:3]
    except Exception:
        pass
    return preferred

def _gemini_hinglish_batch(tokens: List[str]) -> Optional[List[str]]:
    api_key = _os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or not tokens:
        return None
    indexed_in = {str(i): tok for i, tok in enumerate(tokens)}
    prompt = (
        "Convert each value in this JSON object from Devanagari Hindi/Hinglish ASR tokens into clean natural Roman Hinglish. "
        "RULES:\n"
        "1. Return ONLY a JSON object with the EXACT SAME string keys ('0', '1', ...).\n"
        "2. Restore English words written phonetically in Devanagari to proper English spelling (e.g., 'प्ले'->'Play', 'स्टेशन'->'Station', 'फाइव'->'5', 'एक्स'->'Xbox', 'बॉक्स'->'', 'इंटरनल'->'internal', 'स्ट्रीमिग'->'streaming', 'लैपटॉप'->'laptop', 'सॉफ्टवेयर'->'software', 'ओबीएस'->'OBS', 'रिकमेंड'->'recommend', 'प्रोफेशनल'->'professional', 'सब्सक्राइब'->'subscribe', 'गेमिंग'->'Gaming', 'लाइव'->'Live', 'सेटअप'->'Setup', 'गाइड'->'Guide').\n"
        "3. Write Hindi words in natural conversational Hinglish without diacritics (e.g., 'कैसे'->'kaise', 'क्योंकि'->'kyunki', 'होता'->'hota', 'नहीं'->'nahi').\n"
        "4. Keep punctuation and technical numbers intact (e.g., 'PS5', 'GTA 6', '1080p', '60fps', '1000'), EXCEPT convert standalone digits '1'->'ek' and '2'->'do' when Whisper transcribed spoken Hindi words (e.g., 'kar 2'->'kar do', '1 aawaaz'->'ek aawaaz', '2 minute'->'do minute').\n\n"
        f"Input: {_json.dumps(indexed_in, ensure_ascii=False)}"
    )
    payload = _json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }).encode("utf-8")
    models = _get_active_gemini_models(api_key)
    for attempt in range(3):
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            req = _urllib_request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            try:
                with _urllib_request.urlopen(req, timeout=30) as resp:
                    data = _json.loads(resp.read().decode("utf-8"))
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = _json.loads(raw_text)
                if isinstance(parsed, dict) and len(parsed) >= len(tokens) * 0.8:
                    return [
                        str(parsed.get(str(i), _fallback_devanagari_to_hinglish(tok)))
                        for i, tok in enumerate(tokens)
                    ]
            except Exception as exc:
                logger.warning(f"Gemini Hinglish ({model}, attempt {attempt + 1}) error: {exc}")
        _time.sleep(1.5 * (attempt + 1))
    return None

def normalize_hinglish_text(text: str) -> str:
    if not text or not any("\u0900" <= ch <= "\u097F" for ch in text):
        return text
    words = text.split(" ")
    res = _gemini_hinglish_batch(words)
    if res:
        return " ".join(w for w in res if w != "").strip()
    return " ".join(_fallback_devanagari_to_hinglish(w) for w in words)

def _gemini_hinglish_tokens(tokens: List[str]) -> Optional[List[str]]:
    if not tokens:
        return None
    out: List[str] = []
    batch_size = 250
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        res = _gemini_hinglish_batch(chunk)
        if res is None:
            return None
        out.extend(res)
    return out

def _normalize_words_to_hinglish(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    raw_texts = [str(w.get("text", "")) for w in words]
    if not any("\u0900" <= ch <= "\u097F" for t in raw_texts for ch in t):
        return words

    cleaned_texts = _gemini_hinglish_tokens(raw_texts)
    if cleaned_texts is None:
        cleaned_texts = [
            " ".join(_fallback_devanagari_to_hinglish(tok) for tok in t.split(" "))
            for t in raw_texts
        ]

    normalized = []
    for w, new_txt in zip(words, cleaned_texts):
        item = dict(w)
        item["text"] = new_txt
        normalized.append(item)
    return normalized


def get_scaled_font_size(base_font_size: int, video_width: int) -> int:
    """Scale caption font size by output width while preserving user choices.

    Template defaults remain readable on 1080-wide vertical clips, while the
    full 12-72 UI range produces a meaningful, monotonic size change.
    """
    scaled_size = round(base_font_size * (video_width / 560.0))
    return max(26, min(132, scaled_size))


def get_subtitle_max_width(video_width: int) -> int:
    """Return max subtitle text width with horizontal safe margins."""
    horizontal_padding = max(40, int(video_width * 0.06))
    return max(200, video_width - (horizontal_padding * 2))


def caption_text_measurer(font_family: Optional[str], font_px: int):
    """Return ``measure(text) -> px`` for text rendered by libass at ``font_px``.

    Uses the font's own advance widths when the font file is available, and a
    deliberately wide per-character estimate otherwise.
    """
    font_path = (
        find_font_path(font_family, allow_all_user_fonts=True) if font_family else None
    )
    metrics = get_font_advance_metrics(font_path) if font_path else None
    if metrics is None:
        return lambda text: len(text) * font_px * 0.62
    return lambda text: metrics.text_width(text, font_px)


def split_caption_chunk(
    widths: List[float], space_width: float, max_width: float
) -> List[Tuple[int, int]]:
    """Split one caption chunk into ``(start, end)`` runs that fit ``max_width``.

    A chunk that fits stays whole. Otherwise it is cut where the wider part is
    narrowest, and each part again, so "5,000 MILLIAMP-HOUR RECHARGEABLE
    BATTERY" becomes two balanced lines instead of one that leaves the frame.
    A single word wider than the line stays alone; the caller scales it down.
    """

    def width(start: int, end: int) -> float:
        return sum(widths[start:end]) + space_width * max(0, end - start - 1)

    def split(start: int, end: int) -> List[Tuple[int, int]]:
        if end - start <= 1 or width(start, end) <= max_width:
            return [(start, end)]
        cut = min(
            range(start + 1, end),
            key=lambda index: (max(width(start, index), width(index, end)), -index),
        )
        return split(start, cut) + split(cut, end)

    return split(0, len(widths)) if widths else []


def get_safe_vertical_position(
    video_height: int, text_height: int, position_y: float
) -> int:
    """Return subtitle y position clamped inside a top/bottom safe area."""
    min_top_padding = max(40, int(video_height * 0.05))
    min_bottom_padding = max(120, int(video_height * 0.10))

    desired_y = int(video_height * position_y - text_height // 2)
    max_y = video_height - min_bottom_padding - text_height
    return max(min_top_padding, min(desired_y, max_y))


# Spoken captions moved off burned-in source captions stay below this height,
# so they do not land on the speaker's face or under the hook title.
MIN_MOVED_CAPTION_CENTER = 0.45


def caption_center_clear_of_band(
    center_y: int, text_height: int, band: Tuple[float, float], video_height: int
) -> int:
    """Move a caption centre so its line does not overlap ``band``.

    Returns ``center_y`` unchanged when there is no overlap. Otherwise the
    caption goes just above the band, or just below it when there is no room
    above, keeping the bottom safe area clear.
    """
    gap = max(12, int(video_height * 0.015))
    half = text_height // 2
    band_top, band_bottom = int(band[0] * video_height), int(band[1] * video_height)
    if center_y + half + gap <= band_top or center_y - half - gap >= band_bottom:
        return center_y

    above = band_top - gap - half
    if above >= video_height * MIN_MOVED_CAPTION_CENTER:
        return above
    below = band_bottom + gap + half
    bottom_limit = video_height - max(120, int(video_height * 0.10)) - half
    if below <= bottom_limit:
        return below
    return max(above, int(video_height * MIN_MOVED_CAPTION_CENTER))


def emoji_rendering_supported() -> bool:
    """Whether this environment's libass renders COLOUR emojis (cached, one-shot).

    Caption emojis are only injected when this returns True, so we never burn
    ugly ".notdef" tofu boxes if the runtime's libass/FreeType can't rasterise
    the bundled colour-emoji font. The captions still get keyword emphasis either
    way. The probe burns a single emoji and checks the frame for saturated colour.
    """
    global _EMOJI_SUPPORT_CACHE
    if _EMOJI_SUPPORT_CACHE is not None:
        return _EMOJI_SUPPORT_CACHE

    result = False
    try:
        with tempfile.TemporaryDirectory(prefix="supoclip_emojiprobe_") as probe_dir:
            root = Path(probe_dir)
            ass = root / "probe.ass"
            frame = root / "probe.png"
            ass.write_text(
                "[Script Info]\n"
                "ScriptType: v4.00+\nPlayResX: 120\nPlayResY: 120\n\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, "
                "BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, Encoding\n"
                f"Style: D,{EMOJI_FONT_NAME},90,&H00FFFFFF,&H00000000,&H00000000,0,1,0,0,5,1\n\n"
                "[Events]\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
                "Effect, Text\n"
                "Dialogue: 0,0:00:00.00,0:00:01.00,D,,0,0,0,,"
                "{\\pos(60,60)}\U0001F525\n",
                encoding="utf-8",
            )
            fonts = FONTS_DIR if FONTS_DIR.exists() else None
            fragment = subtitles_filter_fragment(ass, fonts)
            command = [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=120x120:d=1",
                "-vf", fragment,
                "-frames:v", "1",
                str(frame),
            ]
            if run_ffmpeg_command(command, timeout=60).returncode == 0 and frame.exists():
                image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError("probe frame unreadable")
                arr = image.astype(np.int16)
                spread = arr.max(axis=2) - arr.min(axis=2)  # 0 for grey/tofu
                result = int((spread > 40).sum()) > 30
    except Exception as exc:
        logger.info("Emoji support probe failed (%s); disabling caption emojis", exc)
        result = False

    _EMOJI_SUPPORT_CACHE = result
    logger.info("Caption colour-emoji rendering supported: %s", result)
    return result


def ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - (hours * 3600) - (minutes * 60)
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def hex_to_ass_color(
    value: Optional[str], fallback: str = "#FFFFFF", include_alpha: bool = True
) -> str:
    value = (value or fallback).strip()
    if value.startswith("#"):
        value = value[1:]
    alpha = 0
    if len(value) == 8:
        css_alpha = int(value[6:8], 16)
        alpha = 255 - css_alpha
        value = value[:6]
    if len(value) != 6:
        value = fallback.lstrip("#")
        if len(value) == 8:
            css_alpha = int(value[6:8], 16)
            alpha = 255 - css_alpha
            value = value[:6]
    red, green, blue = value[0:2], value[2:4], value[4:6]
    alpha_part = f"{alpha:02X}" if include_alpha else "00"
    return f"&H{alpha_part}{blue}{green}{red}&"


def escape_ass_text(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def ass_font_name(font_family: Optional[str]) -> str:
    if not font_family:
        return "Arial"
    font_path = find_font_path(font_family, allow_all_user_fonts=True)
    if font_path:
        return get_font_family_name(Path(font_path)) or Path(font_path).stem
    return font_family or "Arial"


def ass_fonts_dir(font_family: Optional[str]) -> Optional[Path]:
    if not font_family:
        return FONTS_DIR if FONTS_DIR.exists() else None
    font_path = find_font_path(font_family, allow_all_user_fonts=True)
    if font_path:
        return font_path.parent
    return FONTS_DIR if FONTS_DIR.exists() else None


# Bundled font used when the chosen one lacks glyphs for the clip's text. Its
# width is close to THEBOLDFONT's, so hook-title line wrapping still fits.
GLYPH_FALLBACK_FONT = "TikTokSans-Bold"
# These draw lowercase letters as capitals; their fallback is uppercased so the
# clip keeps the same all-caps look.
CAPS_ONLY_FONTS = frozenset({"THEBOLDFONT"})


def ensure_glyph_coverage(
    font_family: str, template: Dict[str, Any], texts: Iterable[str]
) -> Tuple[str, Dict[str, Any]]:
    """Swap to GLYPH_FALLBACK_FONT when ``font_family`` cannot draw ``texts``.

    libass silently renders missing glyphs from another font, so the free
    THEBOLDFONT (no accented letters) printed "ACTúA" with a lowercase ú taken
    from a system font. One covering font for the whole clip looks consistent.
    """
    font_path = find_font_path(font_family, allow_all_user_fonts=True)
    fallback_path = find_font_path(GLYPH_FALLBACK_FONT)
    # ass_fonts_dir() points libass at the original font's folder only.
    if not font_path or not fallback_path or font_path.parent != fallback_path.parent:
        return font_family, template
    covered = get_font_codepoints(font_path)
    fallback_covered = get_font_codepoints(fallback_path)
    if not covered or not fallback_covered:
        return font_family, template

    missing = {
        ch for text in texts for ch in text if ch.isalpha() and ord(ch) not in covered
    }
    if not missing or any(ord(ch) not in fallback_covered for ch in missing):
        return font_family, template

    logger.info(
        "Font %s has no glyphs for %s; rendering captions with %s",
        font_family,
        "".join(sorted(missing)),
        GLYPH_FALLBACK_FONT,
    )
    if font_path.stem in CAPS_ONLY_FONTS:
        template = {**template, "uppercase": True}
    return GLYPH_FALLBACK_FONT, template


def _title_width(text: str) -> int:
    """Width in average Latin characters: a Han, kana or Hangul character is about two."""
    return sum(2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)


def _title_lines(title: str, max_chars: int) -> List[str]:
    """One or two lines. Text written without spaces breaks between characters."""
    words = title.split()
    if len(words) != 1 or _title_width(title) <= max_chars or _title_width(title) == len(title):
        return _balance_title_lines(words, max_chars)
    middle = min(
        range(1, len(title)),
        key=lambda i: max(_title_width(title[:i]), _title_width(title[i:])),
    )
    return [title[:middle], title[middle:]]


def _balance_title_lines(words: List[str], max_chars: int) -> List[str]:
    """Split title words into one line, or two lines balanced around the middle."""
    text = " ".join(words)
    if len(text) <= max_chars or len(words) < 2:
        return [text]
    best_lines = [text]
    best_longest = len(text)
    for i in range(1, len(words)):
        first = " ".join(words[:i])
        second = " ".join(words[i:])
        longest = max(len(first), len(second))
        if longest < best_longest:
            best_longest = longest
            best_lines = [first, second]
    return best_lines


# How long a recap's point stays on screen, and the least worth showing.
POINT_LABEL_SECONDS = 3.0
POINT_LABEL_MIN_SECONDS = 1.2


def build_point_label_ass(
    labels: List[Dict[str, Any]],
    template: Dict[str, Any],
    video_width: int,
    video_height: int,
    output_duration: float,
    font_name: str,
    caption_font_px: int,
    position_y: Optional[float] = None,
    hook_end: float = 0.0,
) -> Tuple[str, List[str]]:
    """Text naming each point of a recap, on a dark backing, for about 3 s as the point starts.

    It sits where the hook title sits, the place the layouts keep clear of the
    captions and faces, so a label that would meet the title waits for it to go.
    ``labels`` are {"text", "start"} on the clip timeline, in play order.
    """
    primary = hex_to_ass_color(template.get("font_color"), "#FFFFFF")
    base_px = min(64, max(34, int(round(caption_font_px * 0.8))))
    usable_width = video_width - 2 * max(48, int(video_width * HOOK_TITLE_SIDE_MARGIN_FRAC))
    margin_v = max(48, int(video_height * HOOK_TITLE_TOP_MARGIN_FRAC))
    backing_px = max(6, base_px // 4)

    style_line = (
        f"Style: Point,{font_name},{base_px},{primary},&H000000FF,&H59000000,&H59000000,"
        f"1,0,0,0,100,100,0,0,3,{backing_px},0,8,60,60,{margin_v},1"
    )
    events: List[str] = []
    starts = [max(0.0, float(label["start"])) for label in labels]
    for position, label in enumerate(labels):
        raw = " ".join(str(label.get("text") or "").split())
        if not raw:
            continue
        text_value = raw.upper() if template.get("uppercase") else raw
        start = max(starts[position], hook_end)
        end = min(
            start + POINT_LABEL_SECONDS,
            output_duration,
            starts[position + 1] - 0.05 if position + 1 < len(labels) else output_duration,
        )
        if end - start < POINT_LABEL_MIN_SECONDS:
            continue
        max_chars = max(10, int(usable_width / (base_px * 0.52)))
        lines = _title_lines(text_value, max_chars)
        longest = max(_title_width(line) for line in lines)
        size = f"\\fs{max(24, int(usable_width / (longest * 0.52)))}" if longest > max_chars else ""
        placement = f"\\an2\\pos({video_width // 2},{round(video_height * position_y)})" if position_y is not None else ""
        body = "\\N".join(escape_ass_text(line) for line in lines)
        events.append(
            f"Dialogue: 1,{ass_timestamp(start)},{ass_timestamp(end)},Point,,0,0,0,,"
            f"{{\\fad(120,160){placement}{size}}}{body}"
        )
    return style_line, events


def build_hook_title_ass(
    hook_title: str,
    template: Dict[str, Any],
    video_width: int,
    video_height: int,
    output_duration: float,
    font_name: str,
    caption_font_px: int,
    position_y: Optional[float] = None,
    editor_style: Optional[Dict[str, Any]] = None,
    center_y: Optional[float] = None,
) -> Tuple[str, List[str]]:
    """Build the (style_line, dialogue_events) for a burned-in hook title.

    ``center_y`` centres the title on that output fraction instead (the seam of
    a stacked interview two-shot); ``position_y`` anchors its bottom edge.

    The title sits in the top safe area (Alignment 8), styled off the caption
    template so it reads as part of the same design system: same font, an
    outline/backing for contrast, power words and numbers in the template's
    highlight colour, and a quick fade+pop entrance.
    """
    uppercase = bool(template.get("uppercase"))
    title_text = hook_title.upper() if uppercase else hook_title

    primary = hex_to_ass_color(template.get("font_color"), "#FFFFFF")
    highlight = hex_to_ass_color(
        template.get("emphasis_color") or template.get("highlight_color"), "#FFE000"
    )
    outline = hex_to_ass_color(template.get("stroke_color") or "#000000", "#000000")
    back_color = hex_to_ass_color(template.get("background_color"), "#00000080")

    # Larger than the captions: the headline is what a scrolling viewer reads
    # before the spoken line. Long titles wrap to two lines, and a line that
    # still does not fit (a long compound word, or two long lines) shrinks
    # below the preferred size so it is not clipped at the frame edge.
    base_px = min(96, max(caption_font_px + 8, int(round(caption_font_px * 1.35))))
    if editor_style is not None:
        base_px = int(editor_style["base_px"])
    usable_width = video_width - 2 * max(48, int(video_width * HOOK_TITLE_SIDE_MARGIN_FRAC))
    max_chars = max(10, int(usable_width / (base_px * 0.52)))
    lines = _title_lines(title_text, max_chars)
    longest = max(_title_width(line) for line in lines)
    hook_px = base_px
    if longest > max_chars:
        fitted = int(usable_width / (longest * 0.52))
        hook_px = min(base_px, max(1, fitted))
        if editor_style is not None:
            hook_px = max(30, hook_px)
    original_px = hook_px
    if editor_style is not None:
        hook_px *= float(editor_style.get("scale", 1))

    base_stroke = int(template.get("stroke_width", 3) or 0)
    has_outline = template.get("stroke_color") is not None and base_stroke > 0
    border_style = 3 if (not has_outline and template.get("background_color")) else 1
    outline_px = (
        max(base_stroke, round(hook_px * base_stroke / 26)) if has_outline else 0
    )
    if border_style == 3:
        outline_px = max(4, hook_px // 6)  # backing-box padding
    elif outline_px == 0:
        outline_px = max(2, hook_px // 16)  # always keep contrast on video
    shadow_px = max(2, hook_px // 20) if template.get("shadow") else 0
    margin_v = max(48, int(video_height * HOOK_TITLE_TOP_MARGIN_FRAC))

    style_line = (
        f"Style: Hook,{font_name},{hook_px},{primary},&H000000FF,{outline},{back_color},"
        f"1,0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},8,60,60,{margin_v},1"
    )

    # Accent power words / numbers in the template highlight colour.
    rendered_lines: List[str] = []
    for line in lines:
        spans: List[str] = []
        for word in line.split():
            token = normalize_token(word)
            accented = bool(token) and (token in POWER_WORDS or any(c.isdigit() for c in token))
            color = highlight if accented else primary
            spans.append(f"{{\\c{color}}}{escape_ass_text(word)}")
        rendered_lines.append(" ".join(spans))
    text = "\\N".join(rendered_lines)

    start = 0.12
    end = min(HOOK_TITLE_SECONDS, max(HOOK_TITLE_MIN_SECONDS, output_duration - 0.25))
    if output_duration <= HOOK_TITLE_MIN_SECONDS:
        start, end = 0.0, max(0.5, output_duration)
    if editor_style is not None and "start" in editor_style:
        start = max(0.0, min(float(editor_style["start"]), max(0.0, output_duration - .04)))
        end = max(start + min(.04, output_duration), min(float(editor_style["end"]), output_duration))
    span = max(0.001, end - start)
    fade_in, fade_out = min(.16, span / 3), min(.24, span / 3)
    entrance = f"\\fad({round(fade_in * 1000)},{round(fade_out * 1000)})"
    if editor_style is not None:
        x = video_width * (0.5 + float(editor_style.get("x", 0)))
        y = margin_v + original_px * 1.2 * len(lines) / 2 + video_height * float(editor_style.get("y", 0))
        entrance += f"\\an5\\pos({round(x)},{round(y)})"
    elif center_y is not None:
        entrance += f"\\an5\\pos({video_width // 2},{round(video_height * center_y)})"
    elif position_y is not None:
        entrance += f"\\an2\\pos({video_width // 2},{round(video_height * position_y)})"
    if template.get("word_pop", True):
        entrance += f"\\fscx90\\fscy90\\t(0,{round(fade_in * 1000)},\\fscx100\\fscy100)"
    events = [
        f"Dialogue: 1,{ass_timestamp(start)},{ass_timestamp(end)},Hook,,0,0,0,,"
        f"{{{entrance}}}{text}"
    ]
    return style_line, events


# A planned clip that jumps this far in the source (or backwards) starts a
# new passage: a recap point, a trailer beat, the far side of a skipped tangent.
PASSAGE_JUMP_SECONDS = 2.0


def _passage_breaks(
    transcript_data: Dict[str, Any], keep_ranges: List[Tuple[float, float]]
) -> List[int]:
    """Word indices (in get_words_for_keep_ranges order) that open a new passage."""
    ranges = normalize_source_ranges(keep_ranges)
    breaks: List[int] = []
    count = 0
    for index, (start, end) in enumerate(ranges):
        if index and count:
            previous_start, previous_end = ranges[index - 1]
            if start < previous_start or start - previous_end > PASSAGE_JUMP_SECONDS:
                breaks.append(count)
        count += len(get_absolute_words_in_range(transcript_data, start, end))
    return breaks


def _chunk_bounds(word_count: int, chunk_size: int, breaks: List[int]):
    """Caption lines of ``chunk_size`` words that never straddle a passage break.

    A line showing the next beat's words before the cut would give the edit away.
    """
    start = 0
    for limit in [*sorted(set(breaks)), word_count]:
        while start < min(limit, word_count):
            stop = min(limit, word_count, start + chunk_size)
            yield start, stop
            start = stop


def build_assemblyai_ass_subtitles(
    video_path: Path,
    clip_start: float,
    clip_end: float,
    video_width: int,
    video_height: int,
    output_ass_path: Path,
    font_family: Optional[str] = None,
    font_size: Optional[int] = None,
    font_color: Optional[str] = None,
    caption_template: str = "default",
    keep_ranges: Optional[List[Tuple[float, float]]] = None,
    caption_cues: Optional[List[Dict[str, Any]]] = None,
    hook_title: Optional[str] = None,
    include_captions: bool = True,
    caption_words: Optional[List[Dict[str, Any]]] = None,
    position_y_override: Optional[float] = None,
    highlight_words: Optional[List[str]] = None,
    template_override: Optional[Dict[str, Any]] = None,
    font_px_override: Optional[int] = None,
    center_y_override: Optional[int] = None,
    emphasis_indices: Optional[Iterable[int]] = None,
    wrap_lines: bool = False,
    center_x_override: Optional[int] = None,
    hook_editor_style: Optional[Dict[str, Any]] = None,
    hook_center_y: Optional[float] = None,
    caption_placements: Optional[List[Optional[Dict[str, Any]]]] = None,
    avoid_band: Optional[Tuple[float, float]] = None,
    caption_layout_report: Optional[Dict[str, Any]] = None,
    output_offsets: Optional[List[float]] = None,
    point_labels: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Generate animated word-synced ASS subtitles from cached AssemblyAI words.

    Renders OpusClip-style captions: a per-word active highlight that pops, an
    accent colour on emphasised power/keyword words, contextual emojis, a thick
    scaled outline + drop shadow, and an optional pill behind the active word.
    When ``hook_title`` is set, an AI-written headline is burned into the top
    safe area while the hook plays out (it renders even when word-synced
    captions are unavailable or disabled via ``include_captions``).

    The clip editor holds final style values itself: ``template_override``
    replaces the named template, ``font_px_override`` skips width scaling,
    ``center_y_override`` places the caption centre without the safe-area
    clamp, ``emphasis_indices`` replaces automatic emphasis with exactly those
    words, and ``wrap_lines`` lets libass wrap lines wider than the frame.
    ``avoid_band`` is a (top, bottom) height fraction holding captions burned
    into the source; the spoken captions move clear of it. ``output_offsets``
    are a workflow clip's explicit range starts on the clip timeline (planned
    junction fades); without them the renderer's default crossfades apply.
    ``point_labels`` are a recap's on-screen points (``build_point_label_ass``).
    """
    transcript_data = load_cached_transcript_data(video_path)

    _auto_niche = False
    if template_override is None and (not caption_template or caption_template == "default"):
        _auto_niche = True
        _probe_words = list(caption_words or [])
        if not _probe_words and transcript_data and transcript_data.get("words"):
            _probe_words = get_words_in_range(transcript_data, clip_start, clip_end)
        _sample = (
            (hook_title or "") + " " + " ".join(str(w.get("text", "")) for w in _probe_words[:80])
        ).lower()
        _is_podcast_convo = any(p in _sample for p in ("podcast", "interview", "you know", "i mean", "honestly", "my dad", "my mom", "growing up", "when i was", "people think", "the truth is", "said", "told me", "called up", "we were"))
        if not _is_podcast_convo and sum(1 for k in ("drone", "missile", "warship", "radar", "fighter jet", "hypersonic", "semiconductor", "chip", "robot", "warhead", "geopolitics") if k in _sample) >= 2:
            caption_template = "defense_tech"
        elif not _is_podcast_convo and sum(1 for k in ("marvel", "wanda", "doctor doom", "mcu", "movie", "film", "character", "batman", "star wars", "anime", "lore", "villain") if k in _sample) >= 2:
            caption_template = "pop_culture"
        elif not _is_podcast_convo and sum(1 for k in ("revenue", "startup", "valuation", "market cap", "invest", "stock", "profit", "founder", "economy", "ebitda") if k in _sample) >= 2:
            caption_template = "finance"
        else:
            caption_template = "podcast"

    template = template_override or get_template(caption_template)
    if _auto_niche and (not font_family or font_family == "THEBOLDFONT"):
        effective_font_family = template["font_family"]
    else:
        effective_font_family = font_family or template["font_family"]
    effective_font_size = int(font_size) if font_size else int(template["font_size"])
    effective_font_color = font_color or template["font_color"]
    animation = template.get("animation", "karaoke")

    relevant_words: List[Dict[str, Any]] = list(caption_words or [])
    passage_breaks: List[int] = []
    if (
        include_captions
        and not relevant_words
        and transcript_data
        and transcript_data.get("words")
    ):
        if keep_ranges:
            relevant_words = get_words_for_keep_ranges(transcript_data, keep_ranges, output_offsets)
            if output_offsets is not None:
                passage_breaks = _passage_breaks(transcript_data, keep_ranges)
        else:
            relevant_words = get_words_in_range(transcript_data, clip_start, clip_end)
    if relevant_words:
        relevant_words = _normalize_words_to_hinglish(relevant_words)

    if not relevant_words and not hook_title and not point_labels:
        logger.warning("No words or hook title available for ASS subtitles")
        return False

    effective_font_family, template = ensure_glyph_coverage(
        effective_font_family,
        template,
        [hook_title or ""]
        + [str(label.get("text", "")) for label in point_labels or []]
        + [str(word.get("text", "")) for word in relevant_words],
    )

    # --- styling knobs (new template fields, all optional) ---
    uppercase = bool(template.get("uppercase"))
    # Only inject emojis when the runtime can actually render them in colour.
    enable_emoji = bool(template.get("emoji", True)) and emoji_rendering_supported()
    word_pop = bool(template.get("word_pop", True))
    word_box = bool(template.get("word_box"))
    glow = bool(template.get("glow"))
    has_outline = template.get("stroke_color") is not None
    # Emphasis colouring only makes sense when something distinguishes words.
    enable_emphasis = (
        emphasis_indices is not None or animation != "none" or bool(highlight_words)
    )

    primary = hex_to_ass_color(effective_font_color)
    highlight = hex_to_ass_color(template.get("highlight_color"), "#FFE000")
    emphasis_color = hex_to_ass_color(
        template.get("emphasis_color") or template.get("highlight_color"), "#FFE000"
    )
    outline = hex_to_ass_color(template.get("stroke_color") or "#000000", "#000000")
    back_color = hex_to_ass_color(template.get("background_color"), "#00000080")
    box_color = hex_to_ass_color(
        template.get("word_box_color") or template.get("highlight_color"), "#00BF49"
    )

    font_px = font_px_override or get_scaled_font_size(effective_font_size, video_width)
    base_stroke = int(template.get("stroke_width", 3) or 0)
    # Scale the outline with the font so big captions keep a chunky, readable edge.
    outline_px = (
        max(base_stroke, round(font_px * base_stroke / 26))
        if (has_outline and base_stroke)
        else 0
    )
    shadow_px = max(2, font_px // 20) if template.get("shadow") else 0
    box_bord = max(outline_px + 2, font_px // 5)
    pos_y = (
        float(position_y_override)
        if position_y_override is not None
        else float(template.get("position_y", 0.80))
    )
    est_text_height = int(font_px * 1.5)
    y_pos = (
        int(center_y_override)
        if center_y_override is not None
        else get_safe_vertical_position(video_height, est_text_height, pos_y)
    )
    if avoid_band is not None and center_y_override is None:
        y_pos = caption_center_clear_of_band(y_pos, est_text_height, avoid_band, video_height)
    if caption_layout_report is not None:
        caption_layout_report["caption_y"] = y_pos / video_height
    font_name = ass_font_name(effective_font_family)
    border_style = (
        3
        if template.get("background") and template.get("background_color")
        else 1
    )
    # libass fills BorderStyle 3 boxes with the outline colour and pads them by
    # the outline width, so an outline-less template would get no box at all.
    style_outline, style_bord = outline, outline_px
    if border_style == 3:
        style_outline, style_bord = back_color, max(outline_px, font_px // 6)

    hook_style_block = ""
    hook_events: List[str] = []
    if keep_ranges and output_offsets:
        last_start, last_end = normalize_source_ranges(keep_ranges)[-1]
        output_duration = max(0.0, float(output_offsets[-1]) + last_end - last_start)
    elif keep_ranges:
        output_duration = rendered_ranges_duration(keep_ranges)
    else:
        output_duration = max(0.0, clip_end - clip_start)
    if hook_title:
        hook_style_line, hook_events = build_hook_title_ass(
            hook_title,
            template,
            video_width,
            video_height,
            output_duration,
            font_name,
            font_px,
            # An upper-third caption seam belongs to a reaction stack. Keep
            # the headline below the source subject, off the reactor's face.
            position_y=0.94 if position_y_override is not None and position_y_override < .4 else None,
            editor_style=hook_editor_style,
            center_y=hook_center_y,
        )
        hook_style_block = f"{hook_style_line}\n"
    if point_labels:
        point_style_line, point_events = build_point_label_ass(
            point_labels,
            template,
            video_width,
            video_height,
            output_duration,
            font_name,
            font_px,
            position_y=0.94 if position_y_override is not None and position_y_override < .4 else None,
            hook_end=min(HOOK_TITLE_SECONDS, output_duration) + 0.1 if hook_title else 0.0,
        )
        hook_style_block += f"{point_style_line}\n"
        hook_events = hook_events + point_events

    # Contextual emoji + emphasis annotations over the whole clip word list.
    emoji_by_idx, emphasis_idx = annotate_caption_words(
        relevant_words,
        caption_cues,
        enable_emoji=enable_emoji,
        enable_emphasis=enable_emphasis and emphasis_indices is None,
    )
    if emphasis_indices is not None:
        emphasis_idx = set(emphasis_indices)
    requested_highlights = {
        normalize_token(word)
        for word in (highlight_words or [])
        if normalize_token(word)
    }
    emphasis_idx.update(
        index
        for index, word in enumerate(relevant_words)
        if normalize_token(str(word.get("text", ""))) in requested_highlights
    )

    max_words = max(1, int(template.get("max_words_per_line", 4) or 4))
    chunk_size = max_words

    # Word-count chunks can be far wider than the frame ("5,000 MILLIAMP-HOUR
    # RECHARGEABLE BATTERY"). Measure each chunk as libass will draw it, split
    # the ones that overflow the side margins, and shrink a single word that
    # still does not fit. The editor lets libass wrap instead (``wrap_lines``).
    measure = caption_text_measurer(effective_font_family, font_px)
    space_width = measure(" ")
    edge_px = max(style_bord, box_bord if word_box else 0) + shadow_px
    peak_scale = {"pop": 1.06, "bounce": 1.12}.get(animation, 1.0)
    available_width = (get_subtitle_max_width(video_width) - 2 * edge_px) / peak_scale
    emoji_width = space_width + font_px * 1.2

    def display_width(index: int, word: Dict[str, Any]) -> float:
        text = str(word.get("text", ""))
        width = measure(text.upper() if uppercase else text)
        return width + (emoji_width if emoji_by_idx.get(index) else 0.0)

    word_widths = [display_width(index, word) for index, word in enumerate(relevant_words)]
    chunk_spans: List[Tuple[int, int, float]] = []
    for chunk_start, chunk_stop in _chunk_bounds(len(relevant_words), chunk_size, passage_breaks):
        if wrap_lines:
            chunk_spans.append((chunk_start, chunk_stop, 1.0))
            continue
        widths = word_widths[chunk_start:chunk_stop]
        for start, end in split_caption_chunk(widths, space_width, available_width):
            line_width = sum(widths[start:end]) + space_width * (end - start - 1)
            scale = min(1.0, available_width / line_width) if line_width > 0 else 1.0
            chunk_spans.append((chunk_start + start, chunk_start + end, scale))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: {0 if wrap_lines else 2}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_px},{primary},&H000000FF,{style_outline},{back_color},1,0,0,0,100,100,0,0,{border_style},{style_bord},{shadow_px},5,60,60,60,1
{hook_style_block}
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    x_pos = video_width // 2 if center_x_override is None else center_x_override
    def scaled(percent: int, scale: float) -> int:
        return max(1, round(percent * scale))

    def line_prefix(scale: float) -> str:
        tags = f"\\pos({x_pos},{y_pos})" + ("\\blur4" if glow else "")
        if scale < 1.0:
            tags += f"\\fscx{scaled(100, scale)}\\fscy{scaled(100, scale)}"
        return f"{{{tags}}}"

    # Every word span re-declares the caption font, so an emoji's \fn override
    # can never leak into the following word.
    font_tag = f"\\fn{font_name}"
    _hero_fam = template.get("hero_font_family")
    hero_font_name = ass_font_name(_hero_fam) if _hero_fam else font_name
    hero_font_tag = f"\\fn{hero_font_name}"
    hero_italic_tag = "\\i1" if template.get("hero_italic") else "\\i0"
    hero_scale = int(template.get("hero_scale") or 100)

    def render_text(global_idx: int, word: Dict[str, Any]) -> str:
        text = str(word.get("text", ""))
        if uppercase:
            text = text.upper()
        disp = escape_ass_text(text)
        emoji = emoji_by_idx.get(global_idx)
        if emoji:
            # Force the colour-emoji font for the glyph; the next word's span
            # re-declares the caption font, so no explicit restore is needed.
            disp = f"{disp} {{\\fn{EMOJI_FONT_NAME}}}{emoji}"
        return disp

    def active_span(global_idx: int, disp: str) -> str:
        is_hero = bool(enable_emphasis and global_idx in emphasis_idx)
        if is_hero and _hero_fam:
            tags = f"{hero_font_tag}{hero_italic_tag}\\fscx{hero_scale}\\fscy{hero_scale}\\c{emphasis_color}"
        else:
            tags = f"{font_tag}\\i0\\fscx100\\fscy100\\c{highlight}"
        if word_box:
            tags += f"\\3c{box_color}\\bord{box_bord}\\shad0"
        return f"{{{tags}}}{disp}"

    def idle_span(global_idx: int, disp: str) -> str:
        is_hero = bool(enable_emphasis and global_idx in emphasis_idx)
        color = emphasis_color if is_hero else primary
        if is_hero and _hero_fam:
            tags = f"{hero_font_tag}{hero_italic_tag}\\fscx{hero_scale}\\fscy{hero_scale}\\c{color}"
        else:
            tags = f"{font_tag}\\i0\\fscx100\\fscy100\\c{color}"
        if word_box:
            tags += f"\\3c{outline}\\bord{outline_px}\\shad{shadow_px}"
        return f"{{{tags}}}{disp}"

    # Subtle one-shot entrance for the whole line (uniform scale, centred), shown
    # only as the first word of a chunk appears — gives a pop without any
    # per-word reflow/vibration.
    def line_entrance(scale: float) -> str:
        if not word_pop:
            return ""
        small, full = scaled(92, scale), scaled(100, scale)
        return f"\\fscx{small}\\fscy{small}\\t(0,140,\\fscx{full}\\fscy{full})"

    events: List[str] = []
    original_geometry = (outline_px, shadow_px, box_bord)
    for chunk_start, chunk_stop, chunk_scale in chunk_spans:
        chunk = relevant_words[chunk_start:chunk_stop]
        indices = list(range(chunk_start, chunk_stop))
        chunk_end = float(chunk[-1]["end"])
        prefix = line_prefix(chunk_scale)
        entrance_tags = line_entrance(chunk_scale)
        outline_px, shadow_px, box_bord = original_geometry
        placement = (caption_placements[chunk_start // chunk_size]
                     if caption_placements and chunk_start // chunk_size < len(caption_placements) else None)
        if placement is not None:
            px = placement["font_px"]
            outline_px = max(base_stroke, round(px * base_stroke / 26)) if has_outline else 0
            shadow_px = max(2, px // 20) if template.get("shadow") else 0
            box_bord = max(outline_px + 2, px // 5)
            border = max(outline_px, px // 6) if border_style == 3 else outline_px
            prefix = f"{{\\pos({placement['x']},{placement['y']})\\fs{px}\\bord{border}\\shad{shadow_px}" + ("\\blur4" if glow else "") + "}"

        if animation == "karaoke":
            for local_i, word in enumerate(chunk):
                start = float(word["start"])
                end = (
                    float(chunk[local_i + 1]["start"])
                    if local_i + 1 < len(chunk)
                    else chunk_end
                )
                if end <= start:
                    end = start + 0.05
                parts = []
                for local_j, other in enumerate(chunk):
                    gj = indices[local_j]
                    disp = render_text(gj, other)
                    parts.append(active_span(gj, disp) if local_j == local_i else idle_span(gj, disp))
                line = " ".join(parts)
                # Entrance only on the first word's event so it plays once, not
                # once per word.
                entrance = f"{{{entrance_tags}}}" if (entrance_tags and local_i == 0) else ""
                events.append(
                    f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Default,,0,0,0,,{prefix}{entrance}{line}"
                )
        else:
            start = float(chunk[0]["start"])
            end = chunk_end
            if end <= start:
                end = start + 0.05
            spans = []
            for local_j, word in enumerate(chunk):
                gj = indices[local_j]
                disp = render_text(gj, word)
                is_hero = bool(enable_emphasis and gj in emphasis_idx)
                color = emphasis_color if is_hero else primary
                if is_hero and _hero_fam:
                    spans.append(f"{{{hero_font_tag}{hero_italic_tag}\\fscx{hero_scale}\\fscy{hero_scale}\\c{color}}}{disp}")
                else:
                    spans.append(f"{{{font_tag}\\i0\\fscx100\\fscy100\\c{color}}}{disp}")
            chunk_text = " ".join(spans)

            effect = ""
            # (from %, peak %, ms to peak, ms to settle) of the scale animation
            scale_steps = {"pop": (88, 106, 130, 250), "bounce": (70, 112, 120, 240)}
            if animation == "fade":
                effect = "{\\fad(120,120)}"
            elif animation in scale_steps:
                low, peak, rise, settle = scale_steps[animation]
                low, peak, full = (scaled(p, chunk_scale) for p in (low, peak, 100))
                effect = (
                    f"{{\\fscx{low}\\fscy{low}\\t(0,{rise},\\fscx{peak}\\fscy{peak})"
                    f"\\t({rise},{settle},\\fscx{full}\\fscy{full})}}"
                )
            events.append(
                f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Default,,0,0,0,,{prefix}{effect}{chunk_text}"
            )

    all_events = hook_events + events
    output_ass_path.write_text(header + "\n".join(all_events) + "\n", encoding="utf-8")
    logger.info(
        "Wrote ASS subtitles: %s (%d events%s)",
        output_ass_path,
        len(all_events),
        ", hook title" if hook_events else "",
    )
    return True
