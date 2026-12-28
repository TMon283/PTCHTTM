"""Vietnamese product review preprocessing module (shared by training and inference).

Pipeline order (designed to avoid Training-Serving Skew and token corruption):
1. HTML unescape + strip HTML tags, URLs, phone numbers
2. Unicode NFC + lowercase
3. Map emoticons and positive/negative emojis to semantic tokens (emo_tích_cực / emo_tiêu_cực)
4. Normalize old/new Vietnamese tone placement (hòa -> hoà, thủy -> thuỷ)
5. Safe character elongation squeeze: collapses >=3 repeated ASCII chars and trailing
   unaccented repeats after accented vowels (quáaaa -> quá, điiii -> đi), while
   preserving valid double letters (oppo, tgdd, good, shopee, full, ssd, app)
6. Unambiguous teencode normalization (avoiding ambiguous words like 'hông', 'đk')
7. Clause-boundary-preserving word segmentation via underthesea (keeps punctuation
   boundaries before tokenizing so words do not merge across clauses)
8. Optional stopword filtering (for NMF / EDA only; preserves negations & intensifiers)
"""
from __future__ import annotations

import html
import re
import unicodedata

# Unambiguous Vietnamese e-commerce teencode dictionary.
# Deliberately excludes valid words / ambiguous abbreviations (e.g., "hông", "đk", "a", "e")
# that would corrupt domain terms like "bên hông", "đk trời sáng", "5v 2a", "dòng a".
TEENCODE: dict[str, str] = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "khong": "không",
    "hong": "không",
    "hok": "không",
    "hem": "không",
    "kg": "không",
    "kô": "không",
    "k0": "không",
    "khg": "không",
    "ns": "nói",
    "dc": "được",
    "đc": "được",
    "sp": "sản phẩm",
    "shop": "cửa hàng",
    "sop": "cửa hàng",
    "ship": "giao hàng",
    "shiper": "người giao hàng",
    "shipper": "người giao hàng",
    "j": "gì",
    "vs": "với",
    "ok": "ổn",
    "oke": "ổn",
    "okie": "ổn",
    "okela": "ổn",
    "oki": "ổn",
    "okay": "ổn",
    "bt": "bình thường",
    "bth": "bình thường",
    "nt": "nhắn tin",
    "mn": "mọi người",
    "mng": "mọi người",
    "trc": "trước",
    "rùi": "rồi",
    "ròi": "rồi",
    "lun": "luôn",
    "nhìu": "nhiều",
    "nhiu": "nhiều",
    "wa": "quá",
    "qa": "quá",
    "qá": "quá",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "thank": "cảm ơn",
    "thx": "cảm ơn",
    "đt": "điện thoại",
    "dt": "điện thoại",
    "dth": "điện thoại",
    "dthoai": "điện thoại",
    "cam": "camera",
    "mik": "mình",
    "mk": "mình",
    "mjk": "mình",
    "bn": "bạn",
    "ae": "anh em",
    "fb": "facebook",
    "zl": "zalo",
    "yt": "youtube",
    "wf": "wifi",
    "wiffi": "wifi",
    "sd": "sử dụng",
    "sdung": "sử dụng",
    "đag": "đang",
    "dag": "đang",
    "ntn": "như thế nào",
    "cx": "cũng",
    "cg": "cũng",
    "ms": "mới",
    "hàg": "hàng",
    "hag": "hàng",
    "nv": "nhân viên",
    "tgdđ": "thế giới di động",
    "tgdd": "thế giới di động",
    "fai": "phải",
    "fải": "phải",
    "auth": "chính hãng",
    "authentic": "chính hãng",
    "sz": "kích cỡ",
    "size": "kích cỡ",
    "good": "tốt",
    "nice": "đẹp",
    "bad": "tệ",
    "fake": "giả",
    "trog": "trong",
    "bin": "pin",
}

# Stopwords for topic modeling (NMF) & EDA only — preserves negation and polarity words.
VI_STOPWORDS: set[str] = {
    "và", "là", "thì", "có", "của", "cho", "mình", "tôi", "em", "anh", "chị", "bạn",
    "này", "kia", "đó", "đây", "được", "với", "cũng", "nên", "mà", "đã", "lại", "còn",
    "thấy", "nhưng", "tuy", "vì", "do", "khi", "lúc", "nếu", "để", "từ", "về", "ở",
    "trong", "ngoài", "trên", "dưới", "theo", "như", "vậy", "thế", "sao", "nào", "gì",
    "cái", "con", "chiếc", "bộ", "một", "hai", "ba", "các", "những", "mọi", "cả",
    "rồi", "luôn", "nha", "nhé", "ạ", "ơi", "à", "ừ", "uh", "ha", "hả", "chứ", "đâu",
    "mấy", "vẫn", "đang", "sẽ", "phải", "cần", "biết", "nói", "làm", "đi", "ra", "vào",
    "lên", "xuống", "qua", "tới", "đến", "hay", "hoặc", "rất", "quá", "lắm", "hơi",
    "khá", "cực", "nói_chung", "mọi_người", "sử_dụng", "dùng", "mua", "máy", "sản_phẩm",
    "điện_thoại", "cửa_hàng",
}

_POS_EMO_RAW = "😍😘🥰😊☺️😁😀😃😄😆👍👌💯❤️♥️💕💖🌟⭐✨🎉😉🙂🤩🥳😻"
_NEG_EMO_RAW = "😡😠🤬😤😞😔😢😭😩😫👎💔😒🙁☹️😑😐😕🤮🤢🥴"
POS_EMO: set[str] = set(_POS_EMO_RAW) - {"\ufe0f"}
NEG_EMO: set[str] = set(_NEG_EMO_RAW) - {"\ufe0f"}

EMOTICONS: dict[str, str] = {
    ":))": " emo_tích_cực ",
    ":)": " emo_tích_cực ",
    ":d": " emo_tích_cực ",
    "^^": " emo_tích_cực ",
    "<3": " emo_tích_cực ",
    ":((": " emo_tiêu_cực ",
    ":(": " emo_tiêu_cực ",
    "-_-": " emo_tiêu_cực ",
    "._.": " emo_tiêu_cực ",
}

# Standardize old vs new Vietnamese tone placement to one canonical form
TONE: dict[str, str] = {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PHONE_RE = re.compile(r"\b(?:\+84|0)\d{9,10}\b")
CLAUSE_SPLIT_RE = re.compile(r"[.,!?;:\n\r()\[\]{}]+")
NON_WORD_RE = re.compile(r"[^\w\s_]")
TRIPLE_CHAR_RE = re.compile(r"([a-zđ])\1{2,}")


def _base_char(c: str) -> str:
    return unicodedata.normalize("NFD", c)[0]


def squeeze(text: str) -> str:
    """Collapse elongated letters without damaging valid double-letter words.

    Examples:
        "quáaaa" -> "quá", "điiii" -> "đi", "tốttt" -> "tốt"
        "oppo" -> "oppo", "tgdd" -> "tgdd", "good" -> "good", "shopee" -> "shopee"
    """
    # 1. Remove trailing unaccented copies immediately after an accented vowel (e.g., "quáaaa" -> "quá")
    out: list[str] = []
    for c in text:
        if (
            out
            and c.isalpha()
            and len(unicodedata.normalize("NFD", c)) == 1
            and len(unicodedata.normalize("NFD", out[-1])) > 1
            and _base_char(c) == _base_char(out[-1])
        ):
            continue
        out.append(c)
    step1 = "".join(out)
    # 2. Collapse 3+ identical lowercase letters down to 1 (keeps 2-letter pairs like pp, dd, oo, ee)
    return TRIPLE_CHAR_RE.sub(r"\1", step1)


def _clean_common(text: str) -> str:
    """Common HTML/URL/emoji/tone/elongation cleanup before punctuation handling."""
    t = html.unescape(str(text))
    t = HTML_TAG_RE.sub(" ", t)
    t = unicodedata.normalize("NFC", t).lower()
    t = URL_RE.sub(" ", t)
    t = PHONE_RE.sub(" ", t)
    for k, v in EMOTICONS.items():
        t = t.replace(k, v)
    t = "".join(
        " emo_tích_cực " if c in POS_EMO else " emo_tiêu_cực " if c in NEG_EMO else c
        for c in t
    )
    for k, v in TONE.items():
        t = t.replace(k, v)
    t = squeeze(t)
    return t


def _normalize_clause(clause: str) -> str:
    t = NON_WORD_RE.sub(" ", clause)
    words = [TEENCODE.get(w, w) for w in t.split()]
    return " ".join(words)


def normalize(text: str, remove_stopwords: bool = False) -> str:
    """Clean and normalize a Vietnamese review string (without word segmentation)."""
    t = _clean_common(text)
    t = _normalize_clause(t)
    if remove_stopwords:
        t = " ".join(w for w in t.split() if w not in VI_STOPWORDS)
    return t


def segment(text: str) -> str:
    """Segment an already-normalized Vietnamese string using underthesea."""
    from underthesea import word_tokenize

    s = str(text).strip()
    if not s:
        return ""
    return word_tokenize(s, format="text")


def preprocess(text: str, use_segment: bool = True, remove_stopwords: bool = False) -> str:
    """Single canonical preprocessing entrypoint shared by training and API inference.

    When `use_segment=True`, splits on clause punctuation BEFORE calling underthesea
    so adjacent words across commas/periods never merge into invalid compound tokens.
    """
    cleaned = _clean_common(text)
    if not use_segment:
        res = _normalize_clause(cleaned)
    else:
        from underthesea import word_tokenize

        parts: list[str] = []
        for raw_clause in CLAUSE_SPLIT_RE.split(cleaned):
            norm_clause = _normalize_clause(raw_clause)
            if norm_clause:
                parts.append(word_tokenize(norm_clause, format="text"))
        res = " ".join(parts)

    if remove_stopwords and res:
        res = " ".join(w for w in res.split() if w not in VI_STOPWORDS)
    return res


if __name__ == "__main__":
    sample = "<p>Sp oppo mua ở TGDD dùng rất mượt, pin trâu, loa đặt bên hông nhưng giao hàng chậm quáaaa 😡 xem www.abc.vn</p>"
    print("NORM:", preprocess(sample, use_segment=False))
    print("SEG :", preprocess(sample, use_segment=True))
