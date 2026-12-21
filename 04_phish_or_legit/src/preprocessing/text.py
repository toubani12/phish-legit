"""Shared, deterministic text processing used by EVERY source, EVERY model and the app.

Two levels:
  clean_text(raw)        data-level repair, stored in the canonical `text` column. Removes encoding / OCR
                         artefacts that are NOT content (HTML entities such as "&lt;#&gt;" - the NUS/UCI
                         placeholder for a masked number, found only in ham -, Unicode compatibility forms,
                         control characters such
                         as the leading TAB found in 19.6 % of Mendeley smishing rows but 0 % of ham rows,
                         typographic quotes, the U+FFFD replacement character, repeated whitespace).
  normalize(text, ...)   model-level normalisation: lower-casing and controlled replacement of URLs, e-mail
                         addresses, phone numbers and (optionally) other numbers by special tokens.
  tokenize(text)         regex tokenizer shared by the TF-IDF branch and the sequence branch.

Nothing here is *learned*: there is no state, so applying it to the whole corpus cannot leak information.
Stop words are NOT removed (negations such as "not", "don't", "never" are kept) and there is no stemming.
"""
import html
import re
import unicodedata

# ---------------------------------------------------------------- data-level cleaning
_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'",
           "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
           "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2026": "...", "\u00a0": " ", "\ufffd": " "}
_QUOTE_RE = re.compile("|".join(map(re.escape, _QUOTES)))
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]")
_WS_RE = re.compile(r"\s+")


def clean_text(raw) -> str:
    """NFKC + ASCII quotes/dashes + control characters -> space + collapse whitespace + strip."""
    if raw is None or (isinstance(raw, float) and raw != raw):   # None or NaN
        return ""
    s = html.unescape(str(raw))                       # "&lt;#&gt;", "&amp;" (UCI/NUS export artefacts)
    s = s.replace("<#>", " <num> ")                   # NUS corpus placeholder for a masked number
    s = unicodedata.normalize("NFKC", s)
    s = _QUOTE_RE.sub(lambda m: _QUOTES[m.group()], s)
    s = _CTRL_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


# ---------------------------------------------------------------- model-level normalisation
_TLDS = ("com|net|org|info|biz|co|io|me|ly|tk|ml|ga|cf|gq|xyz|top|club|online|site|live|app|link|click|"
         "shop|store|vip|win|icu|cc|ws|to|us|uk|in|ng|ru|cn|de|fr|es|it|nl|eu|ca|au|ph|sg|my|pk|bd|"
         "mobi|tv|gov|edu|ai|pro|work|life|support|help|services|page|digital|world|today|fun|best")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I)
URL_RE = re.compile(
    r"(?:https?://|hxxps?://|www\.)\S+"                                   # explicit scheme or www.
    rf"|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:{_TLDS})\b(?:/\S*)?",   # bare domain with a known TLD
    re.I)
PHONE_RE = re.compile(r"(?<![\w<])\+?\(?\d(?:[\s().-]{0,2}\d){6,}(?![\d>])")  # >= 7 digits, separators allowed
NUM_RE = re.compile(r"(?<![^\W_])\d+(?:[.,]\d+)*")  # numbers NOT glued after a letter/digit ("bl0cked" kept)

URL_TOKEN, EMAIL_TOKEN, PHONE_TOKEN, NUM_TOKEN = "<url>", "<email>", "<phone>", "<num>"
SPECIAL_TOKENS = (URL_TOKEN, EMAIL_TOKEN, PHONE_TOKEN, NUM_TOKEN)

DEFAULT_NORM = {"lower": True, "mask_url": True, "mask_email": True, "mask_phone": True, "mask_num": True}


def normalize(text: str, lower: bool = True, mask_url: bool = True, mask_email: bool = True,
              mask_phone: bool = True, mask_num: bool = True) -> str:
    """Order matters: e-mail before URL (an e-mail contains a domain), URL before phone/number."""
    s = clean_text(text)
    if mask_email:
        s = EMAIL_RE.sub(f" {EMAIL_TOKEN} ", s)
    if mask_url:
        s = URL_RE.sub(f" {URL_TOKEN} ", s)
    if mask_phone:
        s = PHONE_RE.sub(f" {PHONE_TOKEN} ", s)
    if lower:
        s = s.lower()
    if mask_num:
        s = NUM_RE.sub(f" {NUM_TOKEN} ", s)
    return _WS_RE.sub(" ", s).strip()


def default_normalize(text: str) -> str:
    """Module-level function (picklable) used inside saved scikit-learn pipelines."""
    return normalize(text, **DEFAULT_NORM)


# ---------------------------------------------------------------- tokenizer
# special tokens | alphanumeric words containing >= 1 letter ("acc0unt", "paypa1" stay whole) with an optional
# apostrophe part (keeps "don't", "won't")
# | digit runs (only when numbers are not masked) | any single non-space symbol (! ? £ $ % ...)
TOKEN_RE = re.compile(r"<(?:url|email|phone|num|secret)>|[^\W_]*[^\W\d_][^\W_]*(?:'[^\W_]+)?|\d+|[^\w\s]")


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(text)


def has_url(text: str) -> bool:
    return bool(URL_RE.search(clean_text(text)))


def has_phone(text: str) -> bool:
    s = EMAIL_RE.sub(" ", URL_RE.sub(" ", clean_text(text)))
    return bool(PHONE_RE.search(s))


# ---------------------------------------------------------------- anonymisation (applied when data are stored)
PASSWORD_RE = re.compile(r"(password|passcode|passwd|pwd|\bpin)\s*[:=]\s*\S+", re.I)   # may be glued to a word
USERNAME_RE = re.compile(r"\b(username|user ?name|login)\s*[:=]\s*\S+", re.I)


def mask_pii(text: str) -> str:
    """clean_text + e-mail and phone numbers -> special tokens + 'password: xxx' -> 'password: <secret>'.
    URL spans are protected so that digits inside a link are not mistaken for a phone number.
    Applied to EVERY source when the canonical files are written (privacy), so it cannot act as a
    source-specific artefact (the bug of the legacy build, where only UCI rows had '<phone>')."""
    s = clean_text(text)
    s = EMAIL_RE.sub(EMAIL_TOKEN, s)
    out, last = [], 0
    for m in URL_RE.finditer(s):
        out.append(PHONE_RE.sub(PHONE_TOKEN, s[last:m.start()]))
        out.append(m.group())
        last = m.end()
    out.append(PHONE_RE.sub(PHONE_TOKEN, s[last:]))
    s = "".join(out)
    for rx in (PASSWORD_RE, USERNAME_RE):
        s = rx.sub(lambda m: f"{m.group(1)}: <secret>", s)
    return _WS_RE.sub(" ", s).strip()
