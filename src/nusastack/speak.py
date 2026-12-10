"""Stage 0c Indonesian Neural TTS & Deterministic Normalizer backed by NusaSpeak (SpeechT5 ONNX)."""

from __future__ import annotations

import base64
import io
import json
import re
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .registry import MODEL_SPECS, make_ort_session, resolve_model_dir

SPEAK_SAMPLE_RATE = 16_000
SPEAK_N_MELS = 80
SPEAK_REDUCTION_FACTOR = 2

_ONES = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
    "sepuluh",
    "sebelas",
)

_SCALES = (
    (1_000_000_000_000, "triliun", False),
    (1_000_000_000, "miliar", False),
    (1_000_000, "juta", False),
    (1_000, "ribu", True),
)

_MONTHS: dict[int, str] = {
    1: "januari",
    2: "februari",
    3: "maret",
    4: "april",
    5: "mei",
    6: "juni",
    7: "juli",
    8: "agustus",
    9: "september",
    10: "oktober",
    11: "november",
    12: "desember",
}

_MONTH_NAMES_RE = (
    r"Januari|Februari|Maret|April|Mei|Juni|Juli|Agustus|"
    r"September|Oktober|November|Desember|Nopember"
)

_LETTER_NAMES: dict[str, str] = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "ef",
    "G": "ge", "H": "ha", "I": "i", "J": "je", "K": "ka", "L": "el",
    "M": "em", "N": "en", "O": "o", "P": "pe", "Q": "ki", "R": "er",
    "S": "es", "T": "te", "U": "u", "V": "ve", "W": "we", "X": "eks",
    "Y": "ye", "Z": "zet",
}

_SPELLED_ACRONYMS: tuple[str, ...] = (
    "BPJS", "NPWP", "UMKM", "SNBT", "CPNS", "SKRD", "SKCK", "STNK", "BPKB",
    "UTBK", "PDAM", "BUMN", "BUMD", "BMKG", "BNPB", "BPOM", "PPPK", "KTP",
    "NIK", "PPN", "PPh", "PPH", "OJK", "NIB", "SPT", "ASN", "PLN", "BBM",
    "LPG", "OTP", "COD", "ATM", "KPR", "KUR", "DKI", "DIY", "SDM", "SDA",
    "KPK", "DPR", "MPR", "BKN", "KPU", "KRL", "MRT", "LRT", "PBB", "PKB",
    "SHM", "HGB", "IMB", "PBG", "SIUP", "PTN", "PTS", "KIP", "PKH", "BLT",
    "BOS", "PDF", "SOP", "SKU", "KPI", "CEO", "CFO", "CTO", "PT", "CV",
    "UD", "KK", "RT", "RW", "HR", "IT",
)

_PHONETIC_REPLACEMENTS: dict[str, str] = {
    "QRIS": "kris",
    "WIB": "waktu indonesia barat",
    "WITA": "waktu indonesia tengah",
    "WIT": "waktu indonesia timur",
    "BI-FAST": "be i fast",
    "P3K": "pe tiga ka",
    "PPh 21": "pe pe ha dua puluh satu",
    "PPh 23": "pe pe ha dua puluh tiga",
    "PPh 25": "pe pe ha dua puluh lima",
    "COVID-19": "kovid sembilan belas",
}

_ROMAN_CONTEXT_WORDS = (
    "bab", "pasal", "ayat", "bagian", "paragraf", "lampiran", "kelas",
    "semester", "triwulan", "tahap", "gelombang", "tingkat", "golongan",
    "jilid", "buku", "edisi", "seri", "revisi", "versi", "abad", "sila",
    "halaman", "nomor", "poin", "butir", "periode", "sesi", "fase",
    "level", "kategori", "zona", "seksi", "subbab", "komisi", "divisi",
    "angkatan", "sultan", "presiden", "perang dunia",
)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_ROMAN_STRICT_RE = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")

_CURRENCY_SCALE_MULTIPLIER: dict[str, str] = {
    "rb": "ribu", "ribu": "ribu", "jt": "juta", "juta": "juta",
    "m": "miliar", "miliar": "miliar", "milyar": "miliar",
    "t": "triliun", "triliun": "triliun",
}

_UNIT_MAP: dict[str, str] = {
    "kg": "kilogram", "km": "kilometer", "cm": "sentimeter", "mm": "milimeter",
    "mg": "miligram", "ml": "mililiter", "gr": "gram", "gb": "gigabita",
    "mb": "megabita", "kb": "kilobita", "tb": "terabita",
    "kbps": "kilobit per detik", "mbps": "megabit per detik",
}

_ABBREV_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\ba\.n\.(?=\s|$)", re.IGNORECASE), "atas nama"),
    (re.compile(r"\bs\.d\.(?=\s|$)", re.IGNORECASE), "sampai dengan"),
    (re.compile(r"\bdkk\.(?=\s|$|[),;])", re.IGNORECASE), "dan kawan kawan"),
    (re.compile(r"\bdll\.(?=\s|$|[),;])", re.IGNORECASE), "dan lain lain"),
    (re.compile(r"\bdsb\.(?=\s|$|[),;])", re.IGNORECASE), "dan sebagainya"),
    (re.compile(r"\bJl\.\s*", re.IGNORECASE), "Jalan "),
    (re.compile(r"\bKec\.\s*", re.IGNORECASE), "Kecamatan "),
    (re.compile(r"\bKab\.\s*", re.IGNORECASE), "Kabupaten "),
    (re.compile(r"\bProv\.\s*", re.IGNORECASE), "Provinsi "),
    (re.compile(r"\bTgl\.\s*", re.IGNORECASE), "Tanggal "),
    (re.compile(r"\bNo\.\s*(?=\d)", re.IGNORECASE), "Nomor "),
)

OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "wanita_standar",
    "nova": "cs_ramah",
    "shimmer": "wanita_standar",
    "onyx": "pria_standar",
    "echo": "narator_edukasi",
    "fable": "narator_edukasi",
}


def integer_to_indonesian(n: int) -> str:
    """Convert an integer (< 1 quadrillion) into standard spoken Indonesian words."""
    if n < 0:
        return f"minus {integer_to_indonesian(-n)}"
    if n < 12:
        return _ONES[n]
    if n < 20:
        return f"{_ONES[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = f"{_ONES[tens]} puluh"
        return f"{base} {_ONES[rem]}" if rem else base
    if n < 200:
        rem = n - 100
        return f"seratus {integer_to_indonesian(rem)}" if rem else "seratus"
    if n < 1_000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ONES[hundreds]} ratus"
        return f"{base} {integer_to_indonesian(rem)}" if rem else base

    for divisor, label, allow_se in _SCALES:
        if n >= divisor:
            lead, rem = divmod(n, divisor)
            prefix = f"se{label}" if (allow_se and lead == 1) else f"{integer_to_indonesian(lead)} {label}"
            return f"{prefix} {integer_to_indonesian(rem)}" if rem else prefix

    raise ValueError(f"Integer out of supported Indonesian range: {n}")


def digits_to_indonesian(digits: str) -> str:
    """Read a sequence of numeric digits one-by-one in Indonesian."""
    return " ".join(_ONES[int(ch)] for ch in digits if ch.isdigit())


def decimal_frac_to_indonesian(frac_str: str) -> str:
    """Expand fractional digits after a decimal comma for Indonesian speech."""
    cleaned = re.sub(r"\D", "", frac_str)
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return _ONES[int(cleaned)]
    if len(cleaned) == 2 and not cleaned.startswith("0"):
        return integer_to_indonesian(int(cleaned))
    return digits_to_indonesian(cleaned)


def parse_indonesian_number(raw: str) -> tuple[int, str | None]:
    """Parse an Indonesian-formatted number (`1.250.000,50`) into `(int_part, frac_str)`."""
    s = raw.strip()
    if "," in s:
        int_raw, frac_raw = s.split(",", 1)
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        int_raw, frac_raw = s, None
    elif "." in s and s.count(".") == 1:
        left, right = s.split(".", 1)
        if len(right) == 3 and len(left) <= 3:
            int_raw, frac_raw = s, None
        else:
            int_raw, frac_raw = left, right
    else:
        int_raw, frac_raw = s, None

    int_digits = re.sub(r"\.", "", int_raw)
    return (int(int_digits) if int_digits else 0), frac_raw


def number_string_to_indonesian(raw: str) -> str:
    """Expand an integer or decimal Indonesian number string to spoken words."""
    int_val, frac_raw = parse_indonesian_number(raw)
    base = integer_to_indonesian(int_val)
    if frac_raw is not None and re.search(r"\d", frac_raw):
        frac_words = decimal_frac_to_indonesian(frac_raw)
        if frac_words:
            return f"{base} koma {frac_words}"
    return base


def roman_to_int(roman: str) -> int | None:
    """Convert an uppercase Roman numeral string to integer."""
    s = roman.strip().upper()
    if not s or not _ROMAN_STRICT_RE.fullmatch(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 3999 else None


def spell_acronym(token: str) -> str:
    """Spell an uppercase acronym letter-by-letter in Indonesian."""
    return " ".join(_LETTER_NAMES[ch] for ch in token.upper() if ch in _LETTER_NAMES)


@dataclass(frozen=True)
class NormalizerConfig:
    """Configuration options for `IndonesianTTSNormalizer`."""

    lowercase_output: bool = False
    strip_unsupported_chars: bool = True


class IndonesianTTSNormalizer:
    """Deterministic zero-dependency Indonesian text normalizer for SpeechT5 TTS."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()
        self._acronym_map: dict[str, str] = {acr: spell_acronym(acr) for acr in _SPELLED_ACRONYMS}
        sorted_acrs = sorted(self._acronym_map.keys(), key=len, reverse=True)
        self._spelled_acronym_re = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted_acrs) + r")\b")
        self._currency_re = re.compile(
            r"(?P<prefix>Rp\.?|IDR)\s*(?P<num>\d{1,3}(?:\.\d{3})+|\d+)(?:,(?P<frac>\d+|-))?"
            r"(?:\s*(?P<scale>ribu|rb|juta|jt|miliar|milyar|triliun)\b)?",
            re.IGNORECASE,
        )
        self._usd_re = re.compile(
            r"(?:(?:\$|USD)\s*)(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?"
            r"(?:\s*(?P<scale>ribu|juta|miliar|triliun|million|billion))?",
            re.IGNORECASE,
        )
        self._date_dmy_re = re.compile(r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{4})\b")
        self._date_ymd_re = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b")
        self._date_text_re = re.compile(
            rf"\b(?P<d>\d{{1,2}})\s+(?P<month>{_MONTH_NAMES_RE})\s+(?P<y>\d{{4}})\b",
            re.IGNORECASE,
        )
        self._time_tz_re = re.compile(
            r"\b(?P<h>[01]?\d|2[0-3])[.:](?P<m>[0-5]\d)(?:[.:](?P<s>[0-5]\d))?\s*(?P<tz>WIB|WITA|WIT)\b",
            re.IGNORECASE,
        )
        self._time_cue_re = re.compile(
            r"\b(?P<cue>pukul|jam)\s+(?P<h>[01]?\d|2[0-3])[.:](?P<m>[0-5]\d)\b",
            re.IGNORECASE,
        )
        self._time_colon_re = re.compile(r"\b(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d))?\b")
        self._phone_intl_re = re.compile(r"(?<!\w)\+62[\s-]?(?:\d[\s-]?){7,13}\d\b")
        self._phone_local_re = re.compile(
            r"(?<!\d)(?:\(0\d{2,3}\)\s*\d[\d\s-]{4,10}\d|0\d{2,3}(?:[-\s]\d{3,4}){2,3}|0\d{2,3}-\d{6,8}|08\d{7,11})\b"
        )
        self._hotline_re = re.compile(r"\b(1500|140)[-\s]?(\d{2,4})\b")
        self._percent_re = re.compile(r"(?P<num>\d+(?:\.\d{3})*(?:,\d+)?|\d+(?:\.\d+)?)\s*%")
        self._pasal_ayat_re = re.compile(
            r"\b(?P<label>Pasal|Ayat|Huruf|Butir|Poin)\s+(?P<num>\d+)"
            r"(?:\s+(?P<sublabel>ayat|butir|poin)\s*\((?P<subnum>\d+)\))?",
            re.IGNORECASE,
        )
        self._standalone_ayat_paren_re = re.compile(
            r"\b(?P<sublabel>ayat|pasal|poin|butir)\s*\((?P<num>\d+)\)",
            re.IGNORECASE,
        )
        ctx_joined = "|".join(sorted(_ROMAN_CONTEXT_WORDS, key=len, reverse=True))
        self._roman_context_re = re.compile(rf"\b(?P<ctx>{ctx_joined})\s+(?P<roman>[IVXLCDM]+)\b", re.IGNORECASE)
        self._roman_ordinal_re = re.compile(r"\bke-(?P<roman>[IVXLCDM]+)\b", re.IGNORECASE)
        self._num_ordinal_re = re.compile(r"\bke-(?P<num>\d+)\b", re.IGNORECASE)
        self._qris_re = re.compile(r"\bqris\b", re.IGNORECASE)
        self._tz_re = re.compile(r"\b(WIB|WITA|WIT)\b")
        self._unit_re = re.compile(
            r"\b(?P<num>\d+(?:\.\d{3})*(?:,\d+)?)\s*(?P<unit>kbps|mbps|kg|km|cm|mm|mg|ml|gr|gb|mb|kb|tb)\b",
            re.IGNORECASE,
        )
        self._range_re = re.compile(r"\b(?P<a>\d{1,4})-(?P<b>\d{1,4})\b")
        self._general_num_re = re.compile(
            r"(?<!\w)(?P<neg>-)?(?P<num>\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)(?!\w)"
        )

    def _expand_currency(self, m: re.Match[str]) -> str:
        num_raw = m.group("num")
        frac_raw = None if m.group("frac") == "-" else m.group("frac")
        scale_raw = (m.group("scale") or "").lower()
        full_num = f"{num_raw},{frac_raw}" if frac_raw else num_raw
        if scale_raw in _CURRENCY_SCALE_MULTIPLIER:
            return f"{number_string_to_indonesian(full_num)} {_CURRENCY_SCALE_MULTIPLIER[scale_raw]} rupiah"
        int_val = int(re.sub(r"\.", "", num_raw))
        base = integer_to_indonesian(int_val)
        if frac_raw is not None and not set(frac_raw) <= {"0"}:
            return f"{base} koma {decimal_frac_to_indonesian(frac_raw)} rupiah"
        return f"{base} rupiah"

    def _expand_usd(self, m: re.Match[str]) -> str:
        num_clean = re.sub(r",", "", m.group("num"))
        frac_raw = m.group("frac")
        scale_raw = (m.group("scale") or "").lower()
        base = integer_to_indonesian(int(num_clean))
        if frac_raw and not set(frac_raw) <= {"0"}:
            base = f"{base} koma {decimal_frac_to_indonesian(frac_raw)}"
        scale_map = {"ribu": "ribu", "juta": "juta", "million": "juta", "miliar": "miliar", "billion": "miliar", "triliun": "triliun"}
        if scale_raw in scale_map:
            return f"{base} {scale_map[scale_raw]} dolar amerika serikat"
        return f"{base} dolar amerika serikat"

    @staticmethod
    def _expand_date_parts(day: int, month: int, year: int) -> str | None:
        if not (1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 2999):
            return None
        return f"{integer_to_indonesian(day)} {_MONTHS[month]} {integer_to_indonesian(year)}"

    def _expand_dmy(self, m: re.Match[str]) -> str:
        return self._expand_date_parts(int(m.group("d")), int(m.group("m")), int(m.group("y"))) or m.group(0)

    def _expand_ymd(self, m: re.Match[str]) -> str:
        return self._expand_date_parts(int(m.group("d")), int(m.group("m")), int(m.group("y"))) or m.group(0)

    @staticmethod
    def _expand_date_text(m: re.Match[str]) -> str:
        month_name = m.group("month").lower()
        if month_name == "nopember":
            month_name = "november"
        return f"{integer_to_indonesian(int(m.group('d')))} {month_name} {integer_to_indonesian(int(m.group('y')))}"

    @staticmethod
    def _expand_hm(h_str: str, m_str: str, s_str: str | None = None) -> str:
        h_word = integer_to_indonesian(int(h_str))
        minute = int(m_str)
        if minute == 0:
            m_part = "nol nol"
        elif m_str.startswith("0"):
            m_part = f"nol {integer_to_indonesian(minute)}"
        else:
            m_part = integer_to_indonesian(minute)
        out = f"{h_word} {m_part}"
        if s_str is not None:
            sec = int(s_str)
            s_part = f"nol {integer_to_indonesian(sec)}" if (s_str.startswith("0") and sec > 0) else integer_to_indonesian(sec)
            out = f"{out} {s_part}"
        return out

    def _expand_time_tz(self, m: re.Match[str]) -> str:
        hm = self._expand_hm(m.group("h"), m.group("m"), m.group("s"))
        return f"{hm} {_PHONETIC_REPLACEMENTS[m.group('tz').upper()]}"

    def _expand_time_cue(self, m: re.Match[str]) -> str:
        return f"{m.group('cue')} {self._expand_hm(m.group('h'), m.group('m'))}"

    def _expand_time_colon(self, m: re.Match[str]) -> str:
        return self._expand_hm(m.group("h"), m.group("m"), m.group("s"))

    @staticmethod
    def _expand_phone_intl(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return f"plus {digits_to_indonesian(digits)}"

    @staticmethod
    def _expand_phone_local(m: re.Match[str]) -> str:
        return digits_to_indonesian(re.sub(r"\D", "", m.group(0)))

    @staticmethod
    def _expand_percent(m: re.Match[str]) -> str:
        raw = m.group("num")
        if "," not in raw and "." in raw and not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
            raw = raw.replace(".", ",")
        return f"{number_string_to_indonesian(raw)} persen"

    @staticmethod
    def _expand_pasal_ayat(m: re.Match[str]) -> str:
        head = f"{m.group('label')} {integer_to_indonesian(int(m.group('num')))}"
        if m.group("subnum") is not None:
            return f"{head} {m.group('sublabel')} {integer_to_indonesian(int(m.group('subnum')))}"
        return head

    @staticmethod
    def _expand_roman_context(m: re.Match[str]) -> str:
        val = roman_to_int(m.group("roman"))
        return f"{m.group('ctx')} {integer_to_indonesian(val)}" if val is not None else m.group(0)

    @staticmethod
    def _expand_roman_ordinal(m: re.Match[str]) -> str:
        val = roman_to_int(m.group("roman"))
        return f"ke{integer_to_indonesian(val)}" if val is not None else m.group(0)

    @staticmethod
    def _expand_num_ordinal(m: re.Match[str]) -> str:
        return f"ke{integer_to_indonesian(int(m.group('num')))}"

    @staticmethod
    def _expand_unit(m: re.Match[str]) -> str:
        return f"{number_string_to_indonesian(m.group('num'))} {_UNIT_MAP[m.group('unit').lower()]}"

    @staticmethod
    def _expand_general_num(m: re.Match[str]) -> str:
        words = number_string_to_indonesian(m.group("num"))
        return f"minus {words}" if m.group("neg") else words

    def normalize(self, text: str) -> str:
        """Normalize Indonesian text into SpeechT5-ready spoken text."""
        if not text:
            return ""
        s = unicodedata.normalize("NFKC", text)
        s = (
            s.replace("\u2018", "'").replace("\u2019", "'")
            .replace("\u201c", '"').replace("\u201d", '"')
            .replace("\u2013", "-").replace("\u2014", "-")
            .replace("\u00a0", " ")
        )
        for pat, repl in _ABBREV_RULES:
            s = pat.sub(repl, s)

        s = self._currency_re.sub(self._expand_currency, s)
        s = self._usd_re.sub(self._expand_usd, s)
        s = self._date_dmy_re.sub(self._expand_dmy, s)
        s = self._date_ymd_re.sub(self._expand_ymd, s)
        s = self._date_text_re.sub(self._expand_date_text, s)
        s = self._time_tz_re.sub(self._expand_time_tz, s)
        s = self._time_cue_re.sub(self._expand_time_cue, s)
        s = self._time_colon_re.sub(self._expand_time_colon, s)
        s = self._phone_intl_re.sub(self._expand_phone_intl, s)
        s = self._phone_local_re.sub(self._expand_phone_local, s)
        s = self._hotline_re.sub(lambda m: digits_to_indonesian(m.group(1) + m.group(2)), s)
        s = self._percent_re.sub(self._expand_percent, s)

        s = self._pasal_ayat_re.sub(self._expand_pasal_ayat, s)
        s = self._standalone_ayat_paren_re.sub(
            lambda m: f"{m.group('sublabel')} {integer_to_indonesian(int(m.group('num')))}", s
        )
        s = self._roman_context_re.sub(self._expand_roman_context, s)
        s = self._roman_ordinal_re.sub(self._expand_roman_ordinal, s)
        s = self._num_ordinal_re.sub(self._expand_num_ordinal, s)

        s = re.sub(r"\bBI-FAST\b", _PHONETIC_REPLACEMENTS["BI-FAST"], s, flags=re.IGNORECASE)
        s = re.sub(r"\bCOVID-19\b", _PHONETIC_REPLACEMENTS["COVID-19"], s, flags=re.IGNORECASE)
        s = re.sub(r"\bP3K\b", _PHONETIC_REPLACEMENTS["P3K"], s, flags=re.IGNORECASE)
        s = re.sub(r"\bPPh\s+(21|23|25)\b", lambda m: _PHONETIC_REPLACEMENTS[f"PPh {m.group(1)}"], s, flags=re.IGNORECASE)
        s = self._qris_re.sub("kris", s)
        s = self._tz_re.sub(lambda m: _PHONETIC_REPLACEMENTS[m.group(1).upper()], s)
        s = self._spelled_acronym_re.sub(lambda m: self._acronym_map.get(m.group(1), spell_acronym(m.group(1))), s)

        s = self._unit_re.sub(self._expand_unit, s)
        s = self._range_re.sub(
            lambda m: f"{integer_to_indonesian(int(m.group('a')))} sampai {integer_to_indonesian(int(m.group('b')))}", s
        )
        s = self._general_num_re.sub(self._expand_general_num, s)
        s = re.sub(r"\s*&\s*", " dan ", s)
        s = re.sub(r"\s*/\s*", " atau ", s)
        s = re.sub(r"°\s*[Cc]\b", " derajat celsius", s)
        s = re.sub(r"°", " derajat ", s)

        if self.config.strip_unsupported_chars:
            s = re.sub(r"[^A-Za-z0-9\s,.\-?!';:]", " ", s)
        s = re.sub(r"\s+([,.;?!:])", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s.lower() if self.config.lowercase_output else s


_DEFAULT_NORMALIZER = IndonesianTTSNormalizer()


def normalize_for_tts(text: str, *, lowercase: bool = False) -> str:
    """Normalize Indonesian text into SpeechT5-ready spoken text."""
    if lowercase:
        return IndonesianTTSNormalizer(NormalizerConfig(lowercase_output=True)).normalize(text)
    return _DEFAULT_NORMALIZER.normalize(text)


def encode_wav_bytes(waveform: np.ndarray, sample_rate: int = SPEAK_SAMPLE_RATE) -> bytes:
    """Encode a 1D float32 waveform in [-1.0, 1.0] to 16-bit PCM WAV bytes."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    pcm = np.zeros(0, dtype="<i2") if arr.size == 0 else np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def encode_speecht5_chars(text: str, char_vocab: dict[str, int]) -> list[int]:
    """Encode normalized Indonesian text into SpeechT5 token IDs without SentencePiece."""
    unk_id = int(char_vocab.get("<unk>", 3))
    eos_id = int(char_vocab.get("</s>", 2))
    space_id = int(char_vocab.get("\u2581", unk_id))

    nfkd = unicodedata.normalize("NFKD", text or "")
    folded = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn").lower()
    cleaned = " ".join(folded.split()).strip()
    if not cleaned:
        return [eos_id]

    ids: list[int] = []
    for word in cleaned.split(" "):
        ids.append(space_id)
        for ch in word:
            ids.append(int(char_vocab.get(ch, unk_id)))
    ids.append(eos_id)
    return ids


def split_tts_chunks(text: str, max_chars: int = 85) -> list[str]:
    """Split long Indonesian text into natural sentence/clause chunks."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", cleaned) if s.strip()]
    chunks: list[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
        cur = ""
        for clause in clauses:
            if cur and len(cur) + 1 + len(clause) <= max_chars:
                cur = f"{cur} {clause}"
            elif len(clause) <= max_chars:
                if cur:
                    chunks.append(cur)
                cur = clause
            else:
                if cur:
                    chunks.append(cur)
                    cur = ""
                for word in clause.split():
                    if cur and len(cur) + 1 + len(word) <= max_chars:
                        cur = f"{cur} {word}"
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = word
        if cur:
            chunks.append(cur)
    return chunks or [cleaned]


@dataclass
class SpeakConfig:
    """Configuration for `NusaSpeakTTS`."""

    model_dir: str | Path | None = None
    verify_hashes: bool = True
    default_speaker: str = "wanita_standar"
    min_len_ratio: float = 0.35
    max_len_ratio: float = 6.0
    stop_threshold: float = 0.5
    cache_dir: str | Path | None = None
    providers: list[str] | None = None
    intra_threads: int | None = None


class NusaSpeakTTS:
    """Zero-PyTorch Indonesian Neural TTS backed by NusaSpeak SpeechT5 ONNX."""

    def __init__(self, config: SpeakConfig | None = None, **kwargs: Any) -> None:
        self.config = config or SpeakConfig(**kwargs)
        root = resolve_model_dir(
            "speak",
            local_dir=self.config.model_dir,
            verify_hashes=self.config.verify_hashes,
            cache_dir=self.config.cache_dir,
        )
        spec = MODEL_SPECS["speak"]
        self.model_dir = root
        self.config_data: dict[str, Any] = json.loads((root / spec["config_relpath"]).read_text(encoding="utf-8"))
        self.char_vocab: dict[str, int] = {
            str(k): int(v) for k, v in json.loads((root / spec["vocab_relpath"]).read_text(encoding="utf-8")).items()
        }
        npz = np.load(str(root / spec["presets_relpath"]), allow_pickle=False)
        self.presets: dict[str, np.ndarray] = {k: np.asarray(npz[k], dtype=np.float32).reshape(-1) for k in npz.files}

        onnx_dir = root / "onnx"
        enc_name = self.config_data.get("encoder_onnx", "speecht5_encoder.onnx")
        dec_name = self.config_data.get("decoder_onnx", "speecht5_decoder.onnx")
        voc_name = self.config_data.get("vocoder_onnx", "speecht5_postnet_vocoder.onnx")
        enc_p = root / spec["encoder_relpath"] if (root / spec["encoder_relpath"]).is_file() else onnx_dir / enc_name
        dec_p = root / spec["decoder_relpath"] if (root / spec["decoder_relpath"]).is_file() else onnx_dir / dec_name
        voc_p = root / spec["vocoder_relpath"] if (root / spec["vocoder_relpath"]).is_file() else onnx_dir / voc_name

        self.enc_sess = make_ort_session(enc_p, providers=self.config.providers, intra_threads=self.config.intra_threads)
        self.dec_sess = make_ort_session(dec_p, providers=self.config.providers, intra_threads=self.config.intra_threads)
        self.voc_sess = make_ort_session(voc_p, providers=self.config.providers, intra_threads=self.config.intra_threads)

    @property
    def speaker_names(self) -> list[str]:
        return sorted(self.presets.keys())

    def resolve_speaker(self, speaker: str | None) -> str:
        cand = (speaker or self.config.default_speaker).strip()
        mapped = OPENAI_VOICE_ALIASES.get(cand.lower(), cand)
        if mapped not in self.presets:
            raise ValueError(f"Unknown speaker preset {speaker!r}; choose from {self.speaker_names}")
        return mapped

    def _synthesize_chunk(self, chunk_text: str, speaker_emb: np.ndarray, *, seed: int) -> np.ndarray:
        token_ids = encode_speecht5_chars(chunk_text, self.char_vocab)
        input_ids = np.asarray([token_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        cross_kv = self.enc_sess.run(["cross_kv"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]

        n_layers = int(self.config_data.get("decoder_layers", 6))
        n_heads = int(self.config_data.get("decoder_attention_heads", 12))
        head_dim = int(self.config_data.get("head_dim", 64))
        prenet_units = int(self.config_data.get("prenet_units", 256))
        prenet_layers = int(self.config_data.get("prenet_layers", 2))

        max_steps = max(20, min(480, int(len(token_ids) * self.config.max_len_ratio / SPEAK_REDUCTION_FACTOR)))
        min_steps = max(4, min(max_steps // 2, int(len(token_ids) * self.config.min_len_ratio / SPEAK_REDUCTION_FACTOR)))

        last_mel = np.zeros((1, 1, SPEAK_N_MELS), dtype=np.float32)
        past_self_kv = np.zeros((n_layers, 2, 1, n_heads, 0, head_dim), dtype=np.float32)
        rng = np.random.default_rng(seed)
        mel_chunks: list[np.ndarray] = []

        for step in range(max_steps):
            step_idx = np.asarray([step], dtype=np.int64)
            prenet_masks = (rng.random((prenet_layers, 1, 1, prenet_units)) >= 0.5).astype(np.float32) * 2.0
            out_step_mel, prob, past_self_kv = self.dec_sess.run(
                ["step_mel_outputs", "stop_prob", "present_self_kv"],
                {
                    "last_mel": last_mel,
                    "step_idx": step_idx,
                    "speaker_embeddings": speaker_emb,
                    "encoder_attention_mask": attention_mask,
                    "cross_kv": cross_kv,
                    "past_self_kv": past_self_kv,
                    "prenet_masks": prenet_masks,
                },
            )
            mel_chunks.append(out_step_mel)
            last_mel = out_step_mel[:, -1:, :]
            if step + 1 >= min_steps and float(prob[0]) >= self.config.stop_threshold:
                break

        mel_before_postnet = np.concatenate(mel_chunks, axis=1)
        waveform = self.voc_sess.run(["waveform"], {"mel_outputs_before_postnet": mel_before_postnet})[0]
        return np.asarray(waveform, dtype=np.float32).reshape(-1)

    def synthesize(
        self,
        text: str,
        *,
        speaker: str | None = None,
        normalize: bool = True,
        seed: int = 42,
        retry_on_low_energy: bool = True,
    ) -> tuple[np.ndarray, int, str]:
        """Normalize Indonesian text and synthesize 16 kHz mono float32 speech."""
        resolved_speaker = self.resolve_speaker(speaker)
        spoken_text = normalize_for_tts(text, lowercase=True) if normalize else " ".join((text or "").lower().split())
        chunks = split_tts_chunks(spoken_text, max_chars=85)
        speaker_emb = self.presets[resolved_speaker][np.newaxis, :].astype(np.float32)
        pause = np.zeros(int(SPEAK_SAMPLE_RATE * 0.04), dtype=np.float32)

        parts: list[np.ndarray] = []
        seed_offsets = (0, 59, 160) if retry_on_low_energy else (0,)
        for idx, chunk in enumerate(chunks):
            ch_len = max(len(chunk), 1)
            min_dur, max_dur, target_dur = 0.042 * ch_len, 0.16 * ch_len, 0.075 * ch_len
            attempts: list[tuple[bool, bool, float, float, float, np.ndarray]] = []
            for off in seed_offsets:
                wav_part = self._synthesize_chunk(chunk, speaker_emb, seed=seed + idx + off)
                rms = float(np.sqrt(np.mean(wav_part * wav_part))) if wav_part.size > 0 else 0.0
                mid = max(1, wav_part.size // 2)
                if wav_part.size >= 4:
                    r1 = float(np.sqrt(np.mean(wav_part[:mid] * wav_part[:mid])))
                    r2 = float(np.sqrt(np.mean(wav_part[mid:] * wav_part[mid:])))
                    min_half = min(r1, r2)
                else:
                    min_half = rms
                dur = float(wav_part.size) / float(SPEAK_SAMPLE_RATE)
                healthy = (rms >= 0.034) and (min_half >= 0.022) and (min_dur <= dur <= max_dur)
                in_win = (rms >= 0.022) and (min_dur <= dur <= max_dur)
                attempts.append((healthy, in_win, min_half, rms, abs(dur - target_dur), wav_part))
                if healthy:
                    break
            ok_healthy = [a for a in attempts if a[0]]
            if ok_healthy:
                best_part = ok_healthy[0][5]
            else:
                in_win_cands = [a for a in attempts if a[1]]
                if in_win_cands:
                    best_part = max(in_win_cands, key=lambda a: (a[2] >= 0.022, -a[4]))[5]
                else:
                    non_empty = [a for a in attempts if a[5].size > 0]
                    best_part = max(non_empty, key=lambda a: (a[2], -a[4]))[5] if non_empty else np.zeros(0, dtype=np.float32)
            if best_part.size > 0:
                if parts:
                    parts.append(pause)
                parts.append(best_part)

        wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return wav.astype(np.float32), SPEAK_SAMPLE_RATE, spoken_text

    def synthesize_wav(
        self,
        text: str,
        *,
        speaker: str | None = None,
        normalize: bool = True,
        seed: int = 42,
        retry_on_low_energy: bool = True,
    ) -> dict[str, Any]:
        """Synthesize normalized Indonesian speech directly into WAV bytes + metadata."""
        resolved_speaker = self.resolve_speaker(speaker)
        wav, sr, spoken = self.synthesize(
            text,
            speaker=resolved_speaker,
            normalize=normalize,
            seed=seed,
            retry_on_low_energy=retry_on_low_energy,
        )
        wav_bytes = encode_wav_bytes(wav, sample_rate=sr)
        return {
            "wav_bytes": wav_bytes,
            "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
            "spoken_text": spoken,
            "speaker": resolved_speaker,
            "sample_rate": sr,
            "audio_samples": int(wav.size),
            "duration_s": round(float(wav.size) / float(sr), 3),
        }
