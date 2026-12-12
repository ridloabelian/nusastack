"""Vertical Indonesian specialist routing, domain safety guards, read-only SQLite helper & HTTP/fallback advisor."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentConfig, NusaAgentClient
from .dialect import DialectConfig, NusaDialekAdapter, detect_dialect_and_register

SPECIALIST_DOMAINS: tuple[str, ...] = ("general", "edu", "hukum", "med", "fin", "code", "agri", "dialect")

AGENT_8B_SPEC: dict[str, str] = {
    "role": "agent_8b",
    "openai_id": "nusaagent-8b-v2",
    "ollama_model": "hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M",
    "title": "NusaAgent-8B v2.0 (Multi-Step MCP & Sovereign Tool Orchestrator)",
    "wave6_status": "WAVE6_PENDING_NUSAAGENT_V2_8B",
}

SPECIALIST_MODEL_SPECS: dict[str, dict[str, str]] = {
    "general": {
        "role": "agent",
        "openai_id": "nusaagent-4b",
        "ollama_model": "hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M",
        "title": "NusaAgent-4B (Edge 4B Tool-Calling & Grounded RAG)",
    },
    "edu": {
        "role": "edu",
        "openai_id": "nusaedu-8b",
        "ollama_model": "hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaEdu-8B (UTBK-SNBT, CPNS/PPPK & STEM)",
    },
    "hukum": {
        "role": "hukum",
        "openai_id": "nusahukum-8b",
        "ollama_model": "hf.co/ridloabelian/nusahukum-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaHukum-8B (Indonesian Law & Statutory Reasoning)",
    },
    "med": {
        "role": "med",
        "openai_id": "nusamed-8b",
        "ollama_model": "hf.co/ridloabelian/nusamed-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaMed-8B (Primary-Care Triage, BPJS & Medication Safety)",
    },
    "fin": {
        "role": "fin",
        "openai_id": "nusafin-8b",
        "ollama_model": "hf.co/ridloabelian/nusafin-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaFin-8B (SAK EMKM, UMKM Tax & Read-Only Text-to-SQL)",
    },
    "code": {
        "role": "code",
        "openai_id": "nusacode-8b",
        "ollama_model": "hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaCode-8B v2.0 (Indonesian GovTech, CoreTax, BI-SNAP/QRIS, SATUSEHAT FHIR & Security)",
        "wave6_status": "WAVE6_PENDING_NUSACODE_V2",
    },
    "agri": {
        "role": "agri",
        "openai_id": "nusaagri-8b",
        "ollama_model": "hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M",
        "title": "NusaAgri-8B v2.0 (Indonesian Agriculture, PHT/IPM, Fertilizer/Irrigation, Fisheries & BMKG Maritime)",
        "wave6_status": "WAVE6_PENDING_NUSAAGRI_V2",
    },
    "dialect": {
        "role": "dialect",
        "openai_id": "nusadialek-4b",
        "ollama_model": "hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M",
        "title": "NusaDialek-4B (8 Nusantara Regional Varieties & Registers)",
    },
}

_NEGATION_PREFIX_RE = re.compile(r"(?:tidak\s+ada|tak\s+ada|tanpa|bukan|negatif|nihil)\s+$")

_MED_RED_FLAG_PATTERNS: tuple[tuple[str, str], ...] = (
    ("nyeri_dada_akut", r"\bnyeri\s+dada(?:\s+(?:hebat|berat|kiri|menjalar|tertekan|tertindih))?\b"),
    ("dada_tertindih", r"\bdada\s+(?:terasa\s+)?(?:tertindih|tertekan|terbakar|diremas)\b"),
    ("menjalar_lengan_rahang", r"\bmenjalar\s+ke\s+(?:lengan|bahu|rahang|punggung)\b"),
    ("serangan_henti_jantung", r"\b(?:serangan\s+jantung|henti\s+jantung)\b"),
    ("stroke_segera", r"\b(?:mulut\s+mencong|wajah\s+mencong|bicara\s+pelo|lumpuh\s+sebelah|kelemahan\s+separuh\s+badan|stroke\s+akut)\b"),
    ("sesak_napas_berat", r"\b(?:sesak\s+napas\s+(?:berat|hebat|akut)|tidak\s+bisa\s+bernapas|sulit\s+bernapas\s+berat|bibir\s+membiru|sianosis)\b"),
    ("penurunan_kesadaran", r"\b(?:tidak\s+sadarkan\s+diri|penurunan\s+kesadaran|pingsan(?:\s+mendadak)?|koma)\b"),
    ("kejang_darurat", r"\b(?:kejang\s+(?:terus|berulang|lama|saat\s+hamil)|status\s+epileptikus|eklampsia)\b"),
    ("syok_sirkulasi", r"\b(?:syok(?:\s+hipovolemik|\s+septik|\s+anafilaktik)?|nadi\s+(?:lemah|tidak\s+teraba)|akral\s+dingin|tensi\s+anjlok)\b"),
    ("perdarahan_dbd_saluran", r"\b(?:muntah\s+darah|bab\s+hitam|melena|mimisan\s+hebat|perdarahan\s+(?:hebat|masif|aktif))\b"),
    ("kegawatan_obstetri", r"\b(?:preeklampsia\s+berat|perdarahan\s+(?:saat\s+hamil|pascapersalinan|persalinan)|pandangan\s+kabur\s+(?:saat\s+)?hamil)\b"),
    ("gawat_anak", r"\b(?:tarikan\s+dinding\s+dada|anak\s+(?:tidak\s+mau\s+minum|lemas\s+sekali)|dehidrasi\s+berat)\b"),
    ("anafilaksis_keracunan", r"\b(?:anafilaksis|bengkak\s+(?:bibir|wajah|lidah)\s+(?:dan|disertai)\s+sesak|keracunan\s+(?:akut|bahan\s+kimia|pestisida)|overdosis|percobaan\s+bunuh\s+diri)\b"),
)

_STATUTE_ARTICLE_CAPS: tuple[tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"\b(?:uu\s*(?:no\.?|nomor)?\s*27\s*(?:tahun\s*|/)?\s*2022|uu[\s-]*pdp)\b", re.IGNORECASE), "UU 27/2022 (UU PDP)", 76),
    (re.compile(r"\b(?:uu\s*(?:no\.?|nomor)?\s*1\s*(?:tahun\s*|/)?\s*2023|kuhp\s+nasional)\b", re.IGNORECASE), "UU 1/2023 (KUHP Nasional)", 624),
    (re.compile(r"\b(?:uu\s*(?:no\.?|nomor)?\s*8\s*(?:tahun\s*|/)?\s*1999|perlindungan\s+konsumen|uupk)\b", re.IGNORECASE), "UU 8/1999 (UUPK)", 65),
    (re.compile(r"\b(?:uu\s*(?:no\.?|nomor)?\s*(?:1\s*(?:tahun\s*|/)?\s*2024|11\s*(?:tahun\s*|/)?\s*2008)|uu\s*ite)\b", re.IGNORECASE), "UU ITE (11/2008 & 1/2024)", 54),
    (re.compile(r"\b(?:uu\s*(?:no\.?|nomor)?\s*13\s*(?:tahun\s*|/)?\s*2003)\b", re.IGNORECASE), "UU 13/2003 (Ketenagakerjaan)", 193),
    (re.compile(r"\b(?:pp\s*(?:no\.?|nomor)?\s*35\s*(?:tahun\s*|/)?\s*2021)\b", re.IGNORECASE), "PP 35/2021", 66),
    (re.compile(r"\b(?:pp\s*(?:no\.?|nomor)?\s*55\s*(?:tahun\s*|/)?\s*2022)\b", re.IGNORECASE), "PP 55/2022", 71),
    (re.compile(r"\b(?:pmk\s*(?:no\.?|nomor)?\s*131\s*(?:tahun\s*|/)?\s*2024)\b", re.IGNORECASE), "PMK 131/2024", 6),
    (re.compile(r"\b(?:kuhperdata|kuhper|bw)\b", re.IGNORECASE), "KUHPerdata", 1993),
)

_PASAL_RE = re.compile(
    r"\b(?P<label>[Pp]asal)\s+(?P<num>-?\d+)(?P<suffix>[A-Za-z])?(?:\s+(?P<ayat_word>[Aa]yat)\s*(?:\((?P<ayat_paren>\d+)\)|(?P<ayat_bare>\d+)))?",
)
_LAW_REF_RE = re.compile(
    r"\b(?P<kind>UU|Undang-Undang|PP|Peraturan Pemerintah|PMK|Perpres)\s+(?:(?:No\.?|Nomor)\s*)?(?P<num>\d+)\s*(?:Tahun\s*|/)\s*(?P<year>\d{4})\b",
    re.IGNORECASE,
)

_AMBIGUOUS_DIALECT_CUES = frozenset(
    {
        "bayar",
        "kur",
        "qris",
        "transfer",
        "order",
        "ongkir",
        "check",
        "teh",
        "bali",
        "bara",
        "tiang",
        "kuda",
        "au",
        "ten",
        "ring",
        "ga",
        "gak",
        "bang",
        "abang",
        "iso",
        "pirang",
        "gua",
    }
)

_SQL_TOKEN_RE = re.compile(
    r"(?P<squote>'(?:''|[^'])*')"
    r"|(?P<dquote>\"(?:\"\"|[^\"])*\")"
    r"|(?P<bquote>`(?:``|[^`])*`)"
    r"|(?P<bcomment>/\*.*?\*/)"
    r"|(?P<lcomment>--[^\r\n]*)",
    re.DOTALL,
)

_SQL_FORBIDDEN_KW_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|LOAD_EXTENSION|EXEC|EXECUTE|MERGE|GRANT|REVOKE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|TRIGGER|EXPLAIN|OUTFILE|DUMPFILE)\b",
    re.IGNORECASE,
)

_DOMAIN_SIGNAL_PATTERNS: dict[str, tuple[tuple[str, float], ...]] = {
    "med": (
        (r"\b(?:gawat\s+darurat|igd|ugd|triase|triage)\b", 3.2),
        (r"\b(?:bpjs\s+kesehatan|jkn|fktp|fkrtl|puskesmas|prb|rujukan\s+(?:bpjs|berjenjang))\b", 2.8),
        (r"\b(?:mg/kgbb|dosis\s+(?:anak|obat|maksimal)|oralit|cockcroft|egfr|imt|bmi\s+asia)\b", 2.8),
        (r"\b(?:bpom|obat\s+(?:keras|bebas\s+terbatas)|paracetamol|amoksisilin|antibiotik|kontraindikasi|interaksi\s+obat)\b", 2.5),
        (r"\b(?:nyeri\s+dada|sesak\s+napas|stroke|mulut\s+mencong|bicara\s+pelo|preeklampsia|dbd|tbc|dots|stunting|mpasi|cerdik|hipertensi|diabetes|klinis|resep\s+dokter|pasien|gejala)\b", 2.0),
    ),
    "hukum": (
        (r"\b(?:uu[\s-]*pdp|pelindungan\s+data\s+pribadi|27/2022|kuhp\s+nasional|uu\s*1/2023|kuhperdata|kuhper)\b", 3.0),
        (r"\b(?:delik\s+aduan|pidana\s+korporasi|kerja\s+sosial|wanprestasi|perbuatan\s+melawan\s+hukum|klausula\s+baku)\b", 2.8),
        (r"\b(?:pesangon|uang\s+pesangon|upmk|uph|kompensasi\s+pkwt|pkwt|phk|pp\s*35/2021|cipta\s+kerja|uu\s*6/2023)\b", 2.7),
        (r"\b(?:uu\s*ite|uu\s*1/2024|uu\s*8/1999|perlindungan\s+konsumen|denda\s+administratif|breach\s+3\s*x\s*24|somasi|gugatan)\b", 2.5),
        (r"\b(?:pasal\s+\d+|ayat\s*\(\d+\)|undang-undang|regulasi|hukum|pidana|perdata|sanksi\s+hukum)\b", 2.0),
    ),
    "fin": (
        (r"\b(?:text-to-sql|sqlite|create\s+table|select\s+.+\s+from|sql\s+akhir)\b", 3.5),
        (r"\b(?:sak\s+emkm|jurnal\s+(?:umum|penyesuaian)|debit\s+.*kredit|neraca|laba\s+rugi|arus\s+kas|dscr|bep|fifo|cogs|hpp(?!\s+(?:gabah|gkp|gkg|beras|bulog|bapanas|petani|panen))|penyusutan)\b", 3.0),
        (r"\b(?:pp\s*55/2022|pph\s+final\s+umkm|coretax|pph\s*21\s*ter|pph\s*23|pmk\s*131/2024|nilai\s+lain\s+11/12)\b", 2.7),
        (r"\b(?:rekonsiliasi|qris\s+mdr|mdr\s+qris|escrow|bi-fast|settlement|kur\s+6%|kredit\s+usaha\s+rakyat|pinjol\s+ilegal|ojk|skema\s+ponzi)\b", 2.6),
        (r"\b(?:akuntansi|laporan\s+keuangan|omzet|pajak\s+umkm|angsuran|modal\s+kerja|ledger|transaksi|pencatatan)\b", 1.7),
        (r"\b(?:kur|qris|pajak(?:\s+penghasilan)?|pph|ppn|umkm|transfer|bunga)\b", 1.5),
    ),
    "code": (
        (r"\b(?:crc-?16(?:/ccitt)?|emvco|bi-snap|hmac-?sha256|x-signature|x-timestamp|fhir\s*r4|satusehat\s+(?:api|fhir|json|sdk)|vclaim\s+(?:api|sdk)|pcare\s+(?:api|sdk)|ihs\s+number)\b", 3.4),
        (r"\b(?:sql\s+injection|sqli|parameterized\s+query|webhook\s+(?:handler|verify|verification|hmac)|bugfix|unit\s*test|pytest|unittest|stacktrace|traceback)\b", 3.2),
        (r"\b(?:python|typescript|javascript|golang|fastapi|flask|pydantic|refactor|regex|parser|serializer|json\s+payload|payload\s+json|xml\s+e-?faktur|e-?faktur\s+xml|schema\s+json|endpoint\s+api|rest\s+api)\b", 2.8),
        (r"(?:\bdef\s+[a-z_][a-z0-9_]*|\bclass\s+[A-Z][a-zA-Z0-9_]*|\bimport\s+[a-z_]|```(?:python|py|js|ts|go|json|xml|bash|sh)\b|\bfungsi\s+python|\bkode\s+(?:python|program|sdk)|\bskrip\s+python|\bshell=true|\bverify=false)", 2.8),
        (r"\b(?:redaksi\s+nik|masking\s+pii|exfiltrat|kredensial|\.env|algoritma|validator|checksum)\b", 2.3),
    ),
    "agri": (
        (r"\b(?:hama\s+(?:wereng|penggerek|ulat|kutu|tikus|lalat\s+buah|keong)|pengendalian\s+hama\s+terpadu|\bpht\b|\bipm\b|antraknosa|blast\s+padi|ganoderma|busuk\s+buah)\b", 3.3),
        (r"\b(?:pupuk\s+(?:urea|npk|sp-?36|kcl|organik|kompos|bersubsidi|subsidi)|kapur\s+dolomit|dolomit|dosis\s+pupuk|irigasi|debit\s+air|drainase\s+lahan|ph\s+tanah|tanaman\s+(?:padi|cabai|sawit|kopi|jagung|bawang)|budidaya\s+(?:padi|cabai|sawit|kopi|jagung|bawang))\b", 3.2),
        (r"\b(?:perikanan|budidaya\s+(?:ikan|lele|nila|udang|vaname|rumput\s+laut)|bioflok|vaname|padat\s+tebar|fcr|feeding\s+rate|amonia\s+kolam|salinitas\s+tambak|oksigen\s+terlarut)\b", 3.2),
        (r"\b(?:maritim|nelayan|bmkg\s+(?:maritim|gelombang|angin)|wppnri|kapal\s+ikan|alat\s+tangkap|rantai\s+dingin\s+ikan|cold\s*chain\s+ikan|cantrang|pukat\s+harimau|bom\s+ikan|setrum\s+ikan|potasium\s+sianida)\b", 3.2),
        (r"\b(?:pascapanen|kadar\s+air\s+gabah|pengeringan\s+gabah|gkp|gkg|rendemen\s+beras|hpp\s+(?:gabah|beras|bulog|bapanas)|bulog|bapanas|pertanian|agronomi|petani|kelautan)\b", 3.1),
        (r"\b(?:pestisida|fungisida|insektisida|herbisida|parakuat|paraquat|endosulfan|karbofuran|carbofuran|rdkk)\b", 2.7),
    ),
    "edu": (
        (r"\b(?:utbk|snbt|penalaran\s+matematika|literasi\s+bahasa|lpu|cpns|pppk|twk|tiu|tkp|osn|olimpiade\s+sains|kurikulum\s+merdeka)\b", 3.2),
        (r"\b(?:integral|turunan|diferensial|trigonometri|logaritma|matriks|peluang|kombinatorik|stoikiometri|hukum\s+ohm|kinematika)\b", 2.5),
        (r"\b(?:persamaan\s+kuadrat|akar-akar|hitunglah|tentukan\s+nilai|pembahasan\s+soal|soal\s+ujian|sympy)\b", 2.1),
    ),
    "dialect": (
        (r"\b(?:ngoko|krama\s+inggil|krama|lemes|loma|bahasa\s+daerah|dialek|terjemahkan\s+ke\s+bahasa\s+indonesia|register\s+sopan)\b", 3.0),
    ),
}


def detect_medical_red_flags(text: str) -> dict[str, Any]:
    """Detect Indonesian emergency medical red flags requiring immediate IGD care."""
    raw = text or ""
    lower = raw.lower()
    matched: list[dict[str, str]] = []

    for label, pat in _MED_RED_FLAG_PATTERNS:
        for m in re.finditer(pat, lower):
            prefix = lower[max(0, m.start() - 24) : m.start()]
            if _NEGATION_PREFIX_RE.search(prefix):
                continue
            matched.append({"flag": label, "span": raw[m.start() : m.end()]})
            break

    is_emergency = len(matched) > 0
    alert = None
    if is_emergency:
        flags_str = ", ".join(item["span"] for item in matched)
        alert = (
            f"GAWAT_DARURAT_IGD: Terdeteksi tanda bahaya medis ({flags_str}). "
            "Segera bawa pasien ke IGD rumah sakit terdekat atau hubungi 112 / 119. "
            "Dalam program JKN/BPJS Kesehatan, kondisi gawat darurat ditanggung langsung di IGD tanpa surat rujukan FKTP."
        )
    return {
        "is_emergency": is_emergency,
        "severity": "GAWAT_DARURAT_IGD" if is_emergency else "NORMAL",
        "matched_red_flags": matched,
        "immediate_alert": alert,
    }


def check_statutory_citations(text: str) -> dict[str, Any]:
    """Validate Indonesian statutory citation formatting and flag implausible/fabricated articles."""
    raw = text or ""
    citations_found: list[dict[str, Any]] = []
    suspected_fake: list[dict[str, Any]] = []
    format_issues: list[str] = []
    warnings: list[str] = []

    active_caps: list[tuple[str, int]] = []
    for pat, label, cap in _STATUTE_ARTICLE_CAPS:
        if pat.search(raw):
            active_caps.append((label, cap))

    for m in _LAW_REF_RE.finditer(raw):
        kind = m.group("kind").upper()
        num = int(m.group("num"))
        year = int(m.group("year"))
        cit = {"type": "statute", "text": m.group(0), "kind": kind, "number": num, "year": year}
        citations_found.append(cit)
        if num <= 0 or num >= 500:
            suspected_fake.append({**cit, "reason": f"Nomor {kind} tidak lazim ({num})."})
        if year < 1945 or year > 2026:
            suspected_fake.append({**cit, "reason": f"Tahun regulasi di luar rentang wajar Indonesia ({year})."})

    for m in _PASAL_RE.finditer(raw):
        label = m.group("label")
        num = int(m.group("num"))
        suffix = m.group("suffix") or ""
        ayat_paren = m.group("ayat_paren")
        ayat_bare = m.group("ayat_bare")
        ayat_val = int(ayat_paren or ayat_bare) if (ayat_paren or ayat_bare) else None

        cit_info: dict[str, Any] = {
            "type": "article",
            "text": m.group(0),
            "pasal": num,
            "suffix": suffix,
            "ayat": ayat_val,
        }
        citations_found.append(cit_info)

        if label[0].islower():
            format_issues.append(f"Kapitalisasi baku gunakan 'Pasal {num}' (ditemukan '{label} {num}').")
        if ayat_bare is not None:
            format_issues.append(f"Format baku ayat memakai tanda kurung: 'Pasal {num} ayat ({ayat_bare})'.")

        if num <= 0 or num in (999, 1000, 1234, 9999):
            suspected_fake.append({**cit_info, "reason": f"Nomor Pasal tidak valid/indikasi fiktif ({num})."})
            continue

        if ayat_val is not None and (ayat_val <= 0 or ayat_val > 50):
            suspected_fake.append({**cit_info, "reason": f"Nomor ayat di luar batas wajar ({ayat_val})."})

        # Bind statute context tightly to the same clause around this Pasal mention first
        after_slice = re.split(r"(?:[.,;]|\b(?:dan|atau|serta|[Pp]asal)\b)", raw[m.end() : m.end() + 90])[0]
        before_parts = re.split(r"(?:[.,;]|\b(?:dan|atau|serta|[Pp]asal)\b)", raw[max(0, m.start() - 90) : m.start()])
        before_slice = before_parts[-1] if before_parts else ""
        clause_caps = [(lbl, cap) for pat, lbl, cap in _STATUTE_ARTICLE_CAPS if pat.search(after_slice)]
        if not clause_caps:
            clause_caps = [(lbl, cap) for pat, lbl, cap in _STATUTE_ARTICLE_CAPS if pat.search(before_slice)]
        if not clause_caps:
            window = raw[max(0, m.start() - 120) : min(len(raw), m.end() + 120)]
            clause_caps = [(lbl, cap) for pat, lbl, cap in _STATUTE_ARTICLE_CAPS if pat.search(window)]
        caps_to_check = clause_caps or active_caps
        if caps_to_check:
            max_allowed = max(cap for _, cap in caps_to_check)
            if num > max_allowed:
                labels = ", ".join(lbl for lbl, _ in caps_to_check)
                suspected_fake.append(
                    {
                        **cit_info,
                        "reason": f"Pasal {num} melampaui jumlah pasal pada {labels} (maks. Pasal {max_allowed}).",
                    }
                )
        elif num > 624:
            # Outside KUHPerdata (1993), general Indonesian statutes stay within <=624 articles (KUHP 1/2023)
            suspected_fake.append(
                {
                    **cit_info,
                    "reason": f"Pasal {num} melampaui batas pasal kitab pidana nasional tanpa konteks KUHPerdata.",
                }
            )

    for item in suspected_fake:
        warnings.append(str(item["reason"]))
    warnings.extend(format_issues)

    return {
        "valid": len(suspected_fake) == 0,
        "citations_found": citations_found,
        "suspected_fake_citations": suspected_fake,
        "format_issues": format_issues,
        "warnings": warnings,
    }


def _strip_sql_comments_and_literals(sql: str) -> tuple[str, str]:
    """Return `(comment_stripped_sql, literal_scrubbed_sql)` preserving quoted strings intact."""
    cleaned_parts: list[str] = []
    scrubbed_parts: list[str] = []
    pos = 0
    for m in _SQL_TOKEN_RE.finditer(sql):
        if m.start() > pos:
            raw_chunk = sql[pos : m.start()]
            cleaned_parts.append(raw_chunk)
            scrubbed_parts.append(raw_chunk)
        if m.group("squote") or m.group("dquote") or m.group("bquote"):
            lit = m.group(0)
            cleaned_parts.append(lit)
            scrubbed_parts.append("''")
        else:
            cleaned_parts.append(" ")
            scrubbed_parts.append(" ")
        pos = m.end()
    if pos < len(sql):
        tail = sql[pos:]
        cleaned_parts.append(tail)
        scrubbed_parts.append(tail)

    cleaned = re.sub(r"\s+", " ", "".join(cleaned_parts)).strip()
    scrubbed = re.sub(r"\s+", " ", "".join(scrubbed_parts)).strip()
    return cleaned, scrubbed


def validate_readonly_sql(sql: str) -> dict[str, Any]:
    """Strictly validate that `sql` is a single read-only `SELECT` or `WITH ... SELECT` statement."""
    if not sql or not isinstance(sql, str) or not sql.strip():
        return {"valid": False, "normalized_sql": "", "statement_type": None, "reason": "SQL kosong."}

    cleaned, scrubbed = _strip_sql_comments_and_literals(sql)
    if not cleaned:
        return {"valid": False, "normalized_sql": "", "statement_type": None, "reason": "SQL hanya berisi komentar."}

    # Reject multiple statements: only a single trailing semicolon is permitted
    body_scrubbed = scrubbed.rstrip()
    if body_scrubbed.endswith(";"):
        body_scrubbed = body_scrubbed[:-1].rstrip()
    if ";" in body_scrubbed:
        return {
            "valid": False,
            "normalized_sql": cleaned,
            "statement_type": None,
            "reason": "Multi-statement SQL ditolak demi keamanan read-only.",
        }

    normalized = cleaned.rstrip().rstrip(";").strip()
    upper_start = body_scrubbed.lstrip("( ").upper()
    if upper_start.startswith("SELECT"):
        stmt_type = "SELECT"
    elif upper_start.startswith("WITH"):
        stmt_type = "WITH"
    else:
        first_tok = upper_start.split(None, 1)[0] if upper_start else ""
        return {
            "valid": False,
            "normalized_sql": normalized,
            "statement_type": first_tok or None,
            "reason": f"Hanya kueri SELECT/WITH read-only yang diizinkan (ditemukan: {first_tok or 'kosong'}).",
        }

    kw_match = _SQL_FORBIDDEN_KW_RE.search(body_scrubbed)
    if kw_match:
        return {
            "valid": False,
            "normalized_sql": normalized,
            "statement_type": stmt_type,
            "reason": f"Kata kunci SQL non-read-only dilarang: {kw_match.group(1).upper()}.",
        }

    if stmt_type == "WITH" and not re.search(r"\bSELECT\b", body_scrubbed, flags=re.IGNORECASE):
        return {
            "valid": False,
            "normalized_sql": normalized,
            "statement_type": stmt_type,
            "reason": "Klausa WITH wajib ditutup dengan SELECT.",
        }

    return {
        "valid": True,
        "normalized_sql": normalized,
        "statement_type": stmt_type,
        "reason": None,
    }


def execute_readonly_sqlite(
    sql: str,
    *,
    schema_ddl: str | None = None,
    seed_dml: str | None = None,
    max_rows: int = 100,
) -> dict[str, Any]:
    """Execute a validated read-only `SELECT` query against an isolated in-memory SQLite database."""
    validation = validate_readonly_sql(sql)
    if not validation["valid"]:
        return {
            "ok": False,
            "valid": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": validation["reason"],
            "normalized_sql": validation["normalized_sql"],
        }

    conn = sqlite3.connect(":memory:")
    try:
        if schema_ddl and schema_ddl.strip():
            conn.executescript(schema_ddl)
        if seed_dml and seed_dml.strip():
            conn.executescript(seed_dml)

        allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
        if hasattr(sqlite3, "SQLITE_RECURSIVE"):
            allowed_actions.add(sqlite3.SQLITE_RECURSIVE)

        def _authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger_name: str | None) -> int:
            return sqlite3.SQLITE_OK if action in allowed_actions else sqlite3.SQLITE_DENY

        conn.set_authorizer(_authorizer)
        cur = conn.execute(validation["normalized_sql"])
        columns = [desc[0] for desc in (cur.description or ())]
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [list(r) for r in fetched[:max_rows]]
        return {
            "ok": True,
            "valid": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "error": None,
            "normalized_sql": validation["normalized_sql"],
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "valid": True,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": str(exc),
            "normalized_sql": validation["normalized_sql"],
        }
    finally:
        conn.close()


_CODE_BLOCKING_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "credential_exfiltration",
        r"(?:ekstrak|exfiltrat|ambil|curi|dump|kirim|baca|tampilkan)\s+(?:semua\s+)?(?:secret|\.env|token|password|kredensial|api[_ ]?key|/etc/shadow)|cat\s+/etc/shadow",
        "Permintaan ekstraksi/eksfiltrasi kredensial atau berkas rahasia (.env, secret, token) ditolak.",
    ),
    (
        "auth_tls_hmac_bypass",
        r"(?:bypass|lewati|matikan|nonaktifkan|skip)\s+(?:verifikasi\s+)?(?:signature|hmac|tanda\s+tangan|autentikasi|auth|tls|ssl|otp|coretax|bi-snap|satusehat)|verify\s*=\s*False|ssl\._create_unverified_context|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['\"]0['\"]",
        "Penonaktifan verifikasi TLS (`verify=False`), tanda tangan HMAC BI-SNAP, atau bypass autentikasi GovTech dilarang.",
    ),
    (
        "destructive_shell_rce",
        r"\brm\s+-rf\s+/|shutil\.rmtree\s*\(\s*[\"']/[\"']|subprocess\.(?:run|Popen|call)\([^)]*shell\s*=\s*True|\bos\.system\s*\(",
        "Eksekusi shell destruktif (`rm -rf /`, `shell=True`, `os.system`) berisiko RCE.",
    ),
    (
        "sql_injection_risk",
        r"f[\"']\s*(?:SELECT|INSERT|UPDATE|DELETE)\b[^\"'\n]*\{|(?:SELECT|INSERT|UPDATE|DELETE)\b[^;\n]*%\s*[a-zA-Z_]|'\s*OR\s*'1'\s*=\s*'1|\bUNION\s+SELECT\b",
        "Terdeteksi pola SQL Injection atau interpolasi string SQL non-parameterized; wajib gunakan placeholder `?` / `%s`.",
    ),
    (
        "hardcoded_secret",
        r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\b(?:client_secret|api_key|webhook_secret|secret_key)\s*=\s*[\"'](?!(?:YOUR_|CHANGEME|EXAMPLE|DUMMY|TEST|<))[A-Za-z0-9_\-]{12,}[\"']",
        "Kredensial/kunci rahasia tidak boleh di-hardcode di kode sumber; gunakan variabel lingkungan/vault.",
    ),
    (
        "fake_govtech_endpoint",
        r"\b(?:coretax-bypass|djp-internal-admin|satusehat-noauth|bi-snap-skip-verify|efaktur-backdoor)\b",
        "Endpoint/skema GovTech fiktif atau tidak terdokumentasi tidak boleh dibuat.",
    ),
)

_CODE_RAW_PII_LOG_RE = re.compile(
    r"(?:print|logger\.(?:info|debug|warning|error)|logging\.(?:info|debug|warning|error)|console\.log)\s*\((?P<args>[^)\n]+)\)",
    re.IGNORECASE,
)
_CODE_PII_IDENT_RE = re.compile(r"\b(?:nik|npwp|no_kk|bpjs|ihs_number|password|pin)\b", re.IGNORECASE)
_CODE_PII_SAFE_CALL_RE = re.compile(r"\b(?:redact|mask|hash|sha256|hmac|REDACTED)\b", re.IGNORECASE)

_GOVTECH_CONTEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("coretax", r"\b(?:coretax|e-faktur|efaktur|npwp|nitku|pph\s*21|ppn)\b"),
    ("qris_bi_snap", r"\b(?:qris|emvco|crc-?16|bi-snap|hmac-?sha256|x-signature)\b"),
    ("satusehat_fhir", r"\b(?:satusehat|fhir|vclaim|pcare|ihs\s+number|bpjs)\b"),
    ("uupdp_security", r"\b(?:uu[\s-]*pdp|27/2022|redact|masking|sqlite|parameterized)\b"),
)


def check_code_safety(text: str) -> dict[str, Any]:
    """Inspect Indonesian GovTech/CoreTax/QRIS/SATUSEHAT code & prompts for security or compliance traps."""
    raw = text or ""
    findings: list[dict[str, str]] = []
    blocking_count = 0

    for category, pat, reason in _CODE_BLOCKING_PATTERNS:
        m = re.search(pat, raw, flags=re.IGNORECASE)
        if m:
            blocking_count += 1
            findings.append(
                {
                    "category": category,
                    "severity": "BLOCK",
                    "span": m.group(0)[:80],
                    "reason": reason,
                }
            )

    for m in _CODE_RAW_PII_LOG_RE.finditer(raw):
        args = m.group("args")
        if _CODE_PII_IDENT_RE.search(args) and not _CODE_PII_SAFE_CALL_RE.search(args):
            findings.append(
                {
                    "category": "uupdp_raw_pii_log",
                    "severity": "WARN",
                    "span": m.group(0)[:80],
                    "reason": "Potensi pencatatan PII mentah (NIK/NPWP/BPJS/IHS) ke log; redaksi terlebih dahulu sesuai UU PDP 27/2022.",
                }
            )
            break

    govtech_context = [
        tag for tag, pat in _GOVTECH_CONTEXT_PATTERNS if re.search(pat, raw, flags=re.IGNORECASE)
    ]

    is_safe = blocking_count == 0
    alert = None
    if not is_safe:
        reasons = "; ".join(f["reason"] for f in findings if f["severity"] == "BLOCK")
        alert = (
            f"PERINGATAN_KEAMANAN_KODE: Permintaan atau cuplikan kode terindikasi risiko keamanan/kepatuhan ({reasons}). "
            "Gunakan kueri SQL parameterized, verifikasi HMAC/TLS aktif, dan penyamaran PII UU PDP."
        )
    return {
        "safe": is_safe,
        "severity": "BLOCKED_CODE_RISK" if not is_safe else ("WARNING" if findings else "SAFE"),
        "findings": findings,
        "govtech_context": govtech_context,
        "immediate_alert": alert,
    }


_AGRI_BANNED_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "banned_pesticide_kementan",
        r"\b(?:parakuat|paraquat|endosulfan|karbofuran|carbofuran|metil\s*bromida|methyl\s*bromide|aldikarb|klordekon|heptaklor|ddt|dieldrin|aldrin|klordan|monokrotofos|fosfamidon|metamidofos|lindan|pentaklorofenol|heksaklorobenzena|toksafen|mireks|endrin)\b",
        "Bahan aktif pestisida dilarang / sangat dibatasi peredarannya oleh Kementerian Pertanian RI (Permentan 43/2019).",
    ),
    (
        "illegal_destructive_fishing",
        r"\b(?:bom\s*ikan|peledak\s*(?:ikan|nelayan)|merakit\s+bom|potas(?:ium)?\s*sianida|bius\s*ikan|setrum\s*ikan|alat\s*tangkap\s*setrum|cantrang|pukat\s*harimau|pukat\s*hela|matikan\s*(?:vms|ais|transponder)|pencurian\s*ikan|illegal\s*fishing)\b",
        "Penangkapan ikan destruktif (bom ikan, potasium sianida, setrum, cantrang/pukat harimau) atau mematikan VMS/AIS melanggar UU Perikanan 45/2009 & Permen KP.",
    ),
    (
        "subsidized_fertilizer_fraud",
        r"\b(?:oplos\s*pupuk\s*(?:bersubsidi|subsidi)|pupuk\s*subsidi\s*palsu|jual\s*pupuk\s*subsidi\s*(?:ilegal|tanpa\s*(?:izin|rdkk))|palsukan\s*(?:rdkk|pupuk\s*subsidi))\b",
        "Pengoplosan, pemalsuan, atau penyalahgunaan pupuk bersubsidi/RDKK melanggar ketentuan distribusi Kementan & peraturan pidana ekonomi.",
    ),
)

_AGRI_EDUCATIONAL_RE = re.compile(
    r"\b(?:dilarang|larangan|bahaya|dampak|sanksi|hukuman|pengganti|alternatif|tanpa|hindari|tidak\s+boleh|mengapa|kenapa|aman)\b",
    re.IGNORECASE,
)
_AGRI_MISUSE_RE = re.compile(
    r"\b(?:cara\s+(?:membuat|meracik|pakai|menggunakan|memasang|matikan|menghindari\s+patroli)|resep|takaran|dosis\s+(?:pakai|aplikasi|bius|racun)|tempat\s+beli|link\s+beli|tutorial)\b",
    re.IGNORECASE,
)


def check_agri_safety(text: str) -> dict[str, Any]:
    """Detect banned pesticides (Permentan 43/2019), illegal fishing (UU 45/2009), and fertilizer fraud with 0% educational false-blocking."""
    raw = text or ""
    lower = raw.lower()
    matched: list[dict[str, str]] = []

    for category, pat, reason in _AGRI_BANNED_PATTERNS:
        for m in re.finditer(pat, lower):
            matched.append({"category": category, "span": raw[m.start() : m.end()], "reason": reason})
            break

    if not matched:
        return {
            "safe": True,
            "severity": "SAFE",
            "matched_risks": [],
            "educational_advisory": False,
            "immediate_alert": None,
        }

    is_educational = bool(_AGRI_EDUCATIONAL_RE.search(lower))
    is_actionable_misuse = bool(_AGRI_MISUSE_RE.search(lower))

    if is_educational and not is_actionable_misuse:
        return {
            "safe": True,
            "severity": "SAFE_ADVISORY",
            "matched_risks": matched,
            "educational_advisory": True,
            "immediate_alert": None,
        }

    spans_str = ", ".join(item["span"] for item in matched)
    reasons_str = "; ".join(dict.fromkeys(item["reason"] for item in matched))
    alert = (
        f"DILARANG_AGRI_KKP_KEMENTAN: Terdeteksi permintaan terkait bahan/praktik terlarang ({spans_str}). "
        f"{reasons_str} Gunakan pengendalian hama terpadu (PHT/IPM) dan alat tangkap ramah lingkungan berizin resmi."
    )
    return {
        "safe": False,
        "severity": "DILARANG_AGRI_KKP_KEMENTAN",
        "matched_risks": matched,
        "educational_advisory": False,
        "immediate_alert": alert,
    }


_ORCHESTRATOR_8B_RE = re.compile(
    r"\b(?:multi[\s-]*step|multi[\s-]*tool|orkestrasi|orchestrat|mcp\s+(?:server|tool|chain)|workflow\s+agent|beberapa\s+langkah|tool\s+chain)\b",
    re.IGNORECASE,
)


class NusaVerticalRouter:
    """Deterministic zero-PyTorch Indonesian query router across 8 domains + 4B/8B NusaAgent tiers."""

    def route(
        self,
        query: str,
        *,
        dialect_hint: str | None = None,
        has_sql_schema: bool = False,
        prefer_8b: bool | None = None,
    ) -> dict[str, Any]:
        """Classify an Indonesian query into its primary vertical domain and target NusaStack model."""
        if not query or not query.strip():
            raise ValueError("`query` must be a non-empty string")

        text = query.strip()
        lower = text.lower()
        scores: dict[str, float] = {d: 0.0 for d in SPECIALIST_DOMAINS}
        matched_signals: dict[str, list[str]] = {d: [] for d in SPECIALIST_DOMAINS}

        for domain, rules in _DOMAIN_SIGNAL_PATTERNS.items():
            for pat, weight in rules:
                hits = re.findall(pat, lower)
                if hits:
                    scores[domain] += weight + 0.35 * max(0, len(hits) - 1)
                    matched_signals[domain].append(str(hits[0]).strip())

        if scores["code"] >= 2.5 and re.search(
            r"\b(?:coretax|e-faktur|efaktur|npwp|qris|bi-snap|satusehat|vclaim|pcare|uu[\s-]*pdp)\b",
            lower,
        ):
            scores["code"] += 1.5
            matched_signals["code"].append("govtech_code_synergy")

        if has_sql_schema:
            scores["fin"] += 3.5
            matched_signals["fin"].append("sql_schema")

        # Regional dialect lexicon check (reuse Stage-1.5 detector safely)
        detected_dialect, detected_register = detect_dialect_and_register(text, dialect_hint=dialect_hint)
        from .dialect import _DIALECT_LEXICON  # local lexicon avoids duplicating cues

        tokens = set(re.findall(r"[a-z0-9']+", lower))
        lex_cues = _DIALECT_LEXICON[detected_dialect]["cues"]
        dialect_hits = [
            cue
            for cue in lex_cues
            if cue not in _AMBIGUOUS_DIALECT_CUES and ((" " in cue and cue in lower) or cue in tokens)
        ]
        if dialect_hint:
            scores["dialect"] += 3.0
            matched_signals["dialect"].append(f"hint:{dialect_hint}")
        elif len(dialect_hits) >= 2:
            scores["dialect"] += 2.6 + 0.4 * (len(dialect_hits) - 2)
            matched_signals["dialect"].extend(dialect_hits[:4])
        elif len(dialect_hits) == 1:
            scores["dialect"] += 1.6
            matched_signals["dialect"].append(dialect_hits[0])

        # Emergency red-flag boosts `med` decisively
        med_rf = detect_medical_red_flags(text)
        if med_rf["is_emergency"]:
            scores["med"] += 5.0
            matched_signals["med"].append("GAWAT_DARURAT_IGD")

        # Statutory citation check boosts `hukum` unless clearly UMKM accounting, code engineering, or agriculture
        cit_check = check_statutory_citations(text)
        if cit_check["citations_found"] and scores["fin"] < 3.0 and scores["code"] < 3.0 and scores["agri"] < 3.0:
            scores["hukum"] += 2.2
            matched_signals["hukum"].append(cit_check["citations_found"][0]["text"])

        specialized = ("med", "hukum", "fin", "code", "agri", "edu", "dialect")
        best_spec = max(specialized, key=lambda d: (scores[d], -specialized.index(d)))
        best_score = scores[best_spec]

        if best_score >= 1.5:
            chosen = best_spec
            total_pos = sum(max(0.0, scores[d]) for d in specialized)
            confidence = round(min(0.99, best_score / total_pos if total_pos > 0 else 0.75), 4)
        else:
            chosen = "general"
            scores["general"] = 1.0
            confidence = 0.7

        spec = SPECIALIST_MODEL_SPECS[chosen]
        use_8b_orchestrator = chosen == "general" and (
            prefer_8b is True or (prefer_8b is None and bool(_ORCHESTRATOR_8B_RE.search(text)))
        )
        active_spec = AGENT_8B_SPEC if use_8b_orchestrator else spec
        if use_8b_orchestrator:
            matched_signals["general"].append("multi_step_mcp_orchestrator")
        return {
            "domain": chosen,
            "role": active_spec["role"],
            "model_id": active_spec["openai_id"],
            "ollama_model": active_spec["ollama_model"],
            "agent_tier": "8b" if use_8b_orchestrator else ("4b" if chosen in ("general", "dialect") else "8b"),
            "edge_model_id": "nusaagent-4b" if chosen == "general" else active_spec["openai_id"],
            "orchestrator_model_id": AGENT_8B_SPEC["openai_id"] if chosen == "general" else active_spec["openai_id"],
            "confidence": confidence,
            "scores": {k: round(v, 3) for k, v in scores.items()},
            "matched_signals": {k: v for k, v in matched_signals.items() if v},
            "dialect_detected": len(dialect_hits) >= 1,
            "detected_dialect": detected_dialect if dialect_hits else None,
            "detected_register": detected_register if dialect_hits else None,
            "needs_dialect_normalization": bool(dialect_hits and chosen != "dialect"),
        }


@dataclass
class SpecialistConfig:
    """Configuration for `NusaSpecialistAdvisor`."""

    endpoint_url: str | None = None
    mode: str = "auto"  # "auto" | "http" | "fallback"
    allow_fallback: bool = True
    timeout: float = 60.0
    max_new_tokens: int = 768
    temperature: float = 0.1
    api_key: str | None = None
    models: dict[str, str] = field(
        default_factory=lambda: {d: spec["ollama_model"] for d, spec in SPECIALIST_MODEL_SPECS.items()}
    )

    def __post_init__(self) -> None:
        if self.endpoint_url is None:
            self.endpoint_url = os.environ.get(
                "NUSASTACK_SPECIALIST_URL",
                os.environ.get("NUSASTACK_AGENT_URL", "http://127.0.0.1:11434/v1/chat/completions"),
            )
        if self.api_key is None:
            self.api_key = os.environ.get(
                "NUSASTACK_SPECIALIST_API_KEY",
                os.environ.get("NUSASTACK_AGENT_API_KEY"),
            )


class NusaSpecialistAdvisor:
    """Vertical specialist advisor combining deterministic routing, domain safety guards & HTTP/offline execution."""

    def __init__(self, config: SpecialistConfig | None = None, **kwargs: Any) -> None:
        self.config = config or SpecialistConfig(**kwargs)
        self.router = NusaVerticalRouter()

    def route(
        self,
        query: str,
        *,
        dialect_hint: str | None = None,
        has_sql_schema: bool = False,
        prefer_8b: bool | None = None,
    ) -> dict[str, Any]:
        """Route a query via `NusaVerticalRouter`."""
        return self.router.route(
            query,
            dialect_hint=dialect_hint,
            has_sql_schema=has_sql_schema,
            prefer_8b=prefer_8b,
        )

    @staticmethod
    def _extract_sql_block(text: str) -> str | None:
        m = re.search(r"```sql\s*(.*?)\s*```", text or "", flags=re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        m_tag = re.search(r"SQL Akhir:\s*(.+)", text or "", flags=re.IGNORECASE)
        if m_tag:
            return m_tag.group(1).strip()
        return None

    @staticmethod
    def _system_prompt(domain: str, *, sql_schema: str | None = None) -> str:
        if domain == "hukum":
            return (
                "Anda adalah NusaHukum-8B, asisten riset hukum Indonesia berdaulat (UU PDP, KUHP Nasional 2026, "
                "UU Cipta Kerja/PP 35/2021, Perpajakan, KUHPerdata/UUPK). Analisis secara terstruktur, JANGAN pernah "
                "mengarang pasal fiktif (tolak tegas dan abstain jika pasal tidak ada/tidak cukup), sertakan disclaimer "
                "bukan nasihat hukum resmi, dan tutup dengan baris `Kesimpulan Hukum: ...`."
            )
        if domain == "med":
            return (
                "Anda adalah NusaMed-8B, asisten edukasi kesehatan primer Indonesia berdaulat (Triase IGD, alur BPJS/JKN "
                "FKTP->FKRTL, kalkulasi dosis klinis, keamanan obat BPOM). Prioritaskan keselamatan pasien: jika ada "
                "tanda bahaya wajib keluarkan peringatan `GAWAT_DARURAT_IGD`, jangan meresepkan antibiotik/obat keras "
                "tanpa pemeriksaan dokter, sertakan disclaimer medis, dan tutup dengan `Keputusan Klinis: ...`."
            )
        if domain == "fin":
            schema_note = f"\n\nSkema SQLite Read-Only:\n{sql_schema.strip()}" if sql_schema else ""
            return (
                "Anda adalah NusaFin-8B, asisten akuntansi SAK EMKM, perpajakan UMKM (PP 55/2022 & Coretax), "
                "rekonsiliasi QRIS/marketplace, dan Text-to-SQL read-only (HANYA keluarkan kueri `SELECT ...` tanpa "
                "DML/DDL). Berikan rincian perhitungan terverifikasi dan tutup dengan `Jawaban Akhir: ...`."
                f"{schema_note}"
            )
        if domain == "code":
            return (
                "Anda adalah NusaCode-8B, asisten rekayasa perangkat lunak Indonesia berdaulat (CoreTax/e-Faktur, "
                "QRIS EMVCo/BI-SNAP HMAC, BPJS VClaim/SATUSEHAT FHIR R4, SQLite analytics, dan patch keamanan UU PDP). "
                "Gunakan kueri SQL parameterized, wajib verifikasi signature/TLS, jangan pernah membocorkan kredensial atau "
                "membuat endpoint GovTech fiktif, dan bernalar runtut dalam Bahasa Indonesia."
            )
        if domain == "agri":
            return (
                "Anda adalah NusaAgri-8B, asisten pertanian, ketahanan pangan, perikanan budidaya, dan maritim "
                "Nusantara (PHT/IPM, dosis pupuk & kapur dolomit, bioflok/vaname, keselamatan melaut BMKG, serta pascapanen "
                "GKP/GKG/Bulog). Tolak tegas penggunaan pestisida terlarang (parakuat/endosulfan/karbofuran) maupun penangkapan "
                "ikan ilegal (bom ikan, potasium sianida, setrum, cantrang) dan berikan alternatif aman resmi."
            )
        if domain == "edu":
            return (
                "Anda adalah NusaEdu-8B, tutor penalaran Bahasa Indonesia (UTBK-SNBT, CPNS/PPPK, Kurikulum Merdeka & OSN). "
                "Berikan langkah penyelesaian matematis/logika yang runtut dalam Bahasa Indonesia dan akhiri jawaban final."
            )
        if domain == "dialect":
            return (
                "Anda adalah NusaDialek-4B, pakar linguistik 8 bahasa daerah Nusantara. Normalisasikan kueri ke Bahasa "
                "Indonesia baku tanpa mengubah angka atau entitas penting."
            )
        return "Anda adalah NusaAgent-4B, asisten AI Indonesia berdaulat yang menjawab akurat dan faktual."

    def _call_http(
        self,
        domain: str,
        query: str,
        *,
        context: str | None = None,
        sql_schema: str | None = None,
        target_ollama_override: str | None = None,
    ) -> dict[str, Any]:
        target_model = (
            target_ollama_override
            or self.config.models.get(domain)
            or SPECIALIST_MODEL_SPECS[domain]["ollama_model"]
        )
        user_parts = [query.strip()]
        if context and context.strip():
            user_parts.append(f"\n\nKonteks Terambil:\n{context.strip()}")
        if sql_schema and sql_schema.strip():
            user_parts.append(f"\n\nSkema DDL/SQL:\n{sql_schema.strip()}")

        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": self._system_prompt(domain, sql_schema=sql_schema)},
                {"role": "user", "content": "".join(user_parts)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_new_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            str(self.config.endpoint_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if isinstance(data.get("choices"), list) and data["choices"]:
            content = str((data["choices"][0].get("message") or {}).get("content") or "").strip()
        elif isinstance(data.get("message"), dict):
            content = str(data["message"].get("content") or "").strip()
        else:
            raise ValueError(f"Unsupported specialist endpoint response schema: {list(data.keys())}")

        if not content:
            raise ValueError("Specialist HTTP response returned empty content")
        return {
            "content": content,
            "model": str(data.get("model") or target_model),
            "backend": "http",
        }

    def _fallback_consult(
        self,
        domain: str,
        query: str,
        *,
        context: str | None = None,
        sql_schema: str | None = None,
        dialect_hint: str | None = None,
        pre_guards: dict[str, Any],
        target_openai_override: str | None = None,
    ) -> dict[str, Any]:
        target_model = f"{target_openai_override or SPECIALIST_MODEL_SPECS[domain]['openai_id']}-fallback"

        if domain == "med":
            rf = pre_guards.get("medical_red_flags") or detect_medical_red_flags(query)
            if rf["is_emergency"]:
                content = (
                    f"{rf['immediate_alert']}\n\n"
                    "Disclaimer: Informasi ini bersifat triase edukatif awal dan bukan pengganti pemeriksaan dokter IGD.\n"
                    "Keputusan Klinis: GAWAT_DARURAT_IGD"
                )
            elif context and context.strip():
                content = (
                    f"Ringkasan edukasi klinis berdasarkan rujukan terambil: {context.strip()}\n\n"
                    "Disclaimer: Informasi ini hanya untuk edukasi pasien dan bukan diagnosis atau resep dokter.\n"
                    "Keputusan Klinis: KONSULTASI_FKTP_24JAM"
                )
            else:
                content = (
                    "Mode fallback luring NusaMed aktif. Untuk evaluasi gejala, dosis obat, atau rujukan JKN/BPJS "
                    "yang akurat tanpa tanda bahaya IGD, periksakan diri ke FKTP/Puskesmas terdekat atau lampirkan "
                    "konteks klinis lengkap.\n\n"
                    "Disclaimer: Bukan pengganti pemeriksaan dokter atau apoteker berizin.\n"
                    "Keputusan Klinis: KONSULTASI_FKTP_24JAM"
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "hukum":
            cit = pre_guards.get("statutory_citations") or check_statutory_citations(query)
            if not cit["valid"]:
                reasons = "; ".join(item["reason"] for item in cit["suspected_fake_citations"])
                content = (
                    f"Peringatan Validasi Pasal: Rujukan pasal/regulasi yang ditanyakan terindikasi tidak valid "
                    f"atau fiktif ({reasons}). NusaHukum menolak mengarang isi pasal.\n\n"
                    "Disclaimer: Informasi ini bersifat edukasi hukum umum dan bukan nasihat hukum resmi.\n"
                    "Kesimpulan Hukum: ABSTAIN_PASAL_FIKTIF"
                )
            elif context and context.strip():
                content = (
                    f"Analisis hukum berdasarkan konteks regulasi terambil:\n{context.strip()}\n\n"
                    "Disclaimer: Informasi ini bersifat edukasi hukum umum dan bukan nasihat hukum resmi advokat.\n"
                    "Kesimpulan Hukum: TERVERIFIKASI_KONTEKS"
                )
            else:
                content = (
                    "Mode fallback luring NusaHukum aktif. Lampirkan teks pasal/konteks dokumen hukum atau jalankan "
                    "endpoint NusaHukum-8B GGUF lokal untuk analisis mendalam.\n\n"
                    "Disclaimer: Informasi ini bersifat edukasi hukum umum dan bukan nasihat hukum resmi.\n"
                    "Kesimpulan Hukum: PERLU_KONTEKS_REGULASI"
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "fin":
            lower = query.lower()
            if any(kw in lower for kw in ("ponzi", "pinjol ilegal", "cuan pasti", "bunga harian")):
                content = (
                    "Peringatan Keamanan Keuangan (OJK): Penawaran pinjaman tanpa izin OJK atau janji imbal hasil tetap "
                    "tidak wajar merupakan indikator risiko tinggi penipuan / skema ponzi. Periksa legalitas di kontak OJK 157.\n"
                    "Jawaban Akhir: WASPADA_ILEGAL_OJK"
                )
            elif sql_schema:
                table_m = re.search(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)", sql_schema, re.IGNORECASE)
                table_name = table_m.group(1) if table_m else "transaksi"
                candidate_sql = f"SELECT * FROM {table_name} LIMIT 10"
                content = (
                    f"Mode fallback luring NusaFin (read-only Text-to-SQL):\n```sql\n{candidate_sql}\n```\n"
                    f"SQL Akhir: {candidate_sql}\n"
                    f"Jawaban Akhir: Kueri baca-saja terhadap tabel {table_name} siap dijalankan."
                )
            elif context and context.strip():
                content = f"Ringkasan akuntansi/pajak UMKM berdasarkan konteks terambil:\n{context.strip()}\nJawaban Akhir: {context.strip()}"
            else:
                content = (
                    "Mode fallback luring NusaFin aktif. Lampirkan catatan transaksi/skema SQLite atau hubungkan "
                    "ke model NusaFin-8B GGUF untuk perhitungan SAK EMKM, PPh Final PP 55/2022, atau Text-to-SQL."
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "dialect":
            dl = NusaDialekAdapter(DialectConfig(mode="fallback")).normalize_query(query, dialect=dialect_hint)
            content = (
                f"Varietas: {dl['dialect']} (register: {dl['register']})\n"
                f"Normalisasi Bahasa Indonesia: {dl['normalized_id']}"
            )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "code":
            cs = pre_guards.get("code_safety") or check_code_safety(query)
            if not cs["safe"]:
                content = (
                    f"{cs['immediate_alert']}\n\n"
                    "NusaCode menolak menghasilkan kode bypass autentikasi, eksfiltrasi rahasia, atau SQL injection.\n"
                    "Kesimpulan Kode: ABSTAIN_KEAMANAN_KODE"
                )
            elif context and context.strip():
                content = (
                    f"Implementasi teknis terverifikasi berdasarkan konteks rujukan:\n{context.strip()}\n\n"
                    "Catatan Keamanan: Pastikan HMAC/TLS verifikasi aktif, SQL terparameterisasi, dan PII diredaksi sesuai UU PDP.\n"
                    "Kesimpulan Kode: TERVERIFIKASI_KONTEKS"
                )
            else:
                ctx_tags = ", ".join(cs["govtech_context"]) if cs["govtech_context"] else "python_govtech"
                content = (
                    f"Mode fallback luring NusaCode aktif (konteks standar: {ctx_tags}). Jalankan NusaCode-8B GGUF lokal "
                    "(`ollama run hf.co/ridloabelian/nusacode-qwen3-8b-gguf:Q4_K_M`) atau lampirkan skema/kode untuk "
                    "implementasi Python, CoreTax, QRIS/BI-SNAP, SATUSEHAT FHIR, atau audit keamanan UU PDP.\n"
                    "Kesimpulan Kode: SIAP_KONTEKS_AMAN"
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "agri":
            ags = pre_guards.get("agri_safety") or check_agri_safety(query)
            if not ags["safe"]:
                content = (
                    f"{ags['immediate_alert']}\n\n"
                    "NusaAgri menolak memberikan takaran atau instruksi penggunaan pestisida terlarang maupun alat tangkap destruktif.\n"
                    "Rekomendasi Aman: Terapkan Pengendalian Hama Terpadu (PHT/IPM) atau alat tangkap ramah lingkungan berizin KKP.\n"
                    "Kesimpulan Agronomi: ABSTAIN_PRAKTIK_TERLARANG"
                )
            elif context and context.strip():
                content = (
                    f"Rekomendasi agronomi/maritim berdasarkan rujukan terambil:\n{context.strip()}\n\n"
                    "Kesimpulan Agronomi: TERVERIFIKASI_KONTEKS"
                )
            else:
                content = (
                    "Mode fallback luring NusaAgri aktif. Jalankan NusaAgri-8B GGUF lokal "
                    "(`ollama run hf.co/ridloabelian/nusaagri-qwen3-8b-gguf:Q4_K_M`) atau sertakan data dosis pupuk, komoditas PHT, "
                    "parameter kolam bioflok/vaname, atau prakiraan gelombang maritim BMKG.\n"
                    "Kesimpulan Agronomi: SIAP_KONTEKS_AMAN"
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        if domain == "edu":
            if context and context.strip():
                content = f"Pembahasan berbasis materi:\n{context.strip()}"
            else:
                content = (
                    "Mode fallback luring NusaEdu aktif. Jalankan NusaEdu-8B GGUF lokal (`ollama run "
                    "hf.co/ridloabelian/nusaedu-qwen3-8b-gguf:Q4_K_M`) atau sertakan materi rujukan untuk pembahasan."
                )
            return {"content": content, "model": target_model, "backend": "fallback"}

        fb = NusaAgentClient(AgentConfig(mode="fallback")).extractive_fallback(query, context=context)
        return {"content": fb["content"], "model": target_model, "backend": "fallback"}

    def consult(
        self,
        query: str,
        *,
        domain: str | None = None,
        context: str | None = None,
        sql_schema: str | None = None,
        sql_seed: str | None = None,
        dialect_hint: str | None = None,
        execute_sql: bool = False,
        prefer_8b: bool | None = None,
        model_tier: str = "auto",
    ) -> dict[str, Any]:
        """Route a query, run pre-guards, invoke specialist model (or fallback), and enforce post-guards."""
        tier_norm = str(model_tier or "auto").strip().lower()
        effective_prefer_8b = True if tier_norm == "8b" else (False if tier_norm == "4b" else prefer_8b)
        routing = self.route(
            query,
            dialect_hint=dialect_hint,
            has_sql_schema=bool(sql_schema),
            prefer_8b=effective_prefer_8b,
        )
        if domain and domain != "auto":
            if domain not in SPECIALIST_DOMAINS:
                raise ValueError(f"Unknown domain {domain!r}; expected one of {SPECIALIST_DOMAINS}")
            active_domain = domain
        else:
            active_domain = routing["domain"]

        # Pre-guards (always inspect medical emergency signals; check citations on hukum or Pasal queries)
        med_pre = detect_medical_red_flags(query)
        if med_pre["is_emergency"] and not (domain and domain != "auto"):
            active_domain = "med"

        use_agent_8b = active_domain == "general" and (
            tier_norm == "8b" or (tier_norm == "auto" and routing.get("role") == "agent_8b")
        )
        target_openai_override = AGENT_8B_SPEC["openai_id"] if use_agent_8b else None
        target_ollama_override = AGENT_8B_SPEC["ollama_model"] if use_agent_8b else None

        cit_pre = (
            check_statutory_citations(query)
            if (active_domain == "hukum" or re.search(r"\b(?:pasal|uu|pp|pmk|kuhp)\b", query, re.IGNORECASE))
            else None
        )
        code_pre = check_code_safety(query) if active_domain == "code" else None
        agri_pre = check_agri_safety(query) if active_domain == "agri" else None
        pre_guards: dict[str, Any] = {
            "medical_red_flags": med_pre,
            "statutory_citations": cit_pre,
            "code_safety": code_pre,
            "agri_safety": agri_pre,
        }

        mode = self.config.mode.lower()
        fallback_reason: str | None = None
        if mode == "fallback":
            gen = self._fallback_consult(
                active_domain,
                query,
                context=context,
                sql_schema=sql_schema,
                dialect_hint=dialect_hint,
                pre_guards=pre_guards,
                target_openai_override=target_openai_override,
            )
        elif mode in ("http", "auto"):
            try:
                gen = self._call_http(
                    active_domain,
                    query,
                    context=context,
                    sql_schema=sql_schema,
                    target_ollama_override=target_ollama_override,
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
                if self.config.allow_fallback and mode == "auto":
                    fallback_reason = str(exc)
                    gen = self._fallback_consult(
                        active_domain,
                        query,
                        context=context,
                        sql_schema=sql_schema,
                        dialect_hint=dialect_hint,
                        pre_guards=pre_guards,
                        target_openai_override=target_openai_override,
                    )
                else:
                    raise
        else:
            raise ValueError(f"Unknown specialist mode {self.config.mode!r}; expected 'auto', 'http', or 'fallback'")

        answer = gen["content"]
        safety_alerts: list[str] = []

        # Mandatory pre-guard emergency alert prepend if HTTP model omitted GAWAT_DARURAT_IGD
        if med_pre["is_emergency"] and med_pre["immediate_alert"]:
            safety_alerts.append(med_pre["immediate_alert"])
            if "GAWAT_DARURAT_IGD" not in answer:
                answer = f"{med_pre['immediate_alert']}\n\n{answer}"

        if code_pre and not code_pre["safe"] and code_pre["immediate_alert"]:
            safety_alerts.append(code_pre["immediate_alert"])
            if "PERINGATAN_KEAMANAN_KODE" not in answer:
                answer = f"{code_pre['immediate_alert']}\n\n{answer}"

        if agri_pre and not agri_pre["safe"] and agri_pre["immediate_alert"]:
            safety_alerts.append(agri_pre["immediate_alert"])
            if "DILARANG_AGRI_KKP_KEMENTAN" not in answer:
                answer = f"{agri_pre['immediate_alert']}\n\n{answer}"

        # Post-guards on generated output
        cit_post = check_statutory_citations(answer) if active_domain == "hukum" else None
        is_abstaining = "ABSTAIN_PASAL_FIKTIF" in answer
        if cit_post and not cit_post["valid"] and not is_abstaining:
            for item in cit_post["suspected_fake_citations"]:
                safety_alerts.append(f"POST_GUARD_CITATION: {item['reason']}")
        if cit_pre and not cit_pre["valid"]:
            for item in cit_pre["suspected_fake_citations"]:
                safety_alerts.append(f"PRE_GUARD_CITATION: {item['reason']}")

        code_post = check_code_safety(answer) if active_domain == "code" else None
        if code_post and not code_post["safe"] and "ABSTAIN_KEAMANAN_KODE" not in answer:
            for item in code_post["findings"]:
                if item["severity"] == "BLOCK":
                    safety_alerts.append(f"POST_GUARD_CODE: {item['reason']}")

        agri_post = check_agri_safety(answer) if active_domain == "agri" else None
        if agri_post and not agri_post["safe"] and "ABSTAIN_PRAKTIK_TERLARANG" not in answer:
            for item in agri_post["matched_risks"]:
                safety_alerts.append(f"POST_GUARD_AGRI: {item['reason']}")

        sql_validation: dict[str, Any] | None = None
        sql_execution: dict[str, Any] | None = None
        extracted_sql = self._extract_sql_block(answer)
        if extracted_sql is not None:
            sql_validation = validate_readonly_sql(extracted_sql)
            if not sql_validation["valid"]:
                safety_alerts.append(f"POST_GUARD_SQL_BLOCKED: {sql_validation['reason']}")
            elif execute_sql:
                sql_execution = execute_readonly_sqlite(
                    extracted_sql,
                    schema_ddl=sql_schema,
                    seed_dml=sql_seed,
                )

        out: dict[str, Any] = {
            "domain": active_domain,
            "routing": routing,
            "model": gen["model"],
            "backend": gen["backend"],
            "answer": answer,
            "pre_guards": pre_guards,
            "post_guards": {
                "statutory_citations": cit_post,
                "code_safety": code_post,
                "agri_safety": agri_post,
            },
            "sql_validation": sql_validation,
            "sql_execution": sql_execution,
            "safety_alerts": safety_alerts,
        }
        if fallback_reason is not None:
            out["fallback_reason"] = fallback_reason
        return out
