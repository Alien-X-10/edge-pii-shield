"""Deterministic synthetic noisy-chat, Indian-context, and hard-negative generator.

All names, identifiers, phone numbers, tax/bank codes, cards, emails, addresses,
and API keys generated here are strictly fictional placeholder data constructed
for model training and evaluation only. Never uses real personal identifiers.
"""

from __future__ import annotations

import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from kaggle.data_pipeline import UnifiedRecord  # noqa: E402

_FIRST_NAMES = (
    "Aarav", "Meera", "Rohan", "Ananya", "Karthik", "Divya", "Vikram", "Priya",
    "Siddharth", "Kavya", "Arjun", "Sneha", "Rahul", "Pooja", "Aditya", "Nikita",
    "Harsh", "Isha", "Neha", "Pranav", "Tanvi", "Kunal", "Riya", "Varun",
    "Elena", "Marcus", "Sophia", "Liam", "Maya", "Noah",
)
_LAST_NAMES = (
    "Kulkarni", "Nair", "Deshmukh", "Menon", "Iyer", "Reddy", "Patel", "Gupta",
    "Bose", "Joshi", "Kapoor", "Verma", "Sharma", "Das", "Rao", "Pillai",
    "Choudhary", "Banerjee", "Shetty", "Malhotra", "Carter", "Brooks", "Chen",
    "Nguyen", "Patterson",
)
_EMAIL_DOMAINS = (
    "example.com", "example.org", "example.net", "demo.test", "mail.example.com",
)
_ORGS = (
    "Northwind Logistics", "Kaveri Cloud Labs", "Deccan FinTech Demo",
    "Solstice Health Systems", "Vindhya Payments Pvt Ltd", "Apex Retail Sandbox",
    "BlueRiver Diagnostics", "Monsoon Analytics", "Cedar Care Clinic",
    "Banyan Tech Solutions", "Horizon Billing Demo", "Nimbus Infra Lab",
)
_ADDRESSES = (
    "Flat 4B Maple Demo Residency, Sector 9, Pune 411000",
    "221 Test Enclave, Indiranagar, Bengaluru 560000",
    "18 Sample Park Road, Banjara Hills, Hyderabad 500000",
    "7C Lotus Mock Heights, Andheri West, Mumbai 400000",
    "42 Demo Avenue, Koramangala 4th Block, Bengaluru 560000",
    "109 Placeholder Nagar, Salt Lake, Kolkata 700000",
    "14 Mock Lane, Suite 300, Austin TX 78700",
    "88 Fictional Crescent, Anna Nagar, Chennai 600000",
)
_CONDITIONS = (
    "type 2 diabetes", "mild asthma", "seasonal allergic rhinitis",
    "hypertension", "migraine episodes", "iron deficiency anemia",
    "chronic back pain", "hypothyroidism",
)
_MEDICATIONS = (
    "metformin 500mg", "salbutamol inhaler", "cetirizine 10mg",
    "amlodipine 5mg", "ibuprofen 400mg", "levothyroxine 50mcg",
)
_BLOOD_GROUPS = ("O+", "A+", "B+", "AB+", "O-", "A-")
_PAN_PREFIXES = ("DEMOP", "TESTK", "FAKEA", "MOCKB", "SMPLP")
_IFSC_PREFIXES = ("DEMO", "TEST", "FAKE", "MOCK")
_CARD_PREFIXES = ("411111", "424242", "400000")
_UPI_HANDLES = ("okdemo", "testupi", "mockbank", "demopay")
_SLACK_CHANNELS = ("#ops-billing", "#support-in", "#backend-alerts", "#care-desk", "#deployments")

_ORDER_IDS = (
    "ORD-2026-44812", "ORD-2026-19034", "INV-2026-1093", "INV-2025-8821",
    "TKT-88341", "PO-551029", "REQ-120045", "BUG-4102", "PR-918", "JOB-7021",
)
_VERSIONS = (
    "v2.14.3", "v1.0.0-rc2", "v3.8.1", "v0.9.4", "2.1.0", "3.11.9", "1.2.3.4.5",
)
_DATES = (
    "2026-12-25", "2026-11-04", "2026-08-19", "2025-03-14", "15 Dec 2026", "02 Jan 2027",
)
_TIMES = ("09:15 IST", "14:35:22 UTC", "18:45 IST", "23:59 UTC", "07:05 IST")
_PUBLIC_TECH = (
    "Kubernetes", "PostgreSQL", "FastAPI", "ONNX Runtime", "GitHub Actions",
    "Python", "Linux", "Apache Kafka", "Docker", "OpenTelemetry",
)
_PUBLIC_COMPANIES = (
    "Google", "Microsoft", "NVIDIA", "Amazon", "Apple", "Cloudflare", "Mozilla",
)
_SERVICES = (
    "auth-gateway", "edge-proxy", "billing-worker", "search-indexer",
    "checkout-api", "pdf-renderer", "metrics-collector",
)
_REGIONS = ("ap-south-1", "us-east-1", "eu-west-1", "asia-south2")
_ALPHANUM = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789"


class _SpanBuilder:
    """Builds text sequentially while tracking exact character offsets for spans."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._spans: list[tuple[int, int, str]] = []
        self._cursor = 0

    def add(self, text: str) -> _SpanBuilder:
        if text:
            self._parts.append(text)
            self._cursor += len(text)
        return self

    def entity(self, text: str, label: str) -> _SpanBuilder:
        if text:
            start = self._cursor
            self._parts.append(text)
            self._cursor += len(text)
            self._spans.append((start, self._cursor, label))
        return self

    def build(self, *, source: str, split_group: str) -> UnifiedRecord:
        return UnifiedRecord(
            text="".join(self._parts),
            spans=list(self._spans),
            source=source,
            split_group=split_group,
        )


def _compute_luhn_digit(partial: str) -> str:
    """Return the check digit that makes ``partial + check_digit`` Luhn-valid."""
    digits = [ord(ch) - 48 for ch in reversed(partial)]
    total = 0
    for idx, num in enumerate(digits):
        if idx % 2 == 0:
            doubled = num * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += num
    return str((10 - (total % 10)) % 10)


def _rand_name(rng: random.Random) -> tuple[str, str, str]:
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    full = f"{first} {last}"
    if rng.random() < 0.45:
        full = full.lower()
    return first, last, full


def _rand_email(rng: random.Random, first: str, last: str) -> str:
    sep = rng.choice((".", "_", ""))
    suffix = str(rng.randint(10, 99)) if rng.random() < 0.4 else ""
    domain = rng.choice(_EMAIL_DOMAINS)
    return f"{first.lower()}{sep}{last.lower()}{suffix}@{domain}"


def _rand_phone(rng: random.Random) -> str:
    style = rng.choice(("in_plus", "in_plain", "in_zero", "us_fmt", "uk_fmt"))
    tail5 = f"{rng.randint(10000, 99999)}"
    if style == "in_plus":
        return f"+91 90000 {tail5}"
    if style == "in_plain":
        return f"90000{tail5}"
    if style == "in_zero":
        return f"090000{tail5}"
    if style == "us_fmt":
        return f"+1 (555) 01{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
    return f"+44 20 7946 0{rng.randint(100, 999)}"


def _rand_pan(rng: random.Random) -> str:
    prefix = rng.choice(_PAN_PREFIXES)
    digits = f"{rng.randint(1000, 9999)}"
    suffix = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
    return f"{prefix}{digits}{suffix}"


def _rand_synthetic_aadhaar(rng: random.Random) -> str:
    # Real Aadhaar numbers never begin with 0 or 1; prefixing with 0000 prevents collisions.
    block2 = f"{rng.randint(1000, 9999)}"
    block3 = f"{rng.randint(1000, 9999)}"
    sep = rng.choice((" ", "-"))
    return f"0000{sep}{block2}{sep}{block3}"


def _rand_ifsc(rng: random.Random) -> str:
    return f"{rng.choice(_IFSC_PREFIXES)}0{rng.randint(100000, 999999)}"


def _rand_test_card(rng: random.Random) -> str:
    prefix = rng.choice(_CARD_PREFIXES)
    body = prefix + "".join(str(rng.randint(0, 9)) for _ in range(9))
    full = body + _compute_luhn_digit(body)
    sep = rng.choice((" ", "-", ""))
    if not sep:
        return full
    return sep.join(full[i : i + 4] for i in range(0, 16, 4))


def _rand_upi(rng: random.Random, first: str, last: str) -> str:
    tag = f"{first.lower()}.{last.lower()}" if rng.random() < 0.6 else (
        f"{first.lower()}{rng.randint(10, 99)}"
    )
    return f"{tag}@{rng.choice(_UPI_HANDLES)}"


def _rand_bank_acct(rng: random.Random) -> str:
    return "0000" + "".join(str(rng.randint(0, 9)) for _ in range(8))


def _rand_ipv4_test(rng: random.Random) -> str:
    # RFC 5737 TEST-NET ranges reserved strictly for documentation/examples.
    prefix = rng.choice(("192.0.2", "198.51.100", "203.0.113"))
    return f"{prefix}.{rng.randint(1, 254)}"


def _rand_secret(rng: random.Random) -> str:
    kind = rng.choice(("api", "jwt", "gh", "aws", "password", "bearer"))
    rand_tail = "".join(rng.choice(_ALPHANUM) for _ in range(22))
    if kind == "api":
        return "sk-" + "test-" + "ExampleFake" + rand_tail
    if kind == "jwt":
        sig = "".join(rng.choice(_ALPHANUM) for _ in range(18))
        return "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiJmYWtlLXVzZXIifQ" + "." + sig
    if kind == "gh":
        return "ghp_" + "ExampleFake" + rand_tail
    if kind == "aws":
        return "AKIA" + "DEMO" + "".join(rng.choice("0123456789ABCDEF") for _ in range(12))
    if kind == "bearer":
        return "tok_" + "fake_bearer_" + rand_tail
    return f"DemoPass#{rng.randint(1000, 9999)}!"


def _rand_medical_note(rng: random.Random) -> tuple[str, str, str]:
    mrn = f"MRN-DEMO-{rng.randint(1000, 9999)}"
    cond = rng.choice(_CONDITIONS)
    med = rng.choice(_MEDICATIONS)
    return mrn, cond, med


def _maybe_org(rng: random.Random) -> str:
    org = rng.choice(_ORGS)
    return org.lower() if rng.random() < 0.35 else org


def _chat_templates() -> list[tuple[str, Callable[[random.Random], _SpanBuilder]]]:
    """Return 24 diverse WhatsApp/Slack/Hinglish synthetic templates."""

    def t01(r: random.Random) -> _SpanBuilder:
        f, la, full = _rand_name(r)
        return (
            _SpanBuilder().add("bhai ").entity(full, "PERSON")
            .add(" ko mail bhej dena ").entity(_rand_email(r, f, la), "EMAIL")
            .add(" urgent h")
        )

    def t02(r: random.Random) -> _SpanBuilder:
        f, la, full = _rand_name(r)
        return (
            _SpanBuilder().add("hey ").entity(full, "PERSON")
            .add(" pls call on ").entity(_rand_phone(r), "PHONE")
            .add(" kal subah 10 baje")
        )

    def t03(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("kyc pending yaar pan ").entity(_rand_pan(r), "GOV_ID")
            .add(" aur ifsc ").entity(_rand_ifsc(r), "FINANCIAL")
            .add(" forward kar do")
        )

    def t04(r: random.Random) -> _SpanBuilder:
        f, la, full = _rand_name(r)
        return (
            _SpanBuilder().add(f"{r.choice(_SLACK_CHANNELS)} ").entity(full, "PERSON")
            .add(" from ").entity(_maybe_org(r), "ORG")
            .add(" pinged ").entity(_rand_email(r, f, la), "EMAIL")
        )

    def t05(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("card decline ho raha h test card ")
            .entity(_rand_test_card(r), "FINANCIAL")
            .add(" check karo ")
            .entity(_rand_phone(r), "PHONE")
        )

    def t06(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("bhai courier address note kar ").entity(full, "PERSON")
            .add(" ").entity(r.choice(_ADDRESSES), "ADDRESS")
            .add(" landmark ke paas")
        )

    def t07(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("staging server ").entity(_rand_ipv4_test(r), "ADDRESS")
            .add(" pe token rotate karo ").entity(_rand_secret(r), "SECRET_KEY")
        )

    def t08(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        mrn, cond, med = _rand_medical_note(r)
        return (
            _SpanBuilder().add("patient ").entity(full, "PERSON")
            .add(" ").entity(mrn, "MEDICAL")
            .add(" diagnosed with ").entity(cond, "MEDICAL")
            .add(" taking ").entity(med, "MEDICAL")
        )

    def t09(r: random.Random) -> _SpanBuilder:
        f, la, _ = _rand_name(r)
        return (
            _SpanBuilder().add("upi pe bhej de ").entity(_rand_upi(r, f, la), "FINANCIAL")
            .add(" ya acct ").entity(_rand_bank_acct(r), "FINANCIAL")
            .add(" ifsc ").entity(_rand_ifsc(r), "FINANCIAL")
        )

    def t10(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("aadhaar demo id ").entity(_rand_synthetic_aadhaar(r), "GOV_ID")
            .add(" linked to ").entity(full, "PERSON")
            .add(" no ").entity(_rand_phone(r), "PHONE")
        )

    def t11(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("env leak hua lagta h ").entity(_rand_secret(r), "SECRET_KEY")
            .add(" repo ").entity(_maybe_org(r), "ORG")
            .add(" me revoke pls")
        )

    def t12(r: random.Random) -> _SpanBuilder:
        f, la, full = _rand_name(r)
        return (
            _SpanBuilder().add("hi team reach ").entity(full, "PERSON")
            .add(" at ").entity(_rand_email(r, f, la), "EMAIL")
            .add(" or ").entity(_rand_phone(r), "PHONE")
            .add(" thx")
        )

    def t13(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("doctor ne ").entity(r.choice(_MEDICATIONS), "MEDICAL")
            .add(" likha h for ").entity(r.choice(_CONDITIONS), "MEDICAL")
            .add(" blood group ").entity(r.choice(_BLOOD_GROUPS), "MEDICAL")
        )

    def t14(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("onboarding doc: ").entity(full, "PERSON")
            .add(" pan ").entity(_rand_pan(r), "GOV_ID")
            .add(" org ").entity(_maybe_org(r), "ORG")
            .add(" addr ").entity(r.choice(_ADDRESSES), "ADDRESS")
        )

    def t15(r: random.Random) -> _SpanBuilder:
        f, la, _ = _rand_name(r)
        return (
            _SpanBuilder().add("pls check refund status card ")
            .entity(_rand_test_card(r), "FINANCIAL")
            .add(" mail ").entity(_rand_email(r, f, la), "EMAIL")
            .add(" abhi tak nahi aaya")
        )

    def t16(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("vpn whitelist ip ").entity(_rand_ipv4_test(r), "ADDRESS")
            .add(" for ").entity(_maybe_org(r), "ORG")
            .add(" temporary pass ").entity(_rand_secret(r), "SECRET_KEY")
        )

    def t17(r: random.Random) -> _SpanBuilder:
        f, la, full = _rand_name(r)
        mrn, cond, _ = _rand_medical_note(r)
        return (
            _SpanBuilder().add("report bhej raha hu ").entity(mrn, "MEDICAL")
            .add(" ").entity(full, "PERSON")
            .add(" ").entity(cond, "MEDICAL")
            .add(" ").entity(_rand_email(r, f, la), "EMAIL")
        )

    def t18(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("us client ").entity(full, "PERSON")
            .add(" ssn ").entity(f"123-45-{r.randint(1000, 9999)}", "GOV_ID")
            .add(" ph ").entity(f"+1 (555) 01{r.randint(10, 99)}-{r.randint(1000, 9999)}", "PHONE")
        )

    def t19(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("@channel ").entity(full, "PERSON")
            .add(" ka login pwd reset hua ").entity(_rand_secret(r), "SECRET_KEY")
            .add(" mat share karna")
        )

    def t20(r: random.Random) -> _SpanBuilder:
        return (
            _SpanBuilder().add("salary account update acct ")
            .entity(_rand_bank_acct(r), "FINANCIAL")
            .add(" ifsc ").entity(_rand_ifsc(r), "FINANCIAL")
            .add(" company ").entity(_maybe_org(r), "ORG")
        )

    def t21(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        return (
            _SpanBuilder().add("delivery guy bol raha h ").entity(r.choice(_ADDRESSES), "ADDRESS")
            .add(" pe ").entity(full, "PERSON")
            .add(" unavailable call ").entity(_rand_phone(r), "PHONE")
        )

    def t22(r: random.Random) -> _SpanBuilder:
        f, la, _ = _rand_name(r)
        return (
            _SpanBuilder().add("tax form me ").entity(_rand_pan(r), "GOV_ID")
            .add(" aur ").entity(_rand_synthetic_aadhaar(r), "GOV_ID")
            .add(" verify karke ").entity(_rand_email(r, f, la), "EMAIL")
            .add(" pe dal do")
        )

    def t23(r: random.Random) -> _SpanBuilder:
        _f, _la, full = _rand_name(r)
        _, cond, med = _rand_medical_note(r)
        return (
            _SpanBuilder().add("clinic follow up ").entity(_maybe_org(r), "ORG")
            .add(" ").entity(full, "PERSON")
            .add(" ").entity(cond, "MEDICAL")
            .add(" med ").entity(med, "MEDICAL")
            .add(" call ").entity(_rand_phone(r), "PHONE")
        )

    def t24(r: random.Random) -> _SpanBuilder:
        f, la, _ = _rand_name(r)
        return (
            _SpanBuilder().add("quick debug host ").entity(_rand_ipv4_test(r), "ADDRESS")
            .add(" bearer ").entity(_rand_secret(r), "SECRET_KEY")
            .add(" notify ").entity(_rand_upi(r, f, la), "FINANCIAL")
        )

    return [
        ("t01_hinglish_email", t01),
        ("t02_hinglish_phone", t02),
        ("t03_kyc_pan_ifsc", t03),
        ("t04_slack_org_email", t04),
        ("t05_card_decline", t05),
        ("t06_courier_address", t06),
        ("t07_staging_ip_secret", t07),
        ("t08_patient_mrn_med", t08),
        ("t09_upi_acct_ifsc", t09),
        ("t10_aadhaar_phone", t10),
        ("t11_secret_leak_org", t11),
        ("t12_team_contact", t12),
        ("t13_prescription_note", t13),
        ("t14_onboarding_bundle", t14),
        ("t15_refund_card_email", t15),
        ("t16_vpn_ip_pass", t16),
        ("t17_medical_report_mail", t17),
        ("t18_us_client_ssn", t18),
        ("t19_channel_pwd_reset", t19),
        ("t20_salary_bank_org", t20),
        ("t21_delivery_miss", t21),
        ("t22_tax_form_ids", t22),
        ("t23_clinic_followup", t23),
        ("t24_debug_ip_bearer_upi", t24),
    ]


def _hard_negative_templates() -> list[tuple[str, Callable[[random.Random], str]]]:
    """Return 16 templates containing zero PII (order IDs, versions, dates, logs, tech)."""
    return [
        (
            "hn01_order_shipped",
            lambda r: (
                f"Order {r.choice(_ORDER_IDS)} shipped on {r.choice(_DATES)} "
                f"via standard parcel tier; ETA 3 business days."
            ),
        ),
        (
            "hn02_release_notes",
            lambda r: (
                f"Deployed {r.choice(_SERVICES)} {r.choice(_VERSIONS)} to "
                f"{r.choice(_REGIONS)} at {r.choice(_TIMES)} with zero restarts."
            ),
        ),
        (
            "hn03_k8s_health",
            lambda r: (
                f"INFO [{r.choice(_DATES)} {r.choice(_TIMES)}] pod/{r.choice(_SERVICES)} "
                f"status=healthy latency_p95={r.randint(8, 45)}.{r.randint(0, 9)}ms"
            ),
        ),
        (
            "hn04_python_upgrade",
            lambda r: (
                f"Please upgrade {r.choice(_PUBLIC_TECH)} to {r.choice(_VERSIONS)} "
                f"before the {r.choice(_DATES)} maintenance window."
            ),
        ),
        (
            "hn05_http_status",
            lambda r: (
                f"WARN upstream returned HTTP {r.choice((429, 502, 503, 504))} for "
                f"request {r.choice(_ORDER_IDS)} after {r.randint(100, 950)}ms."
            ),
        ),
        (
            "hn06_public_benchmark",
            lambda r: (
                f"Benchmarked {r.choice(_PUBLIC_TECH)} against {r.choice(_PUBLIC_COMPANIES)} "
                f"docs on {r.choice(_DATES)} using batch size {r.choice((8, 16, 32))}."
            ),
        ),
        (
            "hn07_invoice_total",
            lambda r: (
                f"Invoice {r.choice(_ORDER_IDS)} total is INR {r.randint(100, 9999)}.00 "
                f"due by {r.choice(_DATES)} under SKU-404-{r.randint(10, 99)}."
            ),
        ),
        (
            "hn08_build_pipeline",
            lambda r: (
                f"CI build #{r.randint(1000, 9999)} passed on {r.choice(_PUBLIC_TECH)} "
                f"version {r.choice(_VERSIONS)} in {r.randint(25, 180)}s."
            ),
        ),
        (
            "hn09_schema_version",
            lambda r: (
                f"Database migration {r.choice(_VERSIONS)} completed cleanly; "
                f"rows_scanned={r.randint(1000, 50000)} duration_ms={r.randint(120, 900)}."
            ),
        ),
        (
            "hn10_public_company_news",
            lambda r: (
                f"{r.choice(_PUBLIC_COMPANIES)} announced open weights compatibility "
                f"with {r.choice(_PUBLIC_TECH)} {r.choice(_VERSIONS)} on {r.choice(_DATES)}."
            ),
        ),
        (
            "hn11_cache_metrics",
            lambda r: (
                f"DEBUG cache_hit_ratio=0.{r.randint(70, 99)} mem_mb={r.randint(120, 950)} "
                f"service={r.choice(_SERVICES)} region={r.choice(_REGIONS)}."
            ),
        ),
        (
            "hn12_ticket_triage",
            lambda r: (
                f"Ticket {r.choice(_ORDER_IDS)} triaged as P2 regression introduced in "
                f"tag {r.choice(_VERSIONS)}; rollback scheduled {r.choice(_TIMES)}."
            ),
        ),
        (
            "hn13_version_tuple",
            lambda r: (
                f"Compatibility matrix checked for protocol 1.2.3.4.5 and SDK "
                f"{r.choice(_VERSIONS)} on {r.choice(_DATES)}."
            ),
        ),
        (
            "hn14_hinglish_non_pii",
            lambda r: (
                f"bhai build {r.choice(_VERSIONS)} green ho gaya h ticket "
                f"{r.choice(_ORDER_IDS)} close kar dena {r.choice(_DATES)} tak."
            ),
        ),
        (
            "hn15_gpu_telemetry",
            lambda r: (
                f"METRIC gpu_util={r.randint(55, 98)}% vram_gb={r.randint(6, 15)}.2 "
                f"step={r.randint(100, 4500)} epoch={r.randint(1, 3)}."
            ),
        ),
        (
            "hn16_changelog_entry",
            lambda r: (
                f"Changelog {r.choice(_VERSIONS)} ({r.choice(_DATES)}): fixed flaky retry "
                f"logic in {r.choice(_SERVICES)} powered by {r.choice(_PUBLIC_TECH)}."
            ),
        ),
    ]


def generate_noisy_chat_records(
    count: int = 2500,
    *,
    seed: int = 42,
) -> list[UnifiedRecord]:
    """Generate deterministic messy WhatsApp/Slack/Hinglish synthetic PII records."""
    if count < 0:
        raise ValueError("count must be non-negative.")
    rng = random.Random(seed)
    templates = _chat_templates()
    records: list[UnifiedRecord] = []

    for idx in range(count):
        template_id, builder_fn = templates[idx % len(templates)]
        builder = builder_fn(rng)
        record = builder.build(
            source="synthetic_noisy_chat",
            split_group=f"synth_chat:{template_id}",
        )
        # Light organic chat jitter outside spans (keeps all span offsets valid).
        if rng.random() < 0.3:
            record = inject_char_noise(
                record,
                rng=rng,
                case_prob=0.2,
                whitespace_prob=0.15,
                typo_prob=0.05,
            )
        records.append(record)

    return records


def generate_hard_negative_records(
    count: int = 1000,
    *,
    seed: int = 42,
) -> list[UnifiedRecord]:
    """Generate deterministic non-PII hard-negative sentences (``spans=[]``)."""
    if count < 0:
        raise ValueError("count must be non-negative.")
    rng = random.Random(seed)
    templates = _hard_negative_templates()
    records: list[UnifiedRecord] = []

    for idx in range(count):
        template_id, text_fn = templates[idx % len(templates)]
        text = text_fn(rng)
        records.append(
            UnifiedRecord(
                text=text,
                spans=[],
                source="synthetic_hard_negative",
                split_group=f"synth_hn:{template_id}",
            )
        )

    return records


def _safe_case_transform(text: str, mode: str) -> str:
    """Apply casing only when every character preserves length 1:1."""
    if mode == "lower":
        out = text.lower()
    elif mode == "upper":
        out = text.upper()
    else:
        return text
    return out if len(out) == len(text) else text


def _apply_outside_noise(
    segment: str,
    rng: random.Random,
    *,
    case_prob: float,
    whitespace_prob: float,
    typo_prob: float,
) -> str:
    if not segment:
        return segment

    out = segment
    if rng.random() < case_prob:
        out = _safe_case_transform(out, rng.choice(("lower", "upper")))

    if rng.random() < whitespace_prob:
        chars: list[str] = []
        for ch in out:
            if ch == " " and rng.random() < 0.35:
                chars.append("  ")
            else:
                chars.append(ch)
        out = "".join(chars)

    if rng.random() < typo_prob and len(out) >= 4:
        words = out.split(" ")
        mutated: list[str] = []
        swapped = False
        for word in words:
            if not swapped and len(word) >= 4 and word.isalpha():
                pos = rng.randint(1, len(word) - 2)
                if word[pos] != word[pos + 1]:
                    word = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
                else:
                    word = word[:pos] + word[pos:] + word[pos]
                swapped = True
            mutated.append(word)
        out = " ".join(mutated)

    return out


def inject_char_noise(
    record: UnifiedRecord,
    *,
    rng: random.Random,
    case_prob: float = 0.25,
    whitespace_prob: float = 0.2,
    typo_prob: float = 0.08,
) -> UnifiedRecord:
    """Inject casing, whitespace, and typo noise outside spans while tracking offsets.

    Inside spans, only length-preserving casing changes may occur; typos and
    whitespace jitter are strictly confined to non-span segments so ground-truth
    entities remain intact and offsets stay exact.
    """
    text = record.text
    sorted_spans = sorted(record.spans, key=lambda s: (s[0], s[1], s[2]))
    parts: list[str] = []
    new_spans: list[tuple[int, int, str]] = []
    prev_end = 0
    cursor = 0

    for start, end, label in sorted_spans:
        if start < prev_end or end > len(text) or end <= start:
            continue
        outside = text[prev_end:start]
        noisy_outside = _apply_outside_noise(
            outside,
            rng,
            case_prob=case_prob,
            whitespace_prob=whitespace_prob,
            typo_prob=typo_prob,
        )
        parts.append(noisy_outside)
        cursor += len(noisy_outside)

        span_text = text[start:end]
        if rng.random() < case_prob:
            span_text = _safe_case_transform(span_text, "lower")
        new_start = cursor
        parts.append(span_text)
        cursor += len(span_text)
        new_spans.append((new_start, cursor, label))
        prev_end = end

    tail = _apply_outside_noise(
        text[prev_end:],
        rng,
        case_prob=case_prob,
        whitespace_prob=whitespace_prob,
        typo_prob=typo_prob,
    )
    parts.append(tail)

    return UnifiedRecord(
        text="".join(parts),
        spans=new_spans,
        source=record.source,
        split_group=record.split_group,
    )


def build_noisy_stress_split(
    records: Sequence[UnifiedRecord],
    *,
    seed: int = 42,
    case_prob: float = 0.35,
    whitespace_prob: float = 0.25,
    typo_prob: float = 0.12,
) -> list[UnifiedRecord]:
    """Build a dedicated noisy stress-test split from held-out records."""
    rng = random.Random(seed)
    stressed: list[UnifiedRecord] = []
    for rec in records:
        noisy = inject_char_noise(
            rec,
            rng=rng,
            case_prob=case_prob,
            whitespace_prob=whitespace_prob,
            typo_prob=typo_prob,
        )
        stressed.append(
            UnifiedRecord(
                text=noisy.text,
                spans=noisy.spans,
                source=f"{rec.source}_noisy_stress",
                split_group=rec.split_group,
            )
        )
    return stressed


def build_synthetic_datasets(
    *,
    num_noisy_chat: int = 2500,
    num_hard_negatives: int = 1000,
    seed: int = 42,
) -> list[UnifiedRecord]:
    """Generate combined synthetic noisy-chat and hard-negative records."""
    chats = generate_noisy_chat_records(num_noisy_chat, seed=seed)
    negatives = generate_hard_negative_records(num_hard_negatives, seed=seed + 101)
    return [*chats, *negatives]
