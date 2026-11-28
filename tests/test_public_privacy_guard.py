"""Public repository privacy and holdout-protection guard.

Walks the entire public repository and asserts zero private runner identifiers,
local filesystem paths, secret keys, or holdout coordinates/sequences.
Public author attribution ("Jacob Vogan" / "jvogan") is explicitly allowed.
"""

import hashlib
import json
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", ".ruff_cache", ".pytest_cache"})
TEXT_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".toml",
        ".cff",
        ".yml",
        ".yaml",
        ".html",
        ".css",
        ".js",
        ".sh",
        ".pdb",
        ".svg",
        "",
    }
)

# Generic structural hygiene patterns (disclose no private identifiers).
GENERIC_PATTERNS = (
    ("users_dir", re.compile(r"/[U]sers/")),
    ("volumes_dir", re.compile(r"/[V]olumes/")),
    ("win_users_dir", re.compile(r"[C]:\\[U]sers\\", re.IGNORECASE)),
    ("holdout_zip", re.compile(r"[t]argets\.zip", re.IGNORECASE)),
    ("api_cap_note", re.compile(r"65,53[36]")),
    ("secret_key_prefix", re.compile(r"[s]k-[A-Za-z0-9]{20,}")),
    ("remote_entity_id", re.compile(r"\b(?:ap|vo|wk|ta)-[A-Za-z0-9]{12,}\b")),
)

GUARD_SALT = b"trace2fold-public-guard-v1:"
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{3,}")
# One-way salted SHA-256 digests of forbidden internal tokens.
FORBIDDEN_TOKEN_HASHES = frozenset(
    {
        "053d231ddd9d9df785dd86d6e2ead26a17c0dfbafdb2d239d005bc779a609dc1",
        "0c67703dfd4a27ccde0707cd15d21314a57e20fa6e34376c814bd32f3576c16b",
        "1928a10235fffa725e48760a0aa7043a14ec8e1c7ba032c7bb94694a3405f0a9",
        "2069d001d25cc30dd236a65c0275aa340d551a8a3043c36f953ec6e7c717f9b3",
        "22bfea8e168fb01b2357565d4bb6e4e9e6b3e3f5007709090a334e3acd8ff057",
        "391edc47a5fea43ff6334b94805bdc5c135ab3f734597faab513d80dfe983559",
        "417d8efccad2d7b0538c3c4a6d8fa89d4741d5765dc71ff75acab6a7f0b9272c",
        "5367cdced383f61fe6aae6fcfff42bb8e067be9fc823e7a40be01f933e1a2a81",
        "58d2beefdc41978faaa65bc014fac547a6a577fdf8c426c9c42cc2eb411a0f80",
        "6665e4ba9399e68ad6043b200f0661935ce7276df5a3954808cf83b019afad53",
        "669de479837b93e19ce05e40522dbc9b92e9a95b2f9f6f28d67974d2612b9d78",
        "6a6f43b50bfde69795bc39c65df37134091ef679ae5cf5ff98d05f36bbb04d4c",
        "6b510289ba46cd676ea8044cdb96fad4a0f0ec3e1dc7f9845089914d758a72cc",
        "75f40870b6020ae7edaccbfd922259b3bb9b57ea3923464d84daa2dcc77feda6",
        "7a72583b29764618c5851e0cac3749503ef2106bd54469d9105d03420041e31d",
        "7f6a9da97e5fddd65e5ac9b27557edac1b099f3bb31c1377161dbe0b02fafd05",
        "8edcae9a458f7f802d024c62efd745994ea2bcfeb0c971216dc49eb97e7717e5",
        "8ee46ab78379adc94454215910ea8a7050bbb98bd3b82a8e949a629bd1d8aef3",
        "8effc7f9a1d6171ac09ee7ff34d10fb4ff6bd4434412d91093f80c03de89f188",
        "8f67e65df05190b6fe72b795559245fd26e5b8a3e2aa20f115865c461cd4e3bb",
        "98b40362171393478711faf1c0bd826d3a3e7b7adc491cbfcaddaf5c3c5b4739",
        "98c9173757f199aab912037728b35a36b3a9d5856772515a6ccb3e1d19867fab",
        "9effd53ea8364767fa4987decc21e3d8e3246d45722d9de8f1209807c9b60577",
        "ab3c75445b00066fff675356f4df8e35bc7f73ee177dd49a9aa25c23622ed383",
        "b5f50ac56153195e8c88628172989e61061488fc1c81ff3ca66b22daf7ea78d7",
        "b7292ef0341a06781bd9b992513f2abffca5a8b5a20cd4f3d154ed5c2920a886",
        "b843e1fbdf91dc73646e8d95662f2bf4e79f4cfc1341fa4b61f23b1d75571691",
        "b947e760c67f81c214da617a8cabca75c63b31dec3aca57a2e1d15e1909dd757",
        "c8760db6ae08f0950b21dfb0988e741d1f5987405506aba19c44a856c51eaa04",
        "c9be5f976814429d2feb18124cc16316b47f367002b4c27456ee922bf8706b76",
        "d1a5d119a3130691bd91b9b4c85cf22294706d83692b32dbfd5918034d513349",
        "e3372daee51914892d7fcfefb244b1f476bb4debde206585c079836b64481553",
        "eb32535a49f25852719eb2f91d081a80a4bf98393845d09d0539acb6ce8c2835",
        "f4301805fc899129a54f1ab73f331a2c1b4b2e46cdebd94777888d86171d44bc",
    }
)

INFRA_KEY_HASHES = frozenset(
    {
        "3075bbe4cfe3c694474105d4c3689d1e5725ee1e34070ae3577e1170bb215db1",
        "35706c11be6709a31fb82d84bf946410e399f155a0dfc817cdf0065276d7946f",
        "578239049db66440913ed44a5bc8bb976d90febf39d17f02bdc1b12b8cb11b6f",
        "6e2f15faaced7b1d8cbec8426e5a89d984951169b860891b24ea7df4bfa2d6a3",
        "74437bc3eae0fca8a36444f205990614604c3c4b5c66f0d49b9a18947d3ca034",
        "75f40870b6020ae7edaccbfd922259b3bb9b57ea3923464d84daa2dcc77feda6",
        "85795d3aac1d70ce4c0f60bcc7e31e94395bcb791392a2a473aa8e58fff12717",
        "86062e6411b1f09c17633e2c28b7c69e1f06caf69942d412545f9043ebc07833",
        "9906b8b740493185901f1814b25b68625c2f5eac26d57d4896b4e2334dc5c15c",
        "a9d0933072b1918b07cf08226eaafe194fed9e11afd776d3f14378bd040c4017",
        "aae229c8fe644db253a731ea17c983b5f120d9394ebdcdfa8d181b3ea9f54953",
        "b947e760c67f81c214da617a8cabca75c63b31dec3aca57a2e1d15e1909dd757",
        "c8760db6ae08f0950b21dfb0988e741d1f5987405506aba19c44a856c51eaa04",
        "d7a20af2fad159bfee1501c67dbb2a217087f8d0a82cb534d7b8413325010a07",
        "e606838130e43d00c43cad2cc576c9b20efe6aaf12053204b32f6922378e2888",
        "e7486ddd54d5f47fbcc87b47dd3cd254fa724f866634e740ccb2f7767fbfea98",
    }
)

HW_TOKEN_HASHES = frozenset(
    {
        "258913f80d6572eacab9053bb336fbab52f72f7df6c42c28d57dc589a9be3311",
        "263f2e36d427f7a6877067ad03ad3d6d61d5baa1850fe201e26f0c7a21c9a0ef",
        "390ff9bff26c9069b93fcef38299fd67607df4d21ce7fdadc66ea692c57ed377",
        "51c2ebac9473b958c0de6180e84b93cd2713f42a8e6bd0249e51185f6f81da15",
        "5de92b1739a015f0009e94ebfec3a6126cc1c07ef5898c94a9dbc8b971b2b817",
        "87cd7da520a4784e63ddd03fac9fc436fd21a93bcf49076d19e7462afe3ff589",
    }
)

FORBIDDEN_FILENAMES = (
    re.compile(r"^release-.*\.pdb$", re.IGNORECASE),
    re.compile(r"^stage2-.*\.pdb$", re.IGNORECASE),
    re.compile(r"^genie-.*\.pdb$", re.IGNORECASE),
    re.compile(r"^power-.*\.pdb$", re.IGNORECASE),
    re.compile(r"^[t]argets\.zip$", re.IGNORECASE),
)

AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")
LONG_AA_SEQ_RE = re.compile(r"^[A-Z]{40,}$")


def _iter_repo_files():
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


def _iter_candidate_tokens(text):
    for match in TOKEN_RE.finditer(text):
        tok = match.group(0).lower()
        yield tok
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            for part in parts:
                if len(part) >= 3:
                    yield part
            for i in range(len(parts) - 1):
                joined = f"{parts[i]}-{parts[i + 1]}"
                if len(joined) >= 3:
                    yield joined
        if "_" in tok:
            parts = [p for p in tok.split("_") if p]
            for part in parts:
                if len(part) >= 3:
                    yield part
            for i in range(len(parts) - 1):
                joined = f"{parts[i]}_{parts[i + 1]}"
                if len(joined) >= 3:
                    yield joined


def _scan_line(line):
    hits = []
    for label, pattern in GENERIC_PATTERNS:
        if pattern.search(line):
            hits.append(label)
    for tok in _iter_candidate_tokens(line):
        digest = hashlib.sha256(GUARD_SALT + tok.encode("utf-8")).hexdigest()
        if digest in FORBIDDEN_TOKEN_HASHES:
            hits.append(f"token_hash:{digest[:12]}")
    return hits


class PublicPrivacyGuardTests(unittest.TestCase):
    def test_zero_private_tokens_across_entire_repository(self):
        violations = []
        for path in _iter_repo_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), 1):
                for label in _scan_line(line):
                    violations.append(f"{rel}:{line_no} [{label}]: {line.strip()[:120]}")
        self.assertEqual(
            violations,
            [],
            "Private/internal references detected in public repository:\n"
            + "\n".join(violations),
        )

    def test_zero_holdout_archives_or_pdb_coordinates_present(self):
        forbidden_files = []
        for path in _iter_repo_files():
            for pattern in FORBIDDEN_FILENAMES:
                if pattern.match(path.name):
                    forbidden_files.append(path.relative_to(REPO_ROOT).as_posix())
        self.assertEqual(
            forbidden_files,
            [],
            f"Holdout coordinate/archive files must never be included: {forbidden_files}",
        )

    def test_embedded_benchmark_html_has_no_holdout_sequences_or_forbidden_tokens(self):
        html_path = REPO_ROOT / "docs" / "index.html"
        self.assertTrue(html_path.is_file(), "docs/index.html is missing")
        html = html_path.read_text(encoding="utf-8")
        match = re.search(
            r'<script[^>]*\bid=["\']t2f-benchmark-data["\'][^>]*>(.*?)</script>',
            html,
            re.DOTALL,
        )
        self.assertIsNotNone(
            match,
            'Expected <script type="application/json" id="t2f-benchmark-data"> in docs/index.html',
        )
        raw_json = match.group(1).strip()

        token_hits = _scan_line(raw_json)
        self.assertEqual(
            token_hits,
            [],
            f"Forbidden tokens found in embedded docs/index.html JSON: {token_hits}",
        )

        payload = json.loads(raw_json)
        seq_leaks = []

        def walk(obj, path=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if path == "" and k == "dev3d":
                        continue
                    walk(v, f"{path}.{k}" if path else k)
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    walk(item, f"{path}[{idx}]")
            elif isinstance(obj, str):
                if (
                    LONG_AA_SEQ_RE.match(obj)
                    and set(obj) <= AA_SET
                    and len(set(obj)) >= 5
                ):
                    seq_leaks.append(f"{path} (len={len(obj)})")

        walk(payload)
        self.assertEqual(
            seq_leaks,
            [],
            f"Holdout amino-acid sequences found outside dev3d in docs/index.html: {seq_leaks}",
        )

    def test_public_starter_and_calibration_data_complete(self):
        gen_pdbs = sorted((REPO_ROOT / "data/generated").glob("gen-*.pdb"))
        known_pdbs = sorted((REPO_ROOT / "data/known").glob("*.pdb"))
        self.assertEqual(len(gen_pdbs), 20)
        self.assertEqual(
            [p.name for p in known_pdbs],
            ["gfp.pdb", "insulin.pdb", "trp-cage.pdb", "vhh-cdr3.pdb"],
        )

    def test_zero_run_infrastructure_metadata_in_public_data_and_benchmarks(self):
        leaks = []
        json_paths = sorted((REPO_ROOT / "data").rglob("*.json")) + sorted(
            (REPO_ROOT / "benchmarks").rglob("*.json")
        )

        def walk_infra(obj, rel, json_path=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    cur = f"{json_path}.{k}" if json_path else str(k)
                    key_digest = hashlib.sha256(
                        GUARD_SALT + str(k).lower().encode("utf-8")
                    ).hexdigest()
                    if key_digest in INFRA_KEY_HASHES:
                        leaks.append(f"{rel}:{cur} (forbidden key {k!r})")
                    walk_infra(v, rel, cur)
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    walk_infra(item, rel, f"{json_path}[{idx}]")
            elif isinstance(obj, str):
                for tok in _iter_candidate_tokens(obj):
                    hw_digest = hashlib.sha256(
                        GUARD_SALT + tok.encode("utf-8")
                    ).hexdigest()
                    if hw_digest in HW_TOKEN_HASHES:
                        leaks.append(f"{rel}:{json_path} (hardware string {obj!r})")
                        break

        for path in json_paths:
            rel = path.relative_to(REPO_ROOT).as_posix()
            walk_infra(json.loads(path.read_text(encoding="utf-8")), rel)

        self.assertEqual(
            leaks,
            [],
            "Run-specific infrastructure metadata found in public JSON:\n"
            + "\n".join(leaks),
        )
