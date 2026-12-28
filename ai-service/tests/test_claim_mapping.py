from app.ingest.claim_mapping import Claim, crosscheck, map_claim_to_code, tech_inventory
from app.ingest.code_index import build_code_index
from app.ingest.repo_snapshot import RepoSnapshot, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef


def _snapshot(files: list[SnapshotFile]) -> RepoSnapshot:
    return RepoSnapshot(
        repo=RepoRef(
            owner="octocat",
            repo="payments",
            canonical_url="https://github.com/octocat/payments",
        ),
        files=files,
        warnings=[],
        stats=SnapshotStats(
            clone_ms=1.0,
            files_seen=len(files),
            files_kept=len(files),
            files_dropped_for_secrets=0,
            skipped_by_reason={},
            total_bytes_read=sum(f.size for f in files),
            languages={},
        ),
    )


def _sf(path: str, lang: str, text: str) -> SnapshotFile:
    return SnapshotFile(path=path, language=lang, size=len(text), text=text, dropped=False)


def test_claim_mapping_ranks_webhook_first_with_synonyms_and_stable_ties() -> None:
    """Payment webhook claim ranks webhook handler first; tie-breaks deterministically."""
    files = [
        _sf("package.json", "json", '{"dependencies":{"express":"^4","stripe":"^14"}}'),
        _sf(
            "src/utils/strings.ts",
            "typescript",
            "export function slugify(text: string) { return text.toLowerCase(); }\n",
        ),
        _sf(
            "src/routes/webhooks.ts",
            "typescript",
            'import Stripe from "stripe";\n'
            'import crypto from "crypto";\n'
            "/** Handle Stripe payment webhook with HMAC check. */\n"
            "export function handlePaymentWebhook(req: any) {\n"
            "  return crypto.createHmac('sha256', 'k');\n"
            "}\n",
        ),
        _sf("src/a.ts", "typescript", "export function helperOne() { return 1; }\n"),
        _sf("src/b.ts", "typescript", "export function helperTwo() { return 2; }\n"),
    ]
    index = build_code_index(_snapshot(files))

    claim = Claim(
        id="c1",
        text="Built payment processing using Stripe webhooks",
        technologies=["Stripe"],
    )
    matches = map_claim_to_code(claim, index, top_k=5)
    assert matches
    assert matches[0].file == "src/routes/webhooks.ts"
    assert matches[0].symbol == "handlePaymentWebhook"

    tie_matches = map_claim_to_code(Claim(id="c2", text="helper"), index, top_k=5)
    assert [(m.file, m.symbol) for m in tie_matches] == [
        ("src/a.ts", "helperOne"),
        ("src/b.ts", "helperTwo"),
    ]


def test_crosscheck_found_missing_confidence_not_detectable_and_aliases() -> None:
    """Cross-check handles aliases, manifest-based confidence, and never flags not_detectable."""
    with_manifest = build_code_index(
        _snapshot(
            [
                _sf(
                    "package.json",
                    "json",
                    '{"dependencies":{"jsonwebtoken":"^9","mongoose":"^8","socket.io":"^4"}}',
                ),
                _sf("src/a.ts", "typescript", "export const a = 1;\n"),
                _sf("src/b.ts", "typescript", "export const b = 2;\n"),
                _sf("src/c.ts", "typescript", "export const c = 3;\n"),
            ]
        )
    )
    results = {
        f.technology: f
        for f in crosscheck(
            [
                "JSON Web Token",
                "MongoDB",
                "Socket.io",
                "Redis",
                "Kubernetes",
                "AWS",
                "Kafka",
                "scalable",
                "improved latency by 40%",
                "leadership",
            ],
            with_manifest,
        )
    }
    assert results["JSON Web Token"].status == "found"
    assert results["MongoDB"].status == "found"
    assert results["Socket.io"].status == "found"
    assert results["Redis"].status == "missing"
    assert results["Redis"].confidence == "high"
    non_detectable_items = (
        "Kubernetes",
        "AWS",
        "Kafka",
        "scalable",
        "improved latency by 40%",
        "leadership",
    )
    for non_det in non_detectable_items:
        assert results[non_det].status == "not_detectable"

    inv = tech_inventory(with_manifest)
    assert inv.dependencies == ["jsonwebtoken", "mongoose", "socket.io"]
    assert inv.capability_counts["jwt"] >= 1

    # Without a dependency manifest, missing confidence is medium.
    no_manifest = build_code_index(
        _snapshot(
            [
                _sf("src/a.js", "javascript", "export const a = 1;\n"),
                _sf("src/b.js", "javascript", "export const b = 2;\n"),
                _sf("src/c.js", "javascript", "export const c = 3;\n"),
            ]
        )
    )
    redis_finding = crosscheck(["Redis"], no_manifest)[0]
    assert redis_finding.status == "missing"
    assert redis_finding.confidence == "medium"
