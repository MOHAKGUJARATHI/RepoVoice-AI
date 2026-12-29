from app.builder.claims import ResumeClaim, ResumeClaims, ResumeProject
from app.builder.project_match import select_project
from app.ingest.code_index import build_code_index
from app.ingest.repo_snapshot import RepoSnapshot, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef


def _index_for(files: list[tuple[str, str, str]]):
    snaps = [
        SnapshotFile(path=p, language=lang, size=len(txt), text=txt, dropped=False)
        for p, lang, txt in files
    ]
    return build_code_index(
        RepoSnapshot(
            repo=RepoRef(
                owner="octo",
                repo="demo",
                canonical_url="https://github.com/octo/demo",
            ),
            files=snaps,
            warnings=[],
            stats=SnapshotStats(
                clone_ms=1.0,
                files_seen=len(snaps),
                files_kept=len(snaps),
                files_dropped_for_secrets=0,
                skipped_by_reason={},
                total_bytes_read=sum(s.size for s in snaps),
                languages={},
            ),
        )
    )


def _claims() -> ResumeClaims:
    return ResumeClaims(
        projects=[
            ResumeProject(
                name="Content Generator App v2",
                summary="AI content platform.",
                technologies=["React", "Express", "MongoDB", "Stripe"],
                claims=[
                    ResumeClaim(
                        id="c1",
                        text="Built Stripe checkout flow.",
                        technologies=["Stripe"],
                    ),
                    ResumeClaim(
                        id="c2",
                        text="Added JWT auth.",
                        technologies=["JWT"],
                    ),
                ],
            ),
            ResumeProject(
                name="Face Mesh Tracker",
                summary="Real-time face landmarks.",
                technologies=["React"],
                claims=[
                    ResumeClaim(
                        id="c3",
                        text="Rendered landmarks with React.",
                        technologies=["React"],
                    )
                ],
            ),
        ],
        skills_technical=["React", "Stripe"],
    )


def test_select_project_matches_repo_name_and_tech_overlap() -> None:
    """Matches CONTENT-GENERATOR-V2 using name tokens (stopwords dropped) + tech overlap."""
    idx = _index_for(
        [
            (
                "package.json",
                "json",
                '{"dependencies":{"express":"^4","mongoose":"^8","stripe":"^14","react":"^18"}}',
            ),
            ("src/app.js", "javascript", 'import express from "express";\n'),
        ]
    )
    ref = RepoRef(
        owner="octo",
        repo="CONTENT-GENERATOR-V2",
        canonical_url="https://github.com/octo/CONTENT-GENERATOR-V2",
    )
    sel = select_project(_claims(), ref, idx, readme_title="Content Generator")
    assert sel.ambiguous is False
    assert sel.project is not None
    assert sel.project.name == "Content Generator App v2"
    assert sel.score > 0.6


def test_select_project_ambiguous_no_repo_and_explicit_override() -> None:
    """Handles close tie ambiguity, resume-only ordering, and --project NAME match."""
    tied = ResumeClaims(
        projects=[
            ResumeProject(
                name="Chat App",
                summary="s",
                technologies=["React"],
                claims=[ResumeClaim(id="c1", text="Real-time chat messages.", technologies=[])],
            ),
            ResumeProject(
                name="Chat Service",
                summary="s",
                technologies=["React"],
                claims=[ResumeClaim(id="c2", text="Real-time chat rooms.", technologies=[])],
            ),
        ]
    )
    ref = RepoRef(owner="o", repo="chat-platform", canonical_url="https://github.com/o/chat-platform")
    amb = select_project(tied, ref, None)
    assert amb.ambiguous is True
    assert len(amb.projects) == 1
    assert len(amb.claims) == 1
    assert amb.projects_considered == ["Chat App", "Chat Service"]

    amb_multi = select_project(tied, ref, None, allow_multi=True)
    assert amb_multi.ambiguous is True
    assert len(amb_multi.projects) == 2
    assert len(amb_multi.claims) == 2

    no_repo = select_project(_claims(), None, None)
    assert no_repo.ambiguous is False
    assert no_repo.project is not None
    assert no_repo.project.name == "Content Generator App v2"
    assert len(no_repo.projects) == 1
    assert len(no_repo.claims) == 2
    assert no_repo.projects_considered == ["Content Generator App v2", "Face Mesh Tracker"]

    no_repo_multi = select_project(_claims(), None, None, allow_multi=True)
    assert len(no_repo_multi.projects) == 2
    assert len(no_repo_multi.claims) == 3

    explicit = select_project(_claims(), None, None, project_name="face mesh")
    assert explicit.ambiguous is False
    assert explicit.project is not None
    assert explicit.project.name == "Face Mesh Tracker"
    assert len(explicit.claims) == 1
