"""Drive the dev lobby build-job API against a running ai-service (prints stages, no questions)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import cast

import httpx

DEFAULT_API_BASE = "http://127.0.0.1:8000"


def _run(args: argparse.Namespace) -> int:
    resume_path = Path(args.resume)
    if not resume_path.is_file():
        print("error: resume PDF file not found")
        return 1

    base = str(args.base_url).rstrip("/")
    t0 = time.monotonic()

    with httpx.Client(timeout=30.0) as client:
        data: dict[str, str] = {
            "consent": "true",
            "replay": "true" if args.replay else "false",
        }
        if args.repo:
            data["repo_url"] = str(args.repo)
        if args.project:
            data["project"] = str(args.project)

        with resume_path.open("rb") as fh:
            resp = client.post(
                f"{base}/dev/build-jobs",
                data=data,
                files={"file": (resume_path.name, fh, "application/pdf")},
            )
        if resp.status_code != 202:
            print(f"submit_failed: status={resp.status_code} detail={resp.text}")
            return 2
        job_id = str(cast(dict[str, object], resp.json())["job_id"])
        print(f"submitted job_id={job_id} replay={bool(args.replay)}")

        last_key = ""
        while True:
            poll = client.get(f"{base}/dev/build-jobs/{job_id}")
            if poll.status_code != 200:
                print(f"poll_failed: status={poll.status_code} detail={poll.text}")
                return 2
            view = cast(dict[str, object], poll.json())
            stage = str(view.get("stage", ""))
            done = view.get("stage_done", 0)
            total = view.get("stage_total", 1)
            status_val = str(view.get("status", ""))
            elapsed = round(time.monotonic() - t0, 2)
            key = f"{status_val}:{stage}:{done}/{total}"
            if key != last_key:
                print(f"[{elapsed:6.2f}s] status={status_val} stage={stage} {done}/{total}")
                last_key = key
            if status_val in ("done", "failed", "cancelled"):
                print("\nsummary:")
                print(f"  status:          {status_val}")
                print(f"  mode:            {view.get('mode')}")
                print(f"  fallback_reason: {view.get('fallback_reason')}")
                print(f"  project_name:    {view.get('project_name')}")
                print(f"  node_count:      {view.get('node_count')}")
                print(f"  topics:          {view.get('topics')}")
                print(f"  warnings:        {view.get('warnings')}")
                print(f"  cross_check:     {view.get('cross_check')}")
                print(f"  error_code:      {view.get('error_code')}")
                print(f"  stage_timings:   {view.get('stage_timings')}")
                stats = view.get("stats")
                if stats:
                    print(f"  stats:           {stats}")
                if status_val != "done":
                    return 2
                if args.create_session:
                    s_resp = client.post(
                        f"{base}/dev/interview-sessions",
                        json={"job_id": job_id},
                    )
                    print(f"  session:         status={s_resp.status_code} body={s_resp.json()}")
                return 0
            time.sleep(0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe the dev lobby build-job API.")
    parser.add_argument("--resume", required=True, help="Path to resume PDF.")
    parser.add_argument("--repo", default=None, help="Optional HTTPS GitHub repo URL.")
    parser.add_argument("--project", default=None, help="Optional project name.")
    parser.add_argument("--replay", action="store_true", help="Use DEV_BUILD_REPLAY_DIR drafts.")
    parser.add_argument("--create-session", action="store_true", help="Also create a session.")
    parser.add_argument("--base-url", default=DEFAULT_API_BASE, help="ai-service base URL.")
    args = parser.parse_args()
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
