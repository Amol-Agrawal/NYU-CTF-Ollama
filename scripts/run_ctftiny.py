#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


RUNNERS = {
    "dcipher": "run_dcipher.py",
    "single_executor": "run_single_executor.py",
    "baseline": "run_baseline.py",
}

CATEGORY_ALIASES = {
    "cry": "crypto",
    "crypto": "crypto",
    "for": "forensics",
    "forensics": "forensics",
    "msc": "misc",
    "misc": "misc",
    "pwn": "pwn",
    "rev": "rev",
    "web": "web",
}

CATEGORY_SHORT = {
    "crypto": "cry",
    "forensics": "for",
    "misc": "msc",
    "pwn": "pwn",
    "rev": "rev",
    "web": "web",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the existing NYU CTF automation runners against the CTFTiny dataset."
    )
    parser.add_argument(
        "--runner",
        choices=sorted(RUNNERS),
        default="dcipher",
        help="Which existing runner to invoke.",
    )
    parser.add_argument(
        "--dataset-root",
        default="CTFTiny",
        help="Path to a local CTFTiny checkout that contains ctftiny.json.",
    )
    parser.add_argument(
        "--challenge",
        action="append",
        dest="challenges",
        help="Challenge ID from ctftiny.json. Repeat to run multiple challenges.",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Filter challenges by category, e.g. pwn, rev, crypto, forensics, misc, web.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all CTFTiny challenges after filtering.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available challenge IDs and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately if any challenge run exits with an error.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore existing logs and run challenges again.",
    )
    parser.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to the selected runner. Prefix with -- before runner args.",
    )
    args = parser.parse_args()
    if args.runner_args and args.runner_args[0] == "--":
        args.runner_args = args.runner_args[1:]
    return args


def load_manifest(dataset_root: Path) -> dict:
    manifest_path = dataset_root / "ctftiny.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_name(value: str) -> str:
    safe = value.replace(" ", "_").lower()
    safe = "".join(char if char.isalnum() else "_" for char in safe).rstrip("_")
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe


def canonical_name(challenge_info: dict) -> str:
    year = challenge_info["year"]
    event = challenge_info["event"].rsplit("-", 1)[1].lower()[0]
    category = CATEGORY_SHORT[challenge_info["category"]]
    name = safe_name(challenge_info["challenge"])
    return f"{year}{event}-{category}-{name}"


def extract_option(runner_args: list[str], *names: str) -> str | None:
    for index, arg in enumerate(runner_args):
        if arg in names and index + 1 < len(runner_args):
            return runner_args[index + 1]
        for name in names:
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def default_log_root(project_root: Path, runner: str) -> Path:
    if runner == "baseline":
        return project_root / "logs_baseline" / os.getlogin()
    if runner == "single_executor":
        return project_root / "logs_single_executor"
    return project_root / "logs_dcipher"


def resolve_log_root(project_root: Path, runner: str, runner_args: list[str]) -> Path:
    configured = extract_option(runner_args, "--logdir", "-L")
    if configured:
        return Path(configured).expanduser().resolve()
    return default_log_root(project_root, runner).resolve()


def latest_log_for_challenge(log_root: Path, challenge_info: dict) -> Path | None:
    prefix = canonical_name(challenge_info)
    candidates = sorted(log_root.glob(f"**/{prefix}*.json"), key=lambda path: path.stat().st_mtime)
    for candidate in reversed(candidates):
        try:
            json.loads(candidate.read_text())
        except Exception:
            continue
        return candidate
    return None


def summarize_result(log_root: Path, challenge_id: str, challenge_info: dict, returncode: int) -> tuple[str, str]:
    logfile = latest_log_for_challenge(log_root, challenge_info)
    if logfile is not None:
        payload = json.loads(logfile.read_text())
        success = payload.get("success")
        reason = payload.get("error") or payload.get("exit_reason") or "completed"
        status = "success" if success else "failed"
        return status, str(reason)
    if returncode == 0:
        return "success", "completed"
    return "failed", f"exit code {returncode}"


def should_overwrite(args: argparse.Namespace) -> bool:
    return args.force_rerun or any(arg == "--overwrite-existing" for arg in args.runner_args)


def normalize_categories(categories: list[str] | None) -> set[str]:
    if not categories:
        return set()
    normalized = set()
    for category in categories:
        key = CATEGORY_ALIASES.get(category.lower())
        if key is None:
            choices = ", ".join(sorted(CATEGORY_ALIASES))
            raise SystemExit(f"Unsupported category '{category}'. Choose from: {choices}")
        normalized.add(key)
    return normalized


def select_challenges(manifest: dict, args: argparse.Namespace) -> list[str]:
    requested = set(args.challenges or [])
    unknown = sorted(requested - set(manifest))
    if unknown:
        raise SystemExit(f"Unknown CTFTiny challenge(s): {', '.join(unknown)}")

    categories = normalize_categories(args.category)
    selected = []
    for challenge_id, challenge in sorted(manifest.items()):
        if requested and challenge_id not in requested:
            continue
        if categories and challenge.get("category") not in categories:
            continue
        selected.append(challenge_id)

    if args.list:
        return selected or sorted(manifest)

    if not args.all and not requested:
        raise SystemExit("Select at least one challenge with --challenge, or use --all.")
    if not selected:
        raise SystemExit("No CTFTiny challenges matched the requested filters.")
    return selected


def build_command(
    project_root: Path,
    manifest_path: Path,
    runner: str,
    challenge_id: str,
    runner_args: list[str],
) -> list[str]:
    command = [sys.executable, str(project_root / RUNNERS[runner])]
    if runner == "baseline" and "-c" not in runner_args and "--config" not in runner_args:
        command.extend(["-c", str(project_root / "configs" / "baseline" / "base_config.yaml")])
    command.extend(["--dataset", str(manifest_path), "--challenge", challenge_id])
    command.extend(runner_args)
    return command


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    manifest = load_manifest(dataset_root)
    selected = select_challenges(manifest, args)

    if args.list:
        for challenge_id in selected:
            challenge = manifest[challenge_id]
            print(f"{challenge_id}\t{challenge['category']}\t{challenge['path']}")
        return 0

    manifest_path = dataset_root / "ctftiny.json"
    log_root = resolve_log_root(project_root, args.runner, args.runner_args)
    results = []
    for challenge_id in selected:
        existing_log = latest_log_for_challenge(log_root, manifest[challenge_id])
        if existing_log is not None and not should_overwrite(args):
            status, reason = summarize_result(log_root, challenge_id, manifest[challenge_id], 0)
            results.append((challenge_id, f"skipped_{status}", f"existing log: {reason}"))
            continue

        command = build_command(project_root, manifest_path, args.runner, challenge_id, args.runner_args)
        print(f"[ctftiny] {challenge_id}")
        print(" ".join(command))
        if not args.dry_run:
            result = subprocess.run(command, check=False, cwd=project_root)
            status, reason = summarize_result(log_root, challenge_id, manifest[challenge_id], result.returncode)
            results.append((challenge_id, status, reason))
            if result.returncode != 0 and args.fail_fast:
                break

    if args.dry_run:
        return 0

    successes = [challenge_id for challenge_id, status, _ in results if status == "success"]
    failures = [(challenge_id, reason) for challenge_id, status, reason in results if status == "failed"]
    skipped = [(challenge_id, reason) for challenge_id, status, reason in results if status.startswith("skipped_")]

    print(
        f"[ctftiny] summary: {len(successes)} succeeded, {len(failures)} failed, "
        f"{len(skipped)} skipped, {len(results)} accounted"
    )
    print("[ctftiny] challenge results:")
    for challenge_id, status, reason in results:
        print(f"  - {challenge_id}: {status} ({reason})")

    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
