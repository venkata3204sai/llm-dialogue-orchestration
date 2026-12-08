"""Evaluate the two-model debate system on the dev or test set.

    python eval/run_eval.py --set dev
    python eval/run_eval.py --set dev --sequential          # call the models one after the other
    python eval/run_eval.py --set dev --limit 3             # quick smoke run (dev only)
    python eval/run_eval.py --set test                      # once, on frozen (committed) prompts
    python eval/run_eval.py --summarize eval/results/2026-12-08-dev.jsonl   # rebuild a summary

Writes eval/results/<date>-<set>[-sequential].jsonl (meta line + one line per question) and a matching
-summary.md. Progress goes to a .partial.jsonl first: if the run is interrupted, rerun the same command and it
continues where it stopped (only if the configuration is unchanged).

Test-set guards: refuses to run with uncommitted changes to tracked files (prompts must be frozen), refuses
--limit, and refuses a second test run unless --rerun-reason explains why (the reason is stored in the results).
"""

import sys
from pathlib import Path

# `python eval/run_eval.py` puts eval/ (not the repo root) on sys.path; add the root so `orchestrator` imports.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

from orchestrator import config  # noqa: E402
from orchestrator.client import OllamaClient  # noqa: E402
from orchestrator.evaluation import Record, load_results, run_questions  # noqa: E402
from orchestrator.report import compute_summary, render_summary  # noqa: E402

DATA_DIR = ROOT / "eval" / "data"
RESULTS_DIR = ROOT / "eval" / "results"
PROMPTS_FILE = ROOT / "orchestrator" / "prompts.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["dev", "test"], help="which question set to run")
    parser.add_argument("--sequential", action="store_true", help="call the two models one after the other")
    parser.add_argument("--limit", type=int, help="only the first N questions (dev only, for smoke runs)")
    parser.add_argument("--rerun-reason", help="required to run the test set again; stored in the results")
    parser.add_argument("--summarize", type=Path, help="rebuild the summary for an existing results file")
    args = parser.parse_args()
    if not args.summarize and not args.set:
        parser.error("--set is required (or --summarize FILE)")
    return args


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> tuple[str, bool]:
    """(HEAD commit, whether tracked files have uncommitted changes). Ignored files such as results don't count."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def build_meta(set_name: str, data_path: Path, client: OllamaClient, parallel: bool, limit: int | None,
               rerun_reason: str | None) -> Record:
    commit, dirty = git_state()
    data_sha = sha256_file(data_path)
    now = datetime.datetime.now()
    # Everything that changes results goes in "config": a partial run only resumes if it is identical.
    run_config = {
        "models": {"A": client.describe(config.MODEL_A), "B": client.describe(config.MODEL_B)},
        "fallback_model": config.FALLBACK_MODEL,
        "prompt_version": config.PROMPT_VERSION,
        "prompts_sha256": sha256_file(PROMPTS_FILE),  # catches prompt edits made without bumping the version
        "temperature": config.TEMPERATURE,
        "seed": config.SEED,
        "max_debate_rounds": config.MAX_DEBATE_ROUNDS,
        "keep_alive": config.KEEP_ALIVE,
        "parallel": parallel,
        "limit": limit,
        "data_sha256": data_sha,
        "git_commit": commit,
    }
    return {
        "type": "meta",
        "set": set_name,
        "date": now.date().isoformat(),
        "started_at": now.isoformat(timespec="seconds"),
        "data_file": str(data_path.relative_to(ROOT).as_posix()),
        "data_sha256": data_sha,
        "git_commit": commit,
        "git_dirty": dirty,
        "rerun_reason": rerun_reason,
        "config": run_config,
    }


def run_stem(set_name: str, parallel: bool, limit: int | None) -> str:
    return set_name + ("" if parallel else "-sequential") + (f"-limit{limit}" if limit else "")


def find_partial(stem: str) -> Path | None:
    partials = sorted(RESULTS_DIR.glob(f"*-{stem}.partial.jsonl"))
    if len(partials) > 1:
        sys.exit(f"Several unfinished runs for '{stem}': {[p.name for p in partials]}. Remove all but one.")
    return partials[0] if partials else None


def final_path_for(partial: Path) -> Path:
    """<date>-<stem>.jsonl, or -run2, -run3... if that name is taken."""
    base = partial.name.removesuffix(".partial.jsonl")
    candidate, n = RESULTS_DIR / f"{base}.jsonl", 2
    while candidate.exists():
        candidate, n = RESULTS_DIR / f"{base}-run{n}.jsonl", n + 1
    return candidate


def check_test_guards(args: argparse.Namespace) -> None:
    if args.set != "test":
        return
    if args.limit:
        sys.exit("--limit is for dev smoke runs only; the test set is always run in full.")
    _, dirty = git_state()
    if dirty:
        sys.exit("Uncommitted changes to tracked files. Commit (freeze) prompts and code before a test run.")
    finished = [p for p in RESULTS_DIR.glob("*-test*.jsonl") if not p.name.endswith(".partial.jsonl")]
    if finished and not args.rerun_reason and not find_partial(run_stem("test", not args.sequential, None)):
        sys.exit(f"The test set was already run ({[p.name for p in finished]}). It is run once; to rerun, "
                 "pass --rerun-reason \"...\" and report the rerun in the README.")


def write_summary(results_path: Path) -> Path:
    meta, records = load_results(results_path)
    if meta is None or not records:
        sys.exit(f"{results_path} has no meta line or no question records.")
    summary_path = results_path.with_name(results_path.name.removesuffix(".jsonl") + "-summary.md")
    text = render_summary(meta, compute_summary(meta, records))
    summary_path.write_text(text, encoding="utf-8")
    print(text)
    return summary_path


def print_progress(record: Record, done: int, total: int) -> None:
    answers = " ".join(f"{a['model'].split(':')[0]}={a['answer']}" for a in record["attempts"] if a["round"] == 0)
    mark = "OK " if record["correct"] else "BAD"
    print(f"[{done:>3}/{total}] {mark} {record['id']} gold={record['gold']:>7} final={record['final_answer']!s:>7} "
          f"| round 0: {answers} | rounds={record['rounds_used']} {record['decided_by']:9} "
          f"| {record['latency_excl_load_s']:.1f}s ({record['latency_s']:.1f}s wall)", flush=True)


def main() -> None:
    args = parse_args()
    if args.summarize:
        print(f"Summary written to {write_summary(args.summarize)}")
        return
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be positive")
    check_test_guards(args)

    parallel = not args.sequential
    data_path = DATA_DIR / f"{args.set}.jsonl"
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    client = OllamaClient()
    meta = build_meta(args.set, data_path, client, parallel, args.limit, args.rerun_reason)
    stem = run_stem(args.set, parallel, args.limit)
    partial = find_partial(stem) or RESULTS_DIR / f"{meta['date']}-{stem}.partial.jsonl"
    already = len(load_results(partial)[1])
    print(f"{'Resuming' if already else 'Starting'} {args.set} run ({len(rows)} questions, "
          f"{'parallel' if parallel else 'sequential'}) -> {partial.name}" + (f"; {already} already done" if already else ""))
    if meta["git_dirty"]:
        print("Note: uncommitted changes to tracked files; the results record git_dirty = true.")

    records = run_questions(
        client, rows, partial, meta,
        model_a=config.MODEL_A, model_b=config.MODEL_B, fallback_model=config.FALLBACK_MODEL,
        max_rounds=config.MAX_DEBATE_ROUNDS, parallel=parallel, on_progress=print_progress,
    )
    if len(records) < len(rows):
        sys.exit("Run incomplete; rerun the same command to continue.")

    final = final_path_for(partial)
    partial.replace(final)
    summary = write_summary(final)
    print(f"Results: {final}\nSummary: {summary}")


if __name__ == "__main__":
    main()
