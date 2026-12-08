"""Turn question records into the summary numbers and the markdown report.

`compute_summary` returns plain data (tested directly); `render_summary` only formats it.
"""

from collections import Counter
from statistics import mean
from typing import Any

from orchestrator.evaluation import Record, pair_latency
from orchestrator.extract import answers_equal
from orchestrator.stats import mcnemar_exact_p, p95, wilson_interval

ROLES = ("A", "B")


def _round0(record: Record, model: str) -> dict[str, Any]:
    return next(a for a in record["attempts"] if a["round"] == 0 and a["model"] == model)


def _latency_stats(values: list[float]) -> dict[str, float | None]:
    return {"mean": mean(values) if values else None, "p95": p95(values)}


def compute_summary(meta: Record, records: list[Record]) -> dict[str, Any]:
    config = meta["config"]
    names = {role: config["models"][role]["name"] for role in ROLES}
    fallback = config["fallback_model"]
    n = len(records)

    def r0(record: Record, role: str) -> dict[str, Any]:
        return _round0(record, names[role])

    accuracy = {
        "A": (sum(r0(r, "A")["correct"] for r in records), n),
        "B": (sum(r0(r, "B")["correct"] for r in records), n),
        "system": (sum(r["correct"] for r in records), n),
        "oracle": (sum(r0(r, "A")["correct"] or r0(r, "B")["correct"] for r in records), n),
    }

    agreed_round0 = [r for r in records if r["agreed"] and r["rounds_used"] == 0]
    agreement_only = {"correct": sum(r["correct"] for r in agreed_round0), "covered": len(agreed_round0), "n": n}

    latency = {
        role: _latency_stats([r0(r, role)["latency_s"] - r0(r, role)["load_s"] for r in records]) for role in ROLES
    }
    latency["system"] = _latency_stats([r["latency_excl_load_s"] for r in records])
    # Abstaining still needs both round-0 answers for every question, so its cost is round 0 of all questions.
    latency["agreement_only"] = _latency_stats(
        [pair_latency(r["attempts"], r["parallel"], max_round=0) for r in records]
    )
    latency["wall_incl_load"] = _latency_stats([r["latency_s"] for r in records])

    disagreed = [r for r in records if not answers_equal(r0(r, "A")["answer"], r0(r, "B")["answer"])]
    fb = lambda r: _round0(r, fallback)  # noqa: E731
    debate = {
        "disagreements": len(disagreed),
        # Fixed/broke compare the system with what the fallback model alone would have answered.
        "fixed": sum(r["correct"] and not fb(r)["correct"] for r in disagreed),
        "broke": sum(not r["correct"] and fb(r)["correct"] for r in disagreed),
        # The same comparison against each model alone (the fallback one repeats the headline numbers).
        "vs_model": {
            role: {
                "fixed": sum(r["correct"] and not r0(r, role)["correct"] for r in disagreed),
                "broke": sum(not r["correct"] and r0(r, role)["correct"] for r in disagreed),
            }
            for role in ROLES
        },
        "agreed_but_wrong": sum(r["agreed"] and not r["correct"] for r in records),
        "agreed_but_wrong_round0": sum(not r["correct"] for r in agreed_round0),
        "rounds_used": dict(sorted(Counter(r["rounds_used"] for r in records).items())),
        "fallback_decided": {
            "count": sum(r["decided_by"] == "fallback" for r in records),
            "correct": sum(r["decided_by"] == "fallback" and r["correct"] for r in records),
        },
    }

    # Best single model by accuracy (ties go to A, stated in the report).
    baseline = "A" if accuracy["A"][0] >= accuracy["B"][0] else "B"
    system_only = sum(r["correct"] and not r0(r, baseline)["correct"] for r in records)
    baseline_only = sum(not r["correct"] and r0(r, baseline)["correct"] for r in records)
    mcnemar = {
        "baseline": baseline,
        "system_only": system_only,
        "baseline_only": baseline_only,
        "p_value": mcnemar_exact_p(system_only, baseline_only),
    }

    fmt = {}
    for role in ROLES:
        own = [a for r in records for a in r["attempts"] if a["model"] == names[role]]
        methods = Counter(a["extract_method"] for a in own)
        fmt[role] = {
            "attempts": sum(methods.values()),
            "final_line": methods["final_line"],
            "last_number": methods["last_number"],
            "none": methods["none"],
            "hit_cap": sum(bool(a.get("truncated")) for a in own),  # older records have no flag
        }

    return {
        "n": n, "names": names, "accuracy": accuracy, "agreement_only": agreement_only, "latency": latency,
        "debate": debate, "mcnemar": mcnemar, "format": fmt,
    }


# ---------- rendering ----------

def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "n/a"


def _ci(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{100 * lo:.1f}-{100 * hi:.1f}%" if n else "n/a"


def _secs(value: float | None) -> str:
    return f"{value:.1f} s" if value is not None else "-"


def render_summary(meta: Record, s: dict[str, Any]) -> str:
    config = meta["config"]
    names, acc, lat = s["names"], s["accuracy"], s["latency"]
    mode = "parallel" if config["parallel"] else "sequential"

    lines = [
        f"# Results: {meta['set']} set (n = {s['n']})",
        "",
        f"- Date: {meta.get('date', '?')}; mode: {mode}; git commit: `{meta.get('git_commit', '?')}`",
    ]
    for role in ROLES:
        model = config["models"][role]
        lines.append(f"- Model {role}: `{model['name']}` (ID `{model.get('id', '?')}`)")
    lines += [
        f"- Prompt version `{config['prompt_version']}`, temperature {config['temperature']}, seed {config['seed']}, "
        f"max debate rounds {config.get('max_debate_rounds', '?')}, fallback model `{config['fallback_model']}`",
        f"- Data: `{meta.get('data_file', '?')}` (SHA-256 `{str(meta.get('data_sha256', '?'))[:16]}...`)",
    ]
    if meta.get("rerun_reason"):
        lines.append(f"- **Rerun.** Reason: {meta['rerun_reason']}")

    ag = s["agreement_only"]
    lines += [
        "",
        "| Setup | Accuracy | 95% CI (Wilson) | Mean latency | p95 latency |",
        "|---|---|---|---|---|",
    ]
    for role in ROLES:
        k, n = acc[role]
        lines.append(
            f"| Model {role} alone ({names[role]}) | {_pct(k, n)} | {_ci(k, n)} | "
            f"{_secs(lat[role]['mean'])} | {_secs(lat[role]['p95'])} |"
        )
    k, n = acc["system"]
    lines.append(
        f"| Full system | {_pct(k, n)} | {_ci(k, n)} | {_secs(lat['system']['mean'])} | {_secs(lat['system']['p95'])} |"
    )
    coverage = f"{100 * ag['covered'] / ag['n']:.1f}%" if ag["n"] else "n/a"
    lines.append(
        f"| Agreement only (abstain on disagreement) | {_pct(ag['correct'], ag['covered'])}, coverage {coverage} | "
        f"{_ci(ag['correct'], ag['covered'])} | {_secs(lat['agreement_only']['mean'])} | "
        f"{_secs(lat['agreement_only']['p95'])} |"
    )
    k, n = acc["oracle"]
    lines.append(f"| Oracle: A or B correct (upper bound, not a real system) | {_pct(k, n)} | {_ci(k, n)} | - | - |")

    lines += [
        "",
        "Latency is model compute per question, excluding model-load time (models are unloaded after every call "
        "for reproducibility). " + (
            "In parallel mode the system's round cost is the slower of the two calls, and the single-model "
            "latencies were measured while the other model shared the CPU, so they overstate a truly solo run."
            if config["parallel"] else
            "In sequential mode the system's cost is the sum of all calls."
        ),
        f"Mean wall-clock per question including loads: {_secs(lat['wall_incl_load']['mean'])} "
        f"(p95 {_secs(lat['wall_incl_load']['p95'])}).",
    ]

    m = s["mcnemar"]
    significant = m["p_value"] < 0.05
    lines += [
        "",
        "## Significance",
        f"Full system vs the best single model (Model {m['baseline']}, {names[m['baseline']]}; ties go to A): "
        f"the system alone was right on {m['system_only']} question(s), the baseline alone on "
        f"{m['baseline_only']}. Exact McNemar p = {m['p_value']:.3f}: "
        + ("**significant** at the 0.05 level." if significant else
           "**not significant** at the 0.05 level; the difference may be chance."),
    ]

    d = s["debate"]
    fb_role = next(role for role in ROLES if names[role] == config["fallback_model"])
    lines += [
        "",
        "## Debate analysis",
        f"- Round-0 disagreements: {_pct(d['disagreements'], s['n'])}",
        f"- Of those, debate **fixed** {d['fixed']} (system right, fallback Model {fb_role} alone wrong) and "
        f"**broke** {d['broke']} (system wrong, Model {fb_role} alone right)",
        "- Relative to each model alone: " + "; ".join(
            f"Model {role} ({names[role]}) fixed {d['vs_model'][role]['fixed']}, broke {d['vs_model'][role]['broke']}"
            for role in ROLES
        ),
        f"- Agreed but wrong: {d['agreed_but_wrong']} ({d['agreed_but_wrong_round0']} at round 0, "
        f"{d['agreed_but_wrong'] - d['agreed_but_wrong_round0']} after debate)",
        "- Rounds used: " + ", ".join(f"{k}: {v}" for k, v in d["rounds_used"].items()),
        f"- Fallback decided: {d['fallback_decided']['count']} question(s), "
        f"{d['fallback_decided']['correct']} of them correct",
        "",
        "## Format following (all attempts, including debate rounds)",
        "| Model | Attempts | `Final answer:` line | Last-number fallback | No number | Hit token cap |",
        "|---|---|---|---|---|---|",
    ]
    for role in ROLES:
        f = s["format"][role]
        lines.append(
            f"| {names[role]} | {f['attempts']} | {_pct(f['final_line'], f['attempts'])} | "
            f"{_pct(f['last_number'], f['attempts'])} | {_pct(f['none'], f['attempts'])} | "
            f"{_pct(f['hit_cap'], f['attempts'])} |"
        )
    return "\n".join(lines) + "\n"
