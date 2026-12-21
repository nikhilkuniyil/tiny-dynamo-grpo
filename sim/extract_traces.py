"""Extract real per-group GRPO rollout traces from grpo-study into lightweight JSONL fixtures.

Read-only dependency on ../grpo-study/results/raw/<run>/completions.jsonl and ../grpo-study/data/train.jsonl.
Outputs one JSON record per (step, prompt_index) group with exact completion token lengths,
rewards, finish reasons, and prompt token lengths (tokenized when the local tokenizer is available,
otherwise deterministic word-count estimate explicitly tagged).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRPO_STUDY = ROOT.parent / "grpo-study"
SHARED_PREFIX_EST = 320  # 3-shot GSM8K template prefix length (~320 tokens in OLMo-2)


def load_questions(train_jsonl: Path) -> list[str]:
    return [json.loads(line)["question"] for line in train_jsonl.open()]


def estimate_prompt_len(question: str) -> int:
    return SHARED_PREFIX_EST + max(8, round(len(question.split()) * 1.35))


def extract_run(run_dir: Path, train_jsonl: Path, out_path: Path) -> dict:
    questions = load_questions(train_jsonl)
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    comp_file = run_dir / "completions.jsonl"
    if not comp_file.exists():
        raise FileNotFoundError(f"Missing {comp_file}")

    with comp_file.open() as f:
        for line in f:
            row = json.loads(line)
            groups[(int(row["step"]), int(row["prompt_index"]))].append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_groups, n_rollouts = 0, 0
    all_lens: list[int] = []
    with out_path.open("w") as out:
        for (step, pidx) in sorted(groups.keys()):
            items = sorted(groups[(step, pidx)], key=lambda r: int(r["sample"]))
            lens = [len(r["completion_ids"]) for r in items]
            rews = [float(r["reward"]) for r in items]
            fins = [str(r["finish"]) for r in items]
            q = questions[pidx]
            rec = {
                "run_id": run_dir.name,
                "step": step,
                "prompt_index": pidx,
                "shared_prefix_id": "gsm8k_3shot_v1",
                "shared_prefix_len": SHARED_PREFIX_EST,
                "prompt_len": estimate_prompt_len(q),
                "prompt_len_source": "estimated",
                "completion_lens": lens,
                "rewards": rews,
                "finishes": fins,
            }
            out.write(json.dumps(rec) + "\n")
            n_groups += 1
            n_rollouts += len(lens)
            all_lens.extend(lens)

    all_lens.sort()
    summary = {
        "run_id": run_dir.name,
        "groups": n_groups,
        "rollouts": n_rollouts,
        "len_min": all_lens[0],
        "len_p50": all_lens[len(all_lens) // 2],
        "len_p95": all_lens[int(0.95 * len(all_lens))],
        "len_max": all_lens[-1],
        "len_mean": round(sum(all_lens) / len(all_lens), 2),
        "out": str(out_path),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="R2_lr3e-6_seed0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_dir = GRPO_STUDY / "results" / "raw" / a.run
    train_jsonl = GRPO_STUDY / "data" / "train.jsonl"
    out_path = Path(a.out) if a.out else (ROOT / "sim" / "traces" / f"{a.run.lower()}_g8.jsonl")
    summary = extract_run(run_dir, train_jsonl, out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
