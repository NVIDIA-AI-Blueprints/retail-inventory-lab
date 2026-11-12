# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Screen retained threshold candidates and select on a separate validation protocol."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from common.evaluation import read_protocol, write_json
from common.research_evaluation import SOURCE_DIGEST, load_components, run
from common.tuned_ss_policy import TunedSSPolicy


def main() -> None:
    """Evaluate a bounded candidate prefix, then independently validate the shortlist."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidates",
        type=Path,
        default=Path(__file__).with_name("assets") / "candidates.json",
    )
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--max-candidates", type=int, default=96)
    p.add_argument("--finalists", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-envs", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.max_candidates, args.finalists) < 1:
        raise ValueError("Candidate and finalist counts must be positive")
    screening = read_protocol(args.evaluation)
    validation = read_protocol(args.validation)
    if (
        not screening.episode_seeds
        or not validation.episode_seeds
        or set(screening.episode_seeds) & set(validation.episode_seeds)
    ):
        raise ValueError(
            "Screening and validation require disjoint explicit seed labels"
        )
    candidates = json.loads(args.candidates.read_text())[: args.max_candidates]
    if not candidates:
        raise ValueError("No candidates")
    args.output.mkdir(parents=True, exist_ok=False)
    components = load_components(args.device)
    scores = []
    for phase, protocol in [
        ("screening", args.evaluation),
        ("validation", args.validation),
    ]:
        scores = []
        for candidate in candidates:
            output = args.output / phase / candidate["id"]
            run(
                SimpleNamespace(
                    **{**vars(args), "evaluation": protocol, "output": output}
                ),
                components,
                TunedSSPolicy(components.graph, candidate["parameters"]),
                slug="tuned-ss-thresholds",
                inputs=(args.candidates,),
                settings=candidate["parameters"],
            )
            metrics = json.loads((output / "metrics.json").read_text())
            scores.append({**candidate, "metrics": metrics})
        scores.sort(
            key=lambda c: (
                c["metrics"]["mean_total_cost"],
                -c["metrics"]["mean_fill_rate_percentage"],
                -c["metrics"]["mean_service_level_percentage"],
                c["id"],
            )
        )
        candidates = scores[: args.finalists]
    write_json(args.output / "selection.json", scores)
    write_json(
        args.output / "policy.json",
        dict(scenario_source_digest=SOURCE_DIGEST, parameters=scores[0]["parameters"]),
    )


if __name__ == "__main__":
    main()
