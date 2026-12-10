#!/usr/bin/env python3
"""Build the vendored MBPP+ (378) bundle for the expanded-eval job.

Produces:
  mbpp_plus_378.jsonl   -- one evalplus problem dict per line (all 378)
  mbpp_gt_<hash>.pkl    -- evalplus ground-truth pickle (expected outputs),
                           keyed exactly as evalplus.evaluate.CACHE_DIR expects
"""
import json
import os
import pickle
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "0")

import evalplus.data as ed
import evalplus.evaluate as ev

OUT = "/research/workspace/halo-inkling2-mini/phase4"


def main():
    t0 = time.time()
    problems = ed.get_mbpp_plus()
    plus_hash = ed.get_mbpp_plus_hash()
    assert len(problems) == 378, len(problems)
    print(f"loaded {len(problems)} problems, hash={plus_hash}", flush=True)

    with open(f"{OUT}/mbpp_plus_378.pkl", "wb") as f:
        pickle.dump(problems, f)
    print(f"wrote mbpp_plus_378.pkl ({len(problems)} problems) in {time.time()-t0:.0f}s", flush=True)

    # Ground truth (runs canonical solutions through the evalplus sandbox)
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    gt = ev.get_groundtruth(problems, plus_hash, MBPP_OUTPUT_NOT_NONE_TASKS)
    print(f"groundtruth computed in {time.time()-t0:.0f}s", flush=True)

    src_pkl = os.path.join(ev.CACHE_DIR, f"{plus_hash}.pkl")
    dst_pkl = f"{OUT}/mbpp_gt_{plus_hash}.pkl"
    if os.path.exists(src_pkl):
        shutil.copyfile(src_pkl, dst_pkl)
        print(f"copied gt pickle -> {dst_pkl}", flush=True)
    else:
        with open(dst_pkl, "wb") as f:
            pickle.dump(gt, f)
        print(f"wrote gt pickle -> {dst_pkl}", flush=True)

    # sanity: check_correctness on the canonical solution must pass base+plus
    from evalplus.evaluate import check_correctness
    tid = sorted(problems)[0]
    sol = problems[tid]["prompt"] + "\n" + problems[tid]["canonical_solution"]
    res = check_correctness("mbpp", 0, problems[tid], sol, gt[tid], base_only=False,
                            fast_check=True, identifier="sanity", min_time_limit=1.0,
                            gt_time_limit_factor=4.0)
    print("sanity", tid, "base:", res["base"][0], "plus:", res["plus"][0], flush=True)
    print(f"TOTAL {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
