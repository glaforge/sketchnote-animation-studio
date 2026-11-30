#!/usr/bin/env python3
"""Split a run's prompt.txt into per-section prompt files inside <run_dir>/sec_0k/."""

import argparse
import os
import re


def main():
    parser = argparse.ArgumentParser(description="Extract per-section prompts from prompt.txt.")
    parser.add_argument("run_dir", help="Experiment run directory containing prompt.txt")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["per-section", "two-stage", "two-stage-split"],
        help="Prompt extraction mode",
    )
    parser.add_argument("--num-sections", type=int, required=True, help="Number of sections (1..N)")
    parser.add_argument(
        "--short-sections",
        type=int,
        nargs="*",
        default=[],
        help="1-based section indices that use the Stage A 5s prompt in two-stage-split mode",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    with open(os.path.join(run_dir, "prompt.txt")) as f:
        txt = f.read()

    if args.mode == "per-section":
        for k in range(1, args.num_sections + 1):
            m = re.search(rf"\[sec_{k:02d} \([^\)]+\)\]\n(.*?)(?=\n\[sec_0|\Z)", txt, re.S)
            assert m, f"Missing prompt for sec_{k:02d}"
            sec_dir = os.path.join(run_dir, f"sec_{k:02d}")
            os.makedirs(sec_dir, exist_ok=True)
            with open(os.path.join(sec_dir, "prompt.txt"), "w") as f:
                f.write(m.group(1).strip() + "\n")
    elif args.mode == "two-stage":
        ma = re.search(r"\[Stage A[^\]]*\]\n(.*?)(?=\n\[Stage B)", txt, re.S)
        mb = re.search(r"\[Stage B[^\]]*\]\n(.*)", txt, re.S)
        assert ma and mb, "Missing Stage A/B prompts"
        for k in range(1, args.num_sections + 1):
            sdir = os.path.join(run_dir, f"sec_{k:02d}")
            os.makedirs(sdir, exist_ok=True)
            with open(os.path.join(sdir, "stageA_prompt.txt"), "w") as f:
                f.write(ma.group(1).strip() + "\n")
            with open(os.path.join(sdir, "stageB_prompt.txt"), "w") as f:
                f.write(mb.group(1).strip() + "\n")
    elif args.mode == "two-stage-split":
        ma5 = re.search(r"\[Stage A 5s[^\]]*\]\n(.*?)(?=\n\[Stage A 6s)", txt, re.S)
        ma6 = re.search(r"\[Stage A 6s[^\]]*\]\n(.*?)(?=\n\[Stage B 6s)", txt, re.S)
        mb6 = re.search(r"\[Stage B 6s[^\]]*\]\n(.*)", txt, re.S)
        assert ma5 and ma6 and mb6, "Missing Stage A/B prompts"
        short_set = set(args.short_sections)
        for k in range(1, args.num_sections + 1):
            sdir = os.path.join(run_dir, f"sec_{k:02d}")
            os.makedirs(sdir, exist_ok=True)
            pa = ma5.group(1).strip() if k in short_set else ma6.group(1).strip()
            with open(os.path.join(sdir, "stageA_prompt.txt"), "w") as f:
                f.write(pa + "\n")
            with open(os.path.join(sdir, "stageB_prompt.txt"), "w") as f:
                f.write(mb6.group(1).strip() + "\n")


if __name__ == "__main__":
    main()
