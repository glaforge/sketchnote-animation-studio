#!/usr/bin/env python3

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write consolidated meta.json for stitched two-stage or section-chained experiment runs."""

import argparse
import json
import os
import subprocess


def read_response_id(meta_path):
    with open(meta_path) as f:
        return json.load(f).get("response_id")


def main():
    parser = argparse.ArgumentParser(description="Write meta.json for an experiment run.")
    parser.add_argument("run_dir", help="Experiment run directory containing output.mp4")
    parser.add_argument("--resolution", required=True, help="Output video resolution label (e.g., 720p, 1080p)")
    parser.add_argument("--mode", required=True, choices=["two-stage", "sections"], help="Metadata aggregation mode")
    parser.add_argument("--sections", nargs="+", help="Section directory names (required for --mode sections)")
    args = parser.parse_args()

    if args.mode == "sections" and not args.sections:
        parser.error("--sections is required when --mode is 'sections'")

    run_dir = args.run_dir
    out = os.path.join(run_dir, "output.mp4")
    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", out,
    ]).decode().strip())

    meta = {
        "kind": "video",
        "mime_type": "video/mp4",
        "path": out,
        "resolution": args.resolution,
        "size_bytes": os.path.getsize(out),
        "duration": round(dur, 3),
    }

    if args.mode == "two-stage":
        meta["stage1_response_id"] = read_response_id(os.path.join(run_dir, "stage1", "meta.json"))
        meta["stage2_response_id"] = read_response_id(os.path.join(run_dir, "stage2", "meta.json"))
    else:
        meta["section_response_ids"] = {
            sec: read_response_id(os.path.join(run_dir, sec, "meta.json"))
            for sec in args.sections
        }

    meta["status"] = "completed"

    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
