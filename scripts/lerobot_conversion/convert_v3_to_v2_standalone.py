"""Standalone converter: LeRobot v3.0 → v2.1 (no lerobot package required).

Usage:
    python3 convert_v3_to_v2_standalone.py --root /data --repo-id unitreerobotics/G1_Dex3_BlockStacking_Dataset

The script:
  1. Reads the v3.0 dataset from <root>/<repo-id>
  2. Converts consolidated parquet + concatenated video files → per-episode layout
  3. Writes the v2.1 result back to the same path (v3.0 backup at <path>_v30)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import jsonlines
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ── constants that mirror lerobot internals ────────────────────────────────────

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
DEFAULT_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_DIR = "meta/episodes"
LEGACY_EPISODES_PATH = "meta/episodes.jsonl"
LEGACY_EPISODES_STATS_PATH = "meta/episodes_stats.jsonl"
LEGACY_TASKS_PATH = "meta/tasks.jsonl"
LEGACY_DATA_PATH_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
LEGACY_VIDEO_PATH_TEMPLATE = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)
MIN_VIDEO_DURATION = 1e-6
V21 = "v2.1"
V30 = "v3.0"


# ── minimal lerobot utility replacements ──────────────────────────────────────

def _to_serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    return value


def load_info(root: Path) -> dict:
    with open(root / "meta" / "info.json") as f:
        return json.load(f)


def write_info(info: dict, root: Path) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    with open(root / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=4)


def load_tasks(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "meta" / "tasks.parquet")


def unflatten_dict(flat: dict, sep: str = "/") -> dict:
    result: dict = {}
    for key, value in flat.items():
        parts = key.split(sep)
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return result


def serialize_dict(d: dict) -> dict:
    return _to_serializable(d)


# ── conversion helpers (ported from original convert_v3_to_v2.py) ─────────────

def validate_local_dataset_version(local_path: Path) -> None:
    info = load_info(local_path)
    version = info.get("codebase_version", "unknown")
    if version != V30:
        raise ValueError(
            f"Dataset version is '{version}', expected '{V30}'. "
            "This script only converts v3.0 → v2.1."
        )


def load_episode_records(root: Path) -> list[dict[str, Any]]:
    episodes_dir = root / EPISODES_DIR
    pq_paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
    if not pq_paths:
        raise FileNotFoundError(f"No episode parquet files found in {episodes_dir}.")
    records: list[dict[str, Any]] = []
    for pq_path in pq_paths:
        table = pq.read_table(pq_path)
        records.extend(table.to_pylist())
    records.sort(key=lambda r: int(r["episode_index"]))
    return records


def convert_tasks(root: Path, new_root: Path) -> None:
    logging.info("Converting tasks.parquet → tasks.jsonl")
    tasks = load_tasks(root).sort_values("task_index")
    out_path = new_root / LEGACY_TASKS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(out_path, mode="w") as writer:
        for task, row in tasks.iterrows():
            writer.write({"task_index": int(row["task_index"]), "task": _to_serializable(task)})


def convert_info(
    root: Path,
    new_root: Path,
    episode_records: list[dict[str, Any]],
    video_keys: list[str],
) -> None:
    logging.info("Updating info.json to v2.1 schema")
    info = load_info(root)
    total_episodes = info.get("total_episodes") or len(episode_records)
    chunks_size = info.get("chunks_size", DEFAULT_CHUNK_SIZE)
    info["codebase_version"] = V21
    info["data_path"] = LEGACY_DATA_PATH_TEMPLATE
    info["video_path"] = LEGACY_VIDEO_PATH_TEMPLATE if video_keys else None
    info.pop("data_files_size_in_mb", None)
    info.pop("video_files_size_in_mb", None)
    for ft in info["features"].values():
        if ft.get("dtype") != "video":
            ft.pop("fps", None)
    info["total_chunks"] = math.ceil(total_episodes / chunks_size) if total_episodes > 0 else 0
    info["total_videos"] = total_episodes * len(video_keys)
    write_info(info, new_root)


def _group_by_data_file(records: Iterable[dict]) -> dict[tuple[int, int], list[dict]]:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in records:
        grouped[(int(r["data/chunk_index"]), int(r["data/file_index"]))].append(r)
    return grouped


def convert_data(root: Path, new_root: Path, episode_records: list[dict], chunks_size: int) -> None:
    logging.info("Converting consolidated parquet files → per-episode files")
    grouped = _group_by_data_file(episode_records)
    for (chunk_idx, file_idx), records in tqdm.tqdm(grouped.items(), desc="data"):
        src = root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        table = pq.read_table(src)
        records = sorted(records, key=lambda r: int(r["dataset_from_index"]))
        file_offset = int(records[0]["dataset_from_index"])
        for rec in records:
            ep_idx = int(rec["episode_index"])
            start = int(rec["dataset_from_index"]) - file_offset
            stop = int(rec["dataset_to_index"]) - file_offset
            ep_table = table.slice(start, stop - start)
            dest_chunk = ep_idx // chunks_size
            dest = new_root / LEGACY_DATA_PATH_TEMPLATE.format(
                episode_chunk=dest_chunk, episode_index=ep_idx
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(ep_table, dest)


def _group_by_video_file(records: Iterable[dict], video_key: str) -> dict[tuple[int, int], list[dict]]:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    ck, fk = f"videos/{video_key}/chunk_index", f"videos/{video_key}/file_index"
    for r in records:
        if ck in r and fk in r and r[ck] is not None and r[fk] is not None:
            grouped[(int(r[ck]), int(r[fk]))].append(r)
    return grouped


def _extract_video_segment(src: Path, dst: Path, start: float, end: float) -> None:
    duration = max(end - start, MIN_VIDEO_DURATION)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.6f}", "-i", str(src),
        "-t", f"{duration:.6f}", "-c", "copy", "-avoid_negative_ts", "1", "-y", str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=300, capture_output=True)


def convert_videos(
    root: Path,
    new_root: Path,
    episode_records: list[dict],
    video_keys: list[str],
    chunks_size: int,
) -> None:
    if not video_keys:
        return
    logging.info("Splitting concatenated MP4 files → per-episode files")
    for video_key in video_keys:
        grouped = _group_by_video_file(episode_records, video_key)
        for (chunk_idx, file_idx), records in tqdm.tqdm(
            grouped.items(), desc=f"videos/{video_key}"
        ):
            src = root / DEFAULT_VIDEO_PATH.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            records = sorted(records, key=lambda r: float(r[f"videos/{video_key}/from_timestamp"]))
            for rec in records:
                ep_idx = int(rec["episode_index"])
                t_start = float(rec[f"videos/{video_key}/from_timestamp"])
                t_end = float(rec[f"videos/{video_key}/to_timestamp"])
                dest_chunk = ep_idx // chunks_size
                dst = new_root / LEGACY_VIDEO_PATH_TEMPLATE.format(
                    episode_chunk=dest_chunk, video_key=video_key, episode_index=ep_idx
                )
                _extract_video_segment(src, dst, t_start, t_end)


def convert_episodes_metadata(new_root: Path, episode_records: list[dict]) -> None:
    logging.info("Writing episodes.jsonl and episodes_stats.jsonl")
    eps_path = new_root / LEGACY_EPISODES_PATH
    stats_path = new_root / LEGACY_EPISODES_STATS_PATH
    eps_path.parent.mkdir(parents=True, exist_ok=True)
    skip_keys = {"data/chunk_index", "data/file_index", "dataset_from_index", "dataset_to_index"}
    with (
        jsonlines.open(eps_path, mode="w") as ep_writer,
        jsonlines.open(stats_path, mode="w") as stats_writer,
    ):
        for rec in sorted(episode_records, key=lambda r: int(r["episode_index"])):
            ep = {
                k: _to_serializable(v)
                for k, v in rec.items()
                if not any(k.startswith(p) for p in ("data/", "videos/", "stats/", "meta/"))
                and k not in skip_keys
            }
            if "length" not in ep and "dataset_from_index" in rec and "dataset_to_index" in rec:
                ep["length"] = int(rec["dataset_to_index"]) - int(rec["dataset_from_index"])
            ep_writer.write(ep)
            stats_flat = {k: rec[k] for k in rec if k.startswith("stats/")}
            stats_nested = unflatten_dict(stats_flat).get("stats", {})
            stats_writer.write({
                "episode_index": int(rec["episode_index"]),
                "stats": serialize_dict(stats_nested),
            })


def copy_global_stats(root: Path, new_root: Path) -> None:
    src = root / "meta" / "stats.json"
    if src.exists():
        dst = new_root / "meta" / "stats.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def convert_dataset(repo_id: str, root: str | Path) -> None:
    dataset_root = Path(root) / repo_id

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root}. "
            "Download it first with: huggingface-cli download "
            f"{repo_id} --repo-type dataset --local-dir {dataset_root}"
        )

    validate_local_dataset_version(dataset_root)

    episode_records = load_episode_records(dataset_root)
    info = load_info(dataset_root)
    video_keys = [k for k, ft in info["features"].items() if ft.get("dtype") == "video"]
    chunks_size = info.get("chunks_size", DEFAULT_CHUNK_SIZE)

    backup_root = dataset_root.parent / f"{dataset_root.name}_{V30}"
    new_root = dataset_root.parent / f"{dataset_root.name}_{V21}"

    if backup_root.is_dir():
        shutil.rmtree(backup_root)
    if new_root.is_dir():
        shutil.rmtree(new_root)
    new_root.mkdir(parents=True, exist_ok=True)

    convert_info(dataset_root, new_root, episode_records, video_keys)
    copy_global_stats(dataset_root, new_root)
    convert_tasks(dataset_root, new_root)
    convert_data(dataset_root, new_root, episode_records, chunks_size)
    convert_videos(dataset_root, new_root, episode_records, video_keys, chunks_size)
    convert_episodes_metadata(new_root, episode_records)

    logging.info("Moving v3.0 backup → %s", backup_root)
    shutil.move(str(dataset_root), str(backup_root))
    logging.info("Moving v2.1 result → %s", dataset_root)
    shutil.move(str(new_root), str(dataset_root))
    logging.info("Conversion complete: %s", dataset_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    convert_dataset(repo_id=args.repo_id, root=args.root)
