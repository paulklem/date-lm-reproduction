"""Candidate-parallel LESS scorer for Kaggle's two-T4 runtime.

Each spawned worker owns one complete pinned model/LESS attributor and the
complete ordered reference split. Consecutive candidate slices are dispatched
to the workers and merged in their original order. Attribution math remains in
DATE-LM/dattri; this module only schedules independent candidate rows.
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import queue
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def split_candidate_rows(candidates: Sequence[Mapping[str, Any]]) -> tuple[list, list]:
    """Split one consecutive input slice without permuting either shard."""
    split = (len(candidates) + 1) // 2
    return list(candidates[:split]), list(candidates[split:])


def merge_candidate_score_shards(
    shards: Sequence[np.ndarray], candidate_counts: Sequence[int], n_references: int
) -> np.ndarray:
    """Join worker matrices in original shard order, checking row/column counts."""
    if len(shards) != len(candidate_counts) or not shards:
        raise ValueError("Score shards and candidate counts must be nonempty and aligned")
    arrays = [np.asarray(value) for value in shards]
    dtype = arrays[0].dtype
    for array, count in zip(arrays, candidate_counts):
        if array.shape != (count, n_references) or array.dtype != dtype:
            raise ValueError("Worker score shard has unexpected shape or dtype")
        if not np.isfinite(array).all():
            raise ValueError("Worker score shard contains nonfinite values")
    return np.concatenate(arrays, axis=0)


def _worker_main(device_index: int, init: dict[str, Any], commands, responses) -> None:
    scorer = None
    try:
        import torch

        torch.cuda.set_device(device_index)
        seed = int(init["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        project_src = str(Path(init["project_dir"]) / "src")
        patched_repo = str(Path(init["patched_repo"]))
        sys.path.insert(0, project_src)
        sys.path.insert(0, str(Path(patched_repo) / "methods"))
        sys.path.insert(0, patched_repo)

        from date_lm_project.upstream_imports import activate_upstream_dattri
        from date_lm_project.upstream_chunk_scorer import PinnedDateLmChunkScorer

        activate_upstream_dattri(patched_repo)
        upstream = importlib.import_module("methods.dattri")
        from omegaconf import OmegaConf

        config = OmegaConf.load(init["config_path"])
        config.method = "LESS"
        config.base_model_path = init["base_model_path"]
        config.checkpoint = init["checkpoint"]
        config.device = f"cuda:{device_index}"
        scorer = PinnedDateLmChunkScorer(
            upstream_module=upstream,
            config=config,
            method="LESS",
            base_model_path=init["base_model_path"],
            checkpoint=init["checkpoint"],
            device=f"cuda:{device_index}",
        )
        scorer.set_references(init["references"], init["reference_hashes"])
        torch.cuda.synchronize(device_index)
        responses.put(("ready", device_index, _snapshot(torch, device_index)))

        while True:
            message = commands.get()
            operation = message[0]
            if operation == "stop":
                break
            if operation == "snapshot":
                responses.put(("snapshot", device_index, _snapshot(torch, device_index)))
                continue
            if operation == "reset_peaks":
                torch.cuda.reset_peak_memory_stats(device_index)
                responses.put(("reset_peaks", device_index, True))
                continue
            if operation != "score":
                raise RuntimeError(f"Unknown two-GPU LESS worker operation: {operation}")

            task_id, candidates, references = message[1:]
            started = time.perf_counter()
            raw = scorer(candidates, references)
            torch.cuda.synchronize(device_index)
            array = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
            responses.put(("score", device_index, task_id, array, {
                **_snapshot(torch, device_index),
                "score_elapsed_seconds": time.perf_counter() - started,
                "candidate_count": len(candidates),
            }))
    except BaseException as exc:
        try:
            responses.put(("error", device_index, type(exc).__name__, str(exc), traceback.format_exc()))
        except Exception:
            pass
    finally:
        if scorer is not None:
            scorer.release()


def _snapshot(torch, device_index: int) -> dict[str, Any]:
    import resource

    free, total = torch.cuda.mem_get_info(device_index)
    return {
        "device_index": device_index,
        "name": torch.cuda.get_device_name(device_index),
        "total_bytes": int(total),
        "free_bytes": int(free),
        "allocated_bytes": int(torch.cuda.memory_allocated(device_index)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device_index)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device_index)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device_index)),
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }


class TwoGpuLessScorer:
    """Keep one pinned LESS scorer resident on each of two CUDA devices."""

    def __init__(
        self,
        *,
        project_dir: str | Path,
        patched_repo: str | Path,
        config_path: str | Path,
        base_model_path: str,
        checkpoint: str,
        references: Sequence[Mapping[str, Any]],
        reference_hashes: Sequence[str],
        seed: int = 5307,
        device_indices: Sequence[int] = (0, 1),
        startup_timeout_seconds: int = 1800,
        response_timeout_seconds: int = 1800,
    ) -> None:
        if len(device_indices) != 2 or len(set(device_indices)) != 2:
            raise ValueError("Two-GPU LESS requires exactly two distinct device indices")
        if not references or len(references) != len(reference_hashes):
            raise ValueError("The complete nonempty reference split and hashes must align")
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("Two-GPU LESS requested, but fewer than two CUDA devices are visible")
        self.devices = tuple(int(value) for value in device_indices)
        self.response_timeout_seconds = response_timeout_seconds
        self._references = references
        self._reference_hashes = reference_hashes
        self._reference_ids = [str(row.get("data_id", "")) for row in references]
        self._context = mp.get_context("spawn")
        self._responses = self._context.Queue()
        self._commands = {device: self._context.Queue() for device in self.devices}
        self._processes = {}
        self._task = 0
        self._last_worker_stats: dict[int, dict[str, Any]] = {}
        init = {
            "project_dir": str(Path(project_dir).resolve()),
            "patched_repo": str(Path(patched_repo).resolve()),
            "config_path": str(Path(config_path).resolve()),
            "base_model_path": base_model_path,
            "checkpoint": checkpoint,
            "references": [dict(row) for row in references],
            "reference_hashes": list(reference_hashes),
            "seed": int(seed),
        }
        try:
            for device in self.devices:
                process = self._context.Process(
                    target=_worker_main,
                    args=(device, init, self._commands[device], self._responses),
                    name=f"date-lm-less-cuda-{device}",
                )
                process.start()
                self._processes[device] = process
            ready = {}
            deadline = time.monotonic() + startup_timeout_seconds
            while len(ready) < len(self.devices):
                item = self._get_response(deadline)
                if item[0] == "error":
                    self._raise_worker_error(item)
                if item[0] != "ready":
                    raise RuntimeError(f"Unexpected worker startup response: {item[0]}")
                ready[item[1]] = item[2]
            self._last_worker_stats = ready
        except BaseException:
            self.close(force=True)
            raise

    def _get_response(self, deadline: float):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for a two-GPU LESS worker")
            try:
                return self._responses.get(timeout=min(5.0, remaining))
            except queue.Empty:
                exited = [
                    (device, process.exitcode)
                    for device, process in self._processes.items()
                    if process.exitcode is not None
                ]
                if exited:
                    raise RuntimeError(
                        f"Two-GPU LESS worker exited without a result: {exited}"
                    )

    @staticmethod
    def _raise_worker_error(message) -> None:
        _, device, kind, detail, trace = message
        raise RuntimeError(f"LESS worker on cuda:{device} failed ({kind}): {detail}\n{trace}")

    def set_references(self, references, hashes) -> None:
        ids = [str(row.get("data_id", "")) for row in references]
        expected = [str(row.get("data_id", "")) for row in self._references]
        if ids != expected or list(hashes) != self._reference_hashes:
            raise ValueError("Both LESS workers must retain the unchanged complete reference set")

    def __call__(self, candidates, references):
        ids = [str(row.get("data_id", "")) for row in references]
        if ids != self._reference_ids:
            raise ValueError("Two-GPU LESS was not given the complete ordered reference set")
        if not candidates:
            raise ValueError("Candidate chunk is empty")
        shards = split_candidate_rows(candidates)
        self._task += 1
        task_id = self._task
        active = []
        offsets = {}
        start = 0
        for device, shard in zip(self.devices, shards):
            if shard:
                offsets[device] = (start, start + len(shard))
                start += len(shard)
                self._commands[device].put(("score", task_id, shard, list(references)))
                active.append(device)
        arrays = {}
        deadline = time.monotonic() + self.response_timeout_seconds
        while len(arrays) < len(active):
            item = self._get_response(deadline)
            if item[0] == "error":
                self._raise_worker_error(item)
            if item[0] != "score" or item[2] != task_id:
                raise RuntimeError("Received an out-of-order response from a LESS worker")
            arrays[item[1]] = (item[3], item[4])
        ordered = []
        counts = []
        for device in active:
            begin, end = offsets[device]
            array, stats = arrays[device]
            if array.shape != (end - begin, len(references)):
                raise ValueError(f"cuda:{device} returned malformed score shape {array.shape}")
            ordered.append(array)
            counts.append(end - begin)
            self._last_worker_stats[device] = stats
        return merge_candidate_score_shards(ordered, counts, len(references))

    @property
    def config(self):
        return {
            "method": "LESS",
            "execution_mode": "two_gpu_candidate_parallel",
            "device_indices": list(self.devices),
            "devices": [self._last_worker_stats.get(i, {}).get("name") for i in self.devices],
        }

    @property
    def attributor(self):
        # The upstream implementation is retained in worker processes. This
        # property deliberately prevents the caller from implying it lives in
        # the notebook process.
        return None

    def _request_snapshots(self, reset: bool = False) -> dict[int, dict[str, Any]]:
        operation = "reset_peaks" if reset else "snapshot"
        for device in self.devices:
            self._commands[device].put((operation,))
        completed = set()
        result = {}
        deadline = time.monotonic() + self.response_timeout_seconds
        while len(completed) < len(self.devices):
            item = self._get_response(deadline)
            if item[0] == "error":
                self._raise_worker_error(item)
            if item[0] != operation:
                raise RuntimeError(f"Unexpected worker response during {operation}: {item[0]}")
            completed.add(item[1])
            if not reset:
                result[item[1]] = item[2]
        if not reset:
            self._last_worker_stats.update(result)
        return result

    def before_chunk(self) -> None:
        self._request_snapshots(reset=True)

    def synchronize(self) -> None:
        self._request_snapshots(reset=False)

    def memory_snapshot(self) -> dict[str, Any]:
        devices = self._request_snapshots(reset=False)
        cpu_peaks = [v.get("process_peak_rss_bytes") for v in devices.values()]
        return {
            "available": True,
            "name": " + ".join(v["name"] for v in devices.values()),
            "total_bytes": sum(v["total_bytes"] for v in devices.values()),
            "free_bytes": sum(v["free_bytes"] for v in devices.values()),
            "allocated_bytes": sum(v["allocated_bytes"] for v in devices.values()),
            "reserved_bytes": sum(v["reserved_bytes"] for v in devices.values()),
            "max_allocated_bytes": sum(v["max_allocated_bytes"] for v in devices.values()),
            "max_reserved_bytes": sum(v["max_reserved_bytes"] for v in devices.values()),
            "devices": [devices[i] for i in self.devices if i in devices],
            "worker_peak_process_rss_bytes": max(cpu_peaks) if cpu_peaks else None,
        }

    def release(self) -> None:
        self.close()

    def close(self, force: bool = False) -> None:
        for device in self._processes:
            try:
                self._commands[device].put(("stop",))
            except Exception:
                pass
        for process in self._processes.values():
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for channel in [*self._commands.values(), self._responses]:
            try:
                channel.close()
                channel.join_thread()
            except Exception:
                pass
        self._processes.clear()

    @property
    def _reference_ids(self):
        return getattr(self, "__reference_ids", [])

    @_reference_ids.setter
    def _reference_ids(self, value):
        self.__reference_ids = list(value)

    @property
    def _reference_hashes(self):
        return getattr(self, "__reference_hashes", [])

    @_reference_hashes.setter
    def _reference_hashes(self, value):
        self.__reference_hashes = list(value)

    @property
    def _references(self):
        return getattr(self, "__references", [])

    @_references.setter
    def _references(self, value):
        self.__references = [dict(row) for row in value]
