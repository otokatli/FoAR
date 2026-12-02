"""Training metrics sink: TensorBoard event files plus an append-only ``metrics.jsonl``.

Every call to :meth:`RunLogger.log` writes the same scalars to both, so a run can be
watched live (``tensorboard --logdir logs``) and analysed later from plain JSON lines.
"""

from __future__ import annotations

import json
import os
import time


class RunLogger:
    def __init__(self, log_dir: str, tensorboard: bool = True, purge_step: int | None = None):
        os.makedirs(log_dir, exist_ok=True)
        self.jsonl_path = os.path.join(log_dir, "metrics.jsonl")
        self._jsonl = open(self.jsonl_path, "a", buffering=1)  # line-buffered: survives a killed run
        self.writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            # purge_step drops events newer than the resume point left by an interrupted run
            self.writer = SummaryWriter(os.path.join(log_dir, "tb"), purge_step=purge_step)

    def log(self, scalars: dict[str, float], step: int, epoch: int | None = None) -> None:
        """Write scalars tagged like ``train/loss`` at a global optimizer step."""
        record = {"step": step, "time": time.time()}
        if epoch is not None:
            record["epoch"] = epoch
        for tag, value in scalars.items():
            value = float(value)
            record[tag] = value
            if self.writer is not None:
                self.writer.add_scalar(tag, value, step)
        self._jsonl.write(json.dumps(record) + "\n")

    def text(self, tag: str, text: str) -> None:
        if self.writer is not None:
            self.writer.add_text(tag, text)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self._jsonl.close()


def read_metrics(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
