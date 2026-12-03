# Copyright 2024 The Brax Authors.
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

"""Saving/loading of network parameters and metrics (pickle)."""

import pickle
from typing import Any, List, Dict
from etils import epath


def load_params(path: str) -> Any:
    """Loads parameters saved with `save_params`."""
    with epath.Path(path).open("rb") as fin:
        buf = fin.read()
    return pickle.loads(buf)


def save_params(path: str, params: Any):
    """Saves parameters (e.g. the `params` returned by `ppo.train`)."""
    with epath.Path(path).open("wb") as fout:
        fout.write(pickle.dumps(params))


def save_metrics(path: str, metrics: List[Dict[str, Any]]):
    """Saves training/eval metrics."""
    with epath.Path(path).open("wb") as fout:
        fout.write(pickle.dumps(metrics))


def load_metrics(path: str) -> List[Dict[str, Any]]:
    """Loads training/eval metrics."""
    with epath.Path(path).open("rb") as fin:
        buf = fin.read()
    return pickle.loads(buf)


def append_metrics(path: str, new_metrics: List[Dict[str, Any]]):
    """Appends new metrics to existing metrics file."""
    metrics_path = epath.Path(path)
    if metrics_path.exists():
        old_metrics = load_metrics(path)
    else:
        old_metrics = []
    updated_metrics = old_metrics + new_metrics
    save_metrics(path, updated_metrics)
