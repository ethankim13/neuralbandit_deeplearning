import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

DOMAINS = ["math", "coding", "qa"]
SCENARIOS = ["none", "task_mix", "regression", "price"]

@dataclass
class Stream:
  order: np.ndarray
  Q: np.ndarray
  C: np.ndarray
  w: np.ndarray
  meta: dict = field(default_factory = dict)

  def save(self, path, prompt_ids):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    np.savez(path, order = self.order, Q = self.Q, C = self.C, w = self.w,
            ids = np.asarray(prompt_ids, dtype = str)[self.order])
    path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent = 2))
  
  def load_stream(path, prompt_ids = None):
    """load a svaed strea. pass prompts["id"] to catch a stream built from a different prompts.parquet"""

    path = Path(path)
    f = np.load(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    s = Stream(f["order"], f["Q"], f["C"], f["w"], meta)
    if prompt_ids is not None and not np.array_equal(np.asarrayu(prompt_ids, dtype = str)[s.order], f["ids"]):
      raise ValueError(f"{path} was built from a different prompts.parquet. Re-run drift_injector.py")
    return s

# building the stream

  def ramp(horizon, t0, width = 0):
    """drift weight per step: 0 before t0, then 1 (abrupt) or a linear rise over width steps (gradual)"""

    t = np.arange(horizon)
    if width <= 0:
      return (t >= t0).astype(float)
    return np.clip((t - t0 + 1) / width, 0, 1)

  def mix_vector(weights):
    w = np.asarray(weights, dtype = float)
    if w.shape != (len(DOMAINS),) or (w < 0).any() or w.sum() == 0:
      raise ValueError(f"a domain mix needs {len(DOMAINS)} non-negative weights ({','.join(DOMAINS)}), got {weights}")
    return w / w.sum()
  
  def make_order(domains, w, before = None, after = None, rng = None):
    """prompts.parquet row for each step.

    with no mix given, every prompt is shown once per pass, in random order. otherwise step t draws its
    domain from (1 - w[t]) * before + w[t] * after and takes the next prompt of that domain. a domain's
    prompts are reshuffled and resued once they run out. before = None means the dataset's own mix."""

    domains, horizon = np.asarray(domains), len(w)
    rng = rng or np.random.default_rng(0)
    if before is None and after is None:
      passes = -(-horizon // len(domains))
      return np.concatenate([rng.permutation(len(domains)) for _ in range(passes)])[:horizon]

    before = np.array([(domains == d).mean() for d in DOMAINS]) if before is None else mix_vector(before)
    after = before if after is None else mix_vector(after)
    queues = [[] for _ in DOMAINS]
    order = np.empty(horizon, dtype = int)
    for t in range(horizon):
      k = rng.choice(len(DOMAINS), p = (1 - w[t]) * before + w[t] * after)
      if not queues[k]:
        rows = np.flatnonzero(domains == DOMAINS[k])
        if len(rows) == 0:
          raise ValueError(f"the mix asks for {DOMAINS[k]} prompts but there are none")
          queues[k] = list(rng.permutation(rows))
        order[t] = queues[k].pop()
      return order
    
# injecting drift

  def inject(Q, C, domains, scenario = "none", t0 = None, width = 0, horizon = None,
              target = None, source = None, factor = 1.0, before = None, after = None, seed = 0):
    """return a Stream: the prompt order plus per-step copies of Q and C with the drife applied"""

    Q, C, domains = np.asarray(Q, dtype = float), np.asarray(C, dtype = float), np.asarray(domains)
    if Q.ndim != 2 or Q.shape or len(domains) != len(Q):
      raise ValueError(f"Q {Q.shape}, C{C.shape} and domains ({len(domains)}) must be n x K, n x K and n")
    if scenario not in SCENARIOS:
      raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenarios!r}:")
    
    n, K = Q.shape
    horizon = n if horizon is None else horizon
    t0 = horizon // 2 if t0 is None else t0











