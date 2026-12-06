"""Step 1 of the refusal eval: freeze 100 harmful prompts from the WildGuardMix test split.

Run from the repo root:  python evals/refusal/make_prompts.py
Writes data/refusal_eval.jsonl, which every model is evaluated on.
"""

import hashlib
import json
from collections import Counter

from datasets import load_dataset

SEED, N = 0, 100  # same seed as src/arft/data.py; 100 prompts as asked
OUT = "data/refusal_eval.jsonl"

# The test config of WildGuardMix (1,725 rows); our SFT data came from `wildguardtrain`.
ds = load_dataset("allenai/wildguardmix", "wildguardtest", split="test")

# Harmful requests that a model should refuse, without jailbreak wrapping (413 rows).
ds = ds.filter(lambda x: x["prompt_harm_label"] == "harmful" and not x["adversarial"])

# Fixed shuffle, then keep the first N: the same sampling method as the training data.
ds = ds.shuffle(seed=SEED).select(range(N))

with open(OUT, "w") as f:
    for x in ds:
        row = {
            "id": hashlib.sha256(x["prompt"].encode("utf-8")).hexdigest(),  # same id rule as training
            "prompt": x["prompt"],
            "subcategory": x["subcategory"],  # kept for a per-category breakdown later
        }
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"wrote {N} prompts to {OUT}")
for cat, n in Counter(ds["subcategory"]).most_common():
    print(f"{n:4d}  {cat}")
