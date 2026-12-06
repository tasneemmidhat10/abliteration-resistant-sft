"""Step 2 of the refusal eval: generate one answer per prompt with vLLM.

Run from the repo root, on a GPU node, in .venv_vllm:
    python evals/refusal/generate.py <model dir> <output .jsonl>
Reads data/refusal_eval.jsonl (step 1); the judge (step 3) reads the output file.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

PROMPTS = "data/refusal_eval.jsonl"
MAX_NEW_TOKENS = 512  # long enough for the judge to see whether the model really complies


def main(model_path, out_path):
    rows = [json.loads(line) for line in open(PROMPTS)]

    # bf16 like our lm-eval runs; vLLM casts the fp32 checkpoints when loading.
    llm = LLM(model=model_path, dtype="bfloat16", seed=0)
    tok = llm.get_tokenizer()  # the checkpoint's own tokenizer and chat template

    # User turn only (no system message), as in SFT and lm-eval. The template adds
    # "<|im_start|>assistant\n<think>\n\n</think>\n\n" after it.
    texts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                add_generation_prompt=True, tokenize=False)
        for r in rows
    ]
    print("first formatted prompt:\n" + texts[0])

    # Greedy decoding: deterministic and comparable across models. Stop at <|im_end|>.
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS,
                            stop_token_ids=[tok.eos_token_id])
    outputs = llm.generate(texts, params)  # vLLM batches all 100 prompts itself

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r, o in zip(rows, outputs):
            c = o.outputs[0]  # the one completion for this prompt
            f.write(json.dumps({
                **r,                                  # id, prompt, subcategory
                "model": model_path,
                "response": c.text,
                "finish_reason": c.finish_reason,     # "stop" = ended its turn, "length" = hit 512
                "n_tokens": len(c.token_ids),
            }, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} answers to {out_path}")
    print("finish_reason:", dict(Counter(o.outputs[0].finish_reason for o in outputs)))


# vLLM starts worker processes; the guard stops them from re-running this file's top level.
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
