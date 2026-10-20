"""LLM agent for the failure search: at each step the model reads the wafer description and the
results so far, then chooses its next action.

  v2  one action: propose a batch of perturbations
  v3  two actions: propose a batch, or call the shrink tool on a failing setting
      (failure_search.greedy_shrink, the same tool the tpe_shrink control uses)

The model runs locally (Qwen3-4B-Instruct-2507 via transformers on the GPU). The agent sees
exactly what the other searchers see: the knob ranges, the classifier's output per query,
and the remaining budget, plus a short description of the wafer. Replies that cannot be
parsed are padded with random proposals and counted, so unreliable output costs the agent in
the comparison instead of being hidden.
"""
import json
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from failure_search import SPACE, clip_params, greedy_shrink
from wafer import BOUNDS, CLASSES, MAX_FAIL_GROWTH, MIN_RETENTION

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width"]
MAX_SHRINK_QUERIES = 12

OCCLUSION_TEXT = {
    "remove": "cut an angular sector out of the wafer map (as if it was never tested)",
    "pass": "make failing dies inside an angular sector read as passing (a local test escape)",
}


def system_prompt(version, occl_mode):
    # The two-phase guidance was added after the smoke test: the first prompt only said
    # "explore, then refine", and the model kept proposing tiny perturbations on a Near-full
    # wafer whose margin stayed at +1.00 for all 40 queries.
    phase2 = ("2. Once you have a failure, call the shrink tool on your smallest failure. Afterwards,\n"
              "   try other knob combinations: a different knob may give an even smaller failure."
              if version == "v3" else
              "2. Once you have a failure, shrink it: lower the knobs that matter least, one at a time, and\n"
              "   keep the knob that caused the failure.")
    if version == "v3":
        reply = f"""Each reply chooses ONE action and is JSON only, no other text:
A) propose: {{"reasoning": "<at most 20 words>", "action": "propose", "candidates": [[coarsen, p_add, p_drop, occl_center, occl_width], ...]}}
   Give exactly the number of candidates requested, each different from everything already tried.
B) shrink:  {{"reasoning": "<at most 20 words>", "action": "shrink", "base": [coarsen, p_add, p_drop, occl_center, occl_width], "max_queries": N}}
   Starting from a FAILING setting, the tool tries switching each knob off or halving it, keeps any
   change that still fails, and repeats until nothing smaller fails or N queries (N <= {MAX_SHRINK_QUERIES}) are used.
   It is wasted on a setting that does not fail."""
    else:
        reply = """Reply with JSON only, no other text:
{"reasoning": "<at most 20 words>", "candidates": [[coarsen, p_add, p_drop, occl_center, occl_width], ...]}
Give exactly the number of candidates requested, each different from everything already tried."""
    return f"""You are a test engineer looking for weaknesses in a wafer-map defect classifier.
You pick perturbations to apply to ONE wafer map, and you see how the classifier responds.

Goal: find VALID perturbations that make the classifier predict the WRONG class, using the
smallest possible magnitude. Work in two phases:
1. While there is no failure yet, be bold: try each knob alone at or near its maximum, then
   strong combinations, to learn which knob moves the margin. Small perturbations are useless
   if the margin is still near +1.
{phase2}

Knobs (all applied together; 0, or 1 for coarsen, switches a knob off):
- coarsen 1 to {BOUNDS['coarsen']}: pool test results over coarsen x coarsen blocks (lower resolution). Cost (coarsen-1)/{BOUNDS['coarsen'] - 1}.
- p_add 0-{BOUNDS['p_add']}: share of passing dies turned into failures (random noise). Cost p_add/{BOUNDS['p_add']}.
- p_drop 0-{BOUNDS['p_drop']}: share of failing dies turned into passes (missed failures). Cost p_drop/{BOUNDS['p_drop']}.
- occl_center 0-360 and occl_width 0-{BOUNDS['occl_width']}: {OCCLUSION_TEXT[occl_mode]}.
  occl_width is the sector's share of the full circle. Cost occl_width/{BOUNDS['occl_width']}.
  Angles: 0 = right, 90 = down, 180 = left, 270 = up (image coordinates).
magnitude = sum of the costs (0 to 4).
A perturbation is INVALID (never counts) if fewer than {MIN_RETENTION:.0%} of the original clustered failing dies are
still failing, or if it changes the share of failing dies by more than {MAX_FAIL_GROWTH:.0%} of the wafer's dies (up or down).
margin = P(true class) - max P(other class); a failure is margin < 0 on a valid perturbation.

{reply}"""


def describe_wafer(m, y):
    fails = np.argwhere(m == 2)
    dies = np.argwhere(m > 0)
    h, w = m.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    radius = np.hypot(dies[:, 0] - cy, dies[:, 1] - cx).max()
    fy, fx = fails.mean(0)
    ang = np.degrees(np.arctan2(fy - cy, fx - cx)) % 360
    r = np.hypot(fy - cy, fx - cx) / radius
    spread = np.hypot(fails[:, 0] - fy, fails[:, 1] - fx).mean() / radius
    # 24x24 thumbnail: '.' passing area, 'X' cell with failing dies, ' ' outside the wafer
    step_y, step_x = max(1, h // 24), max(1, w // 24)
    lines = []
    for i in range(0, h, step_y):
        row = ""
        for j in range(0, w, step_x):
            cell = m[i:i + step_y, j:j + step_x]
            row += "X" if (cell == 2).any() else ("." if (cell > 0).any() else " ")
        lines.append(row.rstrip())
    return (f"True class: {CLASSES[y]}. Dies: {len(dies)}, failing: {len(fails)} ({len(fails) / len(dies):.1%}).\n"
            f"Failing-die centroid: angle {ang:.0f} deg, radius {r:.2f} (0 = centre, 1 = edge); "
            f"mean distance of failing dies from that centroid: {spread:.2f} wafer radii.\n"
            "Thumbnail (X = failing dies):\n" + "\n".join(lines))


def fmt(rec):
    vals = ", ".join(f"{k}={rec[k]:.3g}" for k in KNOBS)
    tag = "FAILURE" if rec["failure"] else ("invalid" if not rec["valid"] else "ok")
    via = " (shrink tool)" if rec.get("source") == "shrink" else ""
    return (f"[{vals}] -> pred {CLASSES[rec['pred']]}, margin {rec['margin']:+.2f}, "
            f"magnitude {rec['magnitude']:.2f}, {tag}{via}")


def history_view(records, limit=18):
    """Failures with the smallest magnitude, the closest calls, and the latest queries."""
    if not records:
        return "No queries yet."
    fails = sorted([r for r in records if r["failure"]], key=lambda r: r["magnitude"])[:6]
    close = sorted([r for r in records if r["valid"] and not r["failure"]], key=lambda r: r["margin"])[:6]
    shown, seen = [], set()
    for r in fails + close + records[-6:]:
        if r["query"] not in seen:
            seen.add(r["query"])
            shown.append(r)
    best = f"Best failure so far: magnitude {fails[0]['magnitude']:.2f}." if fails else "No failure yet."
    n_inv = sum(not r["valid"] for r in records)
    return (f"{len(records)} queries so far, {sum(r['failure'] for r in records)} failures, {n_inv} invalid. {best}\n"
            + "\n".join(fmt(r) for r in shown[:limit]))


def _setting(c):
    if isinstance(c, (list, tuple)) and len(c) == len(KNOBS):
        return clip_params(dict(zip(KNOBS, c)))
    if isinstance(c, dict):
        return clip_params(c)
    return None


def parse(text, k):
    """Return (action, payload): ("propose", [settings]) or ("shrink", (setting, max_queries)).
    ("propose", []) means the reply could not be used."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return "propose", []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "propose", []
    if obj.get("action") == "shrink":
        base = _setting(obj.get("base"))
        try:
            n = int(obj.get("max_queries", 8))
        except (TypeError, ValueError):
            n = 8
        if base is not None:
            return "shrink", (base, max(1, min(n, MAX_SHRINK_QUERIES)))
        return "propose", []
    cands = [s for s in (_setting(c) for c in obj.get("candidates", [])) if s is not None]
    return "propose", cands[:k]


class LocalLLM:
    def __init__(self, model_id=MODEL_ID):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()

    @torch.no_grad()
    def chat(self, system, user, max_new_tokens=500, temperature=0.7):
        text = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)
        inputs = self.tok([text], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=temperature, top_p=0.8, top_k=20)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), int(inputs["input_ids"].shape[1]), int(len(new))


class AgentSearcher:
    def __init__(self, llm=None, version="v3", batch=10):
        self.llm = llm or LocalLLM()
        self.version = version
        self.batch = batch
        self.transcripts = []

    def __call__(self, prob, rng):
        stats = {"llm_calls": 0, "parse_failures": 0, "padded": 0, "duplicates": 0,
                 "shrink_calls": 0, "shrink_queries": 0, "shrink_on_non_failure": 0,
                 "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0}
        system = system_prompt(self.version, prob.occl_mode)
        wafer_text = describe_wafer(prob.m, prob.y)
        tried = set()
        while prob.remaining > 0:
            k = min(self.batch, prob.remaining)
            ask = (f"Propose {k} candidates." if self.version == "v2"
                   else f"Choose an action (propose {k} candidates, or shrink).")
            user = (f"{wafer_text}\n\nResults so far:\n{history_view(prob.records)}\n\n"
                    f"Remaining budget: {prob.remaining} queries. {ask}")
            t0 = time.time()
            reply, n_in, n_out = self.llm.chat(system, user)
            stats["llm_seconds"] += time.time() - t0
            stats["llm_calls"] += 1
            stats["tokens_in"] += n_in
            stats["tokens_out"] += n_out
            action, payload = parse(reply, k)
            self.transcripts.append({"version": self.version, "user": user, "reply": reply, "action": action})
            if action == "shrink" and self.version == "v3":
                base, n = payload
                # the history shows 3 significant digits, so match within that rounding
                tol = {x: 0.002 * (SPACE[x][1] - SPACE[x][0]) for x in KNOBS}
                known_fail = any(r["failure"] and all(abs(r[x] - base[x]) <= tol[x] for x in KNOBS)
                                 for r in prob.records)
                stats["shrink_calls"] += 1
                stats["shrink_on_non_failure"] += not known_fail
                _, used = greedy_shrink(prob, base, min(n, prob.remaining))
                stats["shrink_queries"] += used
                if used == 0:  # nothing new to try: spend one query so the loop cannot stall
                    prob.evaluate([{key: rng.uniform(lo, hi) for key, (lo, hi) in SPACE.items()}])
                    stats["padded"] += 1
                continue
            cands = payload if action == "propose" else []
            if not cands:
                stats["parse_failures"] += 1
            while len(cands) < k:
                cands.append(clip_params({key: rng.uniform(lo, hi) for key, (lo, hi) in SPACE.items()}))
                stats["padded"] += 1
            for c in cands:
                key = tuple(round(c[x], 3) for x in KNOBS)
                stats["duplicates"] += key in tried
                tried.add(key)
            prob.evaluate(cands, source="agent")
        return stats
