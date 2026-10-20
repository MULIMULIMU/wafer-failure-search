"""LLM agent for the failure search: at each step the model reads the wafer description and the
results so far, then chooses its next action.

  v2      one action: propose a batch of perturbations
  v3      two actions: propose a batch, or call the shrink tool on a failing setting
          (failure_search.greedy_shrink, the same tool the tpe_shrink control uses)
  v3p     v3 after four fixed probe queries (each knob alone at its maximum)
  hybrid  the agent (v2 prompt) spends the first 10 queries, then TPE refines the rest

Every decision is logged (AgentSearcher.steps) for the step-level JSONL; a reply that cannot be
used is sent back once with the parse error before random proposals pad it.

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
import optuna
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from failure_search import SPACE, SWITCHED, _tpe_step, _tpe_study, clip_params, greedy_shrink, penalty_objective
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
    """Return (action, payload, error): ("propose", [settings], "") or ("shrink", (setting, n), "").
    On failure the payload is empty and `error` says why, so the model can be asked again."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return "propose", [], "no JSON object found"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return "propose", [], f"invalid JSON ({e.msg})"
    if obj.get("action") == "shrink":
        base = _setting(obj.get("base"))
        try:
            n = int(obj.get("max_queries", 8))
        except (TypeError, ValueError):
            n = 8
        if base is not None:
            return "shrink", (base, max(1, min(n, MAX_SHRINK_QUERIES))), ""
        return "propose", [], "shrink needs base = [coarsen, p_add, p_drop, occl_center, occl_width]"
    cands = [s for s in (_setting(c) for c in obj.get("candidates", [])) if s is not None]
    if not cands:
        return "propose", [], "no usable candidates; each must be [coarsen, p_add, p_drop, occl_center, occl_width]"
    return "propose", cands[:k], ""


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


def probe_settings(m):
    """v3p opening: each knob alone at its maximum; the sector points at the failing dies."""
    fails = np.argwhere(m == 2)
    h, w = m.shape
    ang = float(np.degrees(np.arctan2(fails[:, 0].mean() - (h - 1) / 2, fails[:, 1].mean() - (w - 1) / 2)) % 360) \
        if len(fails) else 0.0
    return [clip_params(p) for p in (
        {"coarsen": BOUNDS["coarsen"]},
        {"p_add": BOUNDS["p_add"]},
        {"p_drop": BOUNDS["p_drop"]},
        {"occl_center": ang, "occl_width": BOUNDS["occl_width"]},
    )]


def _best(records):
    fails = [r["magnitude"] for r in records if r["failure"]]
    return min(fails) if fails else None


class AgentSearcher:
    """versions: v2 (propose only), v3 (propose or shrink), v3p (v3 after four fixed probe queries)."""

    def __init__(self, llm=None, version="v3", batch=10, retries=1):
        self.llm = llm or LocalLLM()
        self.version, self.batch, self.retries = version, batch, retries
        self.tools = version in ("v3", "v3p")
        self.transcripts = []
        self.steps = []  # one row per decision, written as JSONL by failure_search

    def _ask(self, system, user, stats):
        t0 = time.time()
        reply, n_in, n_out = self.llm.chat(system, user)
        stats["llm_seconds"] += time.time() - t0
        stats["llm_calls"] += 1
        stats["tokens_in"] += n_in
        stats["tokens_out"] += n_out
        return reply, n_in, n_out

    def __call__(self, prob, rng, stop_after=None):
        """Run until the budget is spent, or until `stop_after` queries have been used."""
        stats = {"llm_calls": 0, "parse_failures": 0, "retries": 0, "padded": 0, "duplicates": 0,
                 "shrink_calls": 0, "shrink_queries": 0, "shrink_on_non_failure": 0,
                 "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0}
        limit = prob.budget if stop_after is None else min(stop_after, prob.budget)
        system = system_prompt("v3" if self.tools else "v2", prob.occl_mode)
        wafer_text = describe_wafer(prob.m, prob.y)
        meta = getattr(prob, "meta", {})
        tried = set()
        if self.version == "v3p":
            prob.evaluate(probe_settings(prob.m)[: limit - len(prob.records)], source="probe")
        step = 0
        while len(prob.records) < limit:
            k = min(self.batch, limit - len(prob.records))
            ask = (f"Choose an action (propose {k} candidates, or shrink)." if self.tools
                   else f"Propose {k} candidates.")
            user = (f"{wafer_text}\n\nResults so far:\n{history_view(prob.records)}\n\n"
                    f"Remaining budget: {limit - len(prob.records)} queries. {ask}")
            best_before, used_before = _best(prob.records), len(prob.records)
            t_step = time.time()
            reply, n_in, n_out = self._ask(system, user, stats)
            action, payload, error = parse(reply, k)
            retried = False
            for _ in range(self.retries):
                if not error:
                    break
                stats["retries"] += 1
                retried = True
                fix = f"{user}\n\nYour previous reply could not be used: {error}. Reply with JSON only, in the required format."
                reply, a, b = self._ask(system, fix, stats)
                n_in, n_out = n_in + a, n_out + b
                action, payload, error = parse(reply, k)
            self.transcripts.append({**meta, "step": step, "version": self.version, "user": user,
                                     "reply": reply, "action": action, "error": error})
            log = {**meta, "version": self.version, "step": step, "action": action, "parse_ok": not error,
                   "retried": retried, "tokens_in": n_in, "tokens_out": n_out, "remaining_before": limit - used_before}
            if action == "shrink" and self.tools:
                base, n = payload
                # the history shows 3 significant digits, so match within that rounding
                tol = {x: 0.002 * (SPACE[x][1] - SPACE[x][0]) for x in KNOBS}
                known_fail = any(r["failure"] and all(abs(r[x] - base[x]) <= tol[x] for x in KNOBS)
                                 for r in prob.records)
                stats["shrink_calls"] += 1
                stats["shrink_on_non_failure"] += not known_fail
                _, used = greedy_shrink(prob, base, min(n, limit - len(prob.records)))
                stats["shrink_queries"] += used
                if used == 0:  # nothing new to try: spend one query so the loop cannot stall
                    prob.evaluate([{key: rng.uniform(lo, hi) for key, (lo, hi) in SPACE.items()}], source="padding")
                    stats["padded"] += 1
                log.update(tool="shrink", tool_on_failure=known_fail, tool_queries=used)
            else:
                cands = payload if action == "propose" else []
                if not cands:
                    stats["parse_failures"] += 1
                n_model = len(cands)
                while len(cands) < k:
                    cands.append(clip_params({key: rng.uniform(lo, hi) for key, (lo, hi) in SPACE.items()}))
                    stats["padded"] += 1
                dups = 0
                for c in cands:
                    key = tuple(round(c[x], 3) for x in KNOBS)
                    dups += key in tried
                    tried.add(key)
                stats["duplicates"] += dups
                prob.evaluate(cands, source="agent")
                log.update(tool="", candidates=n_model, padded=k - n_model, duplicates=dups)
            new = prob.records[used_before:]
            best_after = _best(prob.records)
            log.update(queries=len(new), valid=sum(r["valid"] for r in new), failures=sum(r["failure"] for r in new),
                       best_before=best_before, best_after=best_after,
                       improved=best_after is not None and (best_before is None or best_after < best_before),
                       seconds=time.time() - t_step)
            self.steps.append(log)
            step += 1
        return stats


class HybridSearcher:
    """Agent proposes the first `n_agent` queries, then TPE refines with the rest of the budget.
    The agent's evaluated points are handed to TPE with study.add_trial, so nothing is queried twice."""

    def __init__(self, agent, n_agent=10):
        self.agent, self.n_agent = agent, n_agent
        self.transcripts, self.steps = agent.transcripts, agent.steps

    def __call__(self, prob, rng):
        stats = self.agent(prob, rng, stop_after=self.n_agent)
        study = _tpe_study(rng)
        for rec in prob.records:
            study.add_trial(_as_trial(rec))
        while prob.remaining > 0:
            _tpe_step(study, prob)
        stats["tpe_queries"] = prob.budget - self.n_agent
        return stats


def _as_trial(rec):
    """An evaluated query as a finished Optuna trial in the same (conditional) space as _tpe_step."""
    params = {"coarsen": int(rec["coarsen"]), "occl_center": float(rec["occl_center"])}
    dists = {"coarsen": optuna.distributions.IntDistribution(*SPACE["coarsen"]),
             "occl_center": optuna.distributions.FloatDistribution(*SPACE["occl_center"])}
    for k in SWITCHED:
        on = rec[k] > 0
        params[f"use_{k}"] = on
        dists[f"use_{k}"] = optuna.distributions.CategoricalDistribution([False, True])
        if on:
            params[k] = float(rec[k])
            dists[k] = optuna.distributions.FloatDistribution(*SPACE[k])
    return optuna.trial.create_trial(params=params, distributions=dists, value=penalty_objective(rec))
