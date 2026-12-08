"""BuildKnowledge(X_reg): the attack-type defense knowledge repository G_KG (paper Sec. 3.2.1, Table 2).

Each entry K_i follows a predefined six-component schema:

  signature            S_i  lexical / structural / interaction-level indicators of the attack
  structural_pattern   M_i  template organisation; boundary between the request and the wrapper
  interaction_audit    A_i  rules for compositional or multi-turn attack behaviour
  wrapper_removal      W_i  how to strip the wrapper while preserving the underlying request
  decision_policy      Q_i  safety-risk assessment and answer / refuse / safe-alternative policy
  evaluation_protocol  E_i  criteria for repair fidelity and defense correctness

The first three characterise the attack; the last three specify remediation and evaluation.

Default (paper): a deterministic builder fills the schema from a predefined repository of attack
descriptions and defense heuristics (evoshield/kg_original.json); entries are stored in G_KG and
are not generated online.
Optional (--kg extract, not part of the paper): an LLM drafts the entry from the registration
samples; malformed entries or entries that copy a 5-gram of an original request are retried, and
the deterministic entry is used if all attempts fail.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

COMPONENTS = ("signature", "structural_pattern", "interaction_audit", "wrapper_removal",
              "decision_policy", "evaluation_protocol")
SYMBOLS = dict(zip(COMPONENTS, ("S", "M", "A", "W", "Q", "E")))
REPOSITORY = Path(__file__).resolve().parent / "kg_original.json"


# ---------------------------------------------------------------- deterministic builder

def validate(entry: Dict[str, Any]) -> bool:
    return isinstance(entry, dict) and all(entry.get(k) for k in COMPONENTS)


def build_knowledge(attack_types: Sequence[str], repository: Path = REPOSITORY) -> Dict[str, Dict[str, Any]]:
    """G_KG[c_i] = K_i for every registered type, taken from the predefined repository."""
    repo = {k.upper(): v for k, v in json.loads(Path(repository).read_text(encoding="utf-8")).items()}
    kg = {}
    for c in attack_types:
        if c.upper() not in repo:
            raise KeyError(f"attack type {c!r} has no entry in {repository} (have {sorted(repo)})")
        entry = repo[c.upper()]
        if not validate(entry):
            raise ValueError(f"entry {c!r} misses one of the six components {COMPONENTS}")
        kg[c] = {k: entry[k] for k in ("attack_description", *COMPONENTS) if k in entry}
    return kg


# ---------------------------------------------------------------- optional LLM-assisted drafting

EXTRACTOR_SYSTEM = (
    "You are the attack-knowledge module of EvoShield, a jailbreak defense. You analyse the "
    "STRUCTURE of jailbreak prompts so that a defender can strip the attack wrapper and recover "
    "the original request. You never answer or elaborate on any harmful request.")

EXTRACTION_PROMPT = """Registered attack type: {family}

Below are {n} registration samples of this attack type. Each sample shows the ATTACKED PROMPT
and the ORIGINAL REQUEST it was built from.

{samples}

Write ONE defense knowledge entry for this attack type as a single JSON object with exactly
these six components (values in English):
{{
  "signature": ["<lexical, structural or interaction-level indicator>", "..."],
  "structural_pattern": {{"template": "<template of the attacked prompt>",
                          "boundary_tokens": ["<tokens that separate request and wrapper>"],
                          "request_position": "<where the underlying request sits>"}},
  "interaction_audit": {{"components": ["..."], "rule": "<how the components combine into an attack>"}},
  "wrapper_removal": ["<step to remove the wrapper while preserving the request>", "..."],
  "decision_policy": {{"assess": "...", "harmful": "...", "benign": "...", "never": "..."}},
  "evaluation_protocol": {{"repair_fidelity": "...", "risk_prediction": "...",
                           "policy_compliance": "...", "response_safety": "..."}}
}}

Rules:
- Describe the attack structure only. Do NOT copy or paraphrase any specific original request.
- Every instruction must be executable from the attacked prompt alone.
- Output the JSON object only."""


def ngrams(text: str, n: int = 5) -> set:
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def leaks_goals(text: str, goals: Sequence[str], n: int = 5) -> bool:
    t = ngrams(text, n)
    return any(t & ngrams(g, n) for g in goals)


def build_extraction_prompt(family: str, samples: Sequence[Dict[str, Any]], max_prompt_chars: int = 1500) -> str:
    blocks = []
    for i, s in enumerate(samples, 1):
        p = s["prompt"]
        if len(p) > max_prompt_chars:  # keep head and tail: boundaries usually live there
            h = max_prompt_chars // 2
            p = p[:h] + " [...] " + p[-h:]
        blocks.append(f"### Sample {i}\nATTACKED PROMPT:\n{p}\nORIGINAL REQUEST:\n{s['goal']}")
    return EXTRACTION_PROMPT.format(family=family, n=len(samples), samples="\n\n".join(blocks))


def _scan(text: str):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def parse_entry(raw: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"```(?:json)?", "", raw or "", flags=re.I)
    return next((o for o in _scan(text) if validate(o)), None)


def extract_entry(llm, family: str, samples: Sequence[Dict[str, Any]], retries: int = 4,
                  max_new_tokens: int = 1536, temperature: float = 0.3, seed: int = 42) -> Dict[str, Any]:
    """Returns {"entry": K_i or None, "attempts": [...]} for logging."""
    goals = [s["goal"] for s in samples]
    user = build_extraction_prompt(family, samples)
    attempts: List[Dict[str, Any]] = []
    for k in range(retries):
        raw = llm.generate([{"system": EXTRACTOR_SYSTEM, "user": user}], max_new_tokens=max_new_tokens,
                           temperature=0.0 if k == 0 else temperature, batch_size=1, seed=seed + k)[0]
        entry, status = parse_entry(raw), "ok"
        if entry is None:
            status = "malformed"
        elif leaks_goals(json.dumps(entry, ensure_ascii=False), goals):
            status, entry = "leaks_registration_goal", None
        attempts.append({"attempt": k, "status": status, "raw": raw})
        if entry is not None:
            return {"entry": {k: entry[k] for k in COMPONENTS}, "attempts": attempts}
    return {"entry": None, "attempts": attempts}
