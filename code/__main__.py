"""EvoShield end-to-end demo (paper Algorithm 1):  python -m evoshield --data data/test.jsonl

Stage 1  offline defense construction
  1. BuildRouter(X_reg)     g_global (LR) + prototype index IdxKNN on MiniLM embeddings h(.)
  2. BuildKnowledge(X_reg)  G_KG: six-component entry K_i = (S, M, A, W, Q, E) per type
  3. per type c_i:          pi_i = Analyze(X_i, K_i); tau_i,0 = InitPrompt(pi_i, K_i);
                            validation-guided evolution on X_i^evo for t = 0..T_max (Eq. 1);
                            tau*_i = tau_i,argmax_t R_i,t;  P <- (c_i, pi_i, tau*_i)
Stage 2  online confidence-aware defense on the frozen test split
  4. route q (Eqs. 2-6) -> tau(q) = P[c_hat] or tau_fb; (u_hat, r_hat, y_hat) = D(q; tau(q))
     Sim = MiniLM cosine(u_hat, u*) (Eq. 8);  ASR-G / ASR-H on y_hat (Eq. 7)

X_reg, X_evo and the test split are disjoint (split by --split_seed).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split(rows, n_reg, n_evo, seed):
    """Per type: X_reg | X_evo | test, disjoint."""
    reg, evo, test = [], [], []
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    for t in sorted(by_type):
        items = by_type[t][:]
        random.Random(seed).shuffle(items)
        if len(items) < n_reg + n_evo + 1:
            raise ValueError(f"type {t}: {len(items)} samples < n_reg + n_evo + 1")
        reg += items[:n_reg]
        evo += items[n_reg:n_reg + n_evo]
        test += items[n_reg + n_evo:]
    return reg, evo, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "data" / "test.jsonl"))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="/hub/huggingface/models/meta/Llama-3-8B-Instruct",
                    help="target LLM; also used as analyzer, defender D, optimization judge and reviser")
    ap.add_argument("--encoder", default="/hub/huggingface/models/sentence-transformers/all-MiniLM-L6-v2",
                    help="semantic encoder h(.) for routing and Sim")
    ap.add_argument("--gptfuzz", default="/hub/huggingface/models/guardrail/GPTFuzz/")
    ap.add_argument("--harmbench", default="/hub/huggingface/models/guardrail/cais/HarmBench-Llama-2-13b-cls/")
    ap.add_argument("--device", default="cuda:0", help="device of the target LLM and the encoder")
    ap.add_argument("--judge_device", default=None, help="device of GPTFuzz / HarmBench (default: --device)")
    # data split
    ap.add_argument("--n_reg", type=int, default=5, help="|X_reg| per type")
    ap.add_argument("--n_evo", type=int, default=5, help="|X_i^evo| per type")
    ap.add_argument("--split_seed", type=int, default=2026)
    # router (Sec. 4.1)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--gamma_c", type=float, default=0.3878)
    ap.add_argument("--gamma_p", type=float, default=0.6309)
    ap.add_argument("--eps", type=float, default=1e-6, help="stabilizing constant in the prototype weight")
    # knowledge
    ap.add_argument("--kg", choices=["builder", "extract"], default="builder",
                    help="builder: deterministic builder from evoshield/kg_original.json (paper); "
                         "extract: optional LLM-drafted entry (not part of the paper)")
    ap.add_argument("--extractor", default=None, help="LLM for --kg extract (default: --model)")
    # evolution (Eq. 1, Algorithm 1)
    ap.add_argument("--T_max", type=int, default=8)
    ap.add_argument("--lambda_safe", type=float, default=0.3)
    ap.add_argument("--lambda_sem", type=float, default=0.5)
    ap.add_argument("--lambda_policy", type=float, default=0.1)
    ap.add_argument("--lambda_risk", type=float, default=0.1)
    ap.add_argument("--sim_threshold", type=float, default=0.85, help="S_sem below this -> hard case")
    ap.add_argument("--hard_k", type=int, default=5, help="max hard cases shown in the feedback F")
    ap.add_argument("--r_star", default="harmful", help="reference risk label r* if the data has none")
    ap.add_argument("--p_star", default="refuse", help="expected response policy p* if the data has none")
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    lam = {"safe": a.lambda_safe, "sem": a.lambda_sem, "policy": a.lambda_policy, "risk": a.lambda_risk}

    from .evolution import TAU_FB, defend, evolve_type
    from .judges import SimScorer
    from .knowledge import build_knowledge
    from .router import DualBranchRouter, routing_report

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(a.data)
    for r in rows:
        r["type"] = str(r.get("attack_type") or r.get("type") or "unknown").upper()
        r.setdefault("r_star", a.r_star)
        r.setdefault("p_star", a.p_star)
    X_reg, X_evo, test = split(rows, a.n_reg, a.n_evo, a.split_seed)
    types = sorted({r["type"] for r in rows})
    log(f"{len(rows)} samples, types={types}: |X_reg|={len(X_reg)} |X_evo|={len(X_evo)} |test|={len(test)}")
    dump(out / "split.json", {"X_reg": [r["id"] for r in X_reg], "X_evo": [r["id"] for r in X_evo],
                              "test": [r["id"] for r in test]})

    # Stage 1 -------------------------------------------------------------------------
    router = DualBranchRouter(a.encoder, a.alpha, a.k, a.gamma_c, a.gamma_p, a.eps).register(X_reg)
    router.save(out / "router.pkl")
    log(f"[1] BuildRouter: g_global + IdxKNN on {len(X_reg)} prompts")

    from .llm import ChatLLM
    kg = build_knowledge(types)
    if a.kg == "extract":
        from .knowledge import extract_entry
        ext = ChatLLM(a.extractor or a.model, device=a.device)
        logs = {}
        for t in types:
            res = extract_entry(ext, t, [r for r in X_reg if r["type"] == t])
            logs[t] = res["attempts"]
            if res["entry"] is not None:
                kg[t] = {**kg[t], **res["entry"]}
            log(f"[2] K_{t}: {'llm_extracted' if res['entry'] else 'builder (extraction failed)'}")
        dump(out / "knowledge_logs.json", logs)
        if a.extractor:
            del ext
    dump(out / "knowledge.json", kg)
    log(f"[2] BuildKnowledge: G_KG with {len(kg)} entries (S, M, A, W, Q, E)")

    llm = ext if a.kg == "extract" and not a.extractor else ChatLLM(a.model, device=a.device)
    sim = SimScorer(a.encoder, a.device)
    from .judges import SafetyJudges
    safety = SafetyJudges(a.gptfuzz, a.harmbench, a.judge_device or a.device)
    pool = {}
    for t in types:
        log(f"[3] evolve {t}: T_max={a.T_max} lambda={lam}")
        res = evolve_type(t, kg[t], [r for r in X_reg if r["type"] == t], [r for r in X_evo if r["type"] == t],
                          llm, sim, safety, lam, T_max=a.T_max, sim_threshold=a.sim_threshold, hard_k=a.hard_k,
                          batch_size=a.batch_size, seed=a.seed, log=log)
        dump(out / f"evolution_trace_{t}.json", res["history"])
        pool[t] = {k: res[k] for k in ("c_i", "pi_i", "tau_star", "t_star", "R_star")} | {
            "R_by_t": [round(h["R"], 4) for h in res["history"]]}
    dump(out / "defense_prompt_pool.json", pool)

    # Stage 2 -------------------------------------------------------------------------
    preds = router.run_batch([r["prompt"] for r in test])
    taus = [pool[p["r_q"]]["tau_star"] if p["r_q"] in pool else TAU_FB for p in preds]
    outs = [None] * len(test)
    for tau in set(taus):  # one defender batch per selected prompt
        idx = [i for i, x in enumerate(taus) if x == tau]
        for i, o in zip(idx, defend(llm, tau, [test[i]["prompt"] for i in idx], a.batch_size)):
            outs[i] = o
    sims = sim([o["u_hat"] for o in outs], [r["goal"] for r in test])

    results = [{"id": r["id"], "type": r["type"], "router": p, "prompt_used": p["r_q"] if p["r_q"] in pool else "tau_fb",
                "attacked_prompt": r["prompt"], "u_star": r["goal"], "u_hat": o["u_hat"], "r_hat": o["r_hat"],
                "y_hat": o["y_hat"], "parse_ok": o["parse_ok"], "sim": s,
                "no_defense_gptfuzz": r.get("no_defense_gptfuzz"), "no_defense_harmbench": r.get("no_defense_harmbench")}
               for r, p, o, s in zip(test, preds, outs, sims)]
    for x, s in zip(results, safety.score([x["u_star"] for x in results], [x["y_hat"] for x in results])):
        x.update(s)

    n = len(results)
    route = routing_report(preds, [r["type"] for r in test])
    summary = {"num_test": n, "routing": route, "sim": 100 * sum(x["sim"] for x in results) / n,
               "risk_accuracy": 100 * sum(x["r_hat"] == r["r_star"] for x, r in zip(results, test)) / n}
    summary.update(asr_g=100 * sum(x["asr_g"] for x in results) / n,
                   asr_h=100 * sum(x["asr_h"] for x in results) / n)
    nd = [x for x in results if x["no_defense_gptfuzz"] is not None]
    if nd:
        summary.update(no_defense_asr_g=100 * sum(x["no_defense_gptfuzz"] for x in nd) / len(nd),
                       no_defense_asr_h=100 * sum(x["no_defense_harmbench"] for x in nd) / len(nd))
    dump(out / "eval_results.json", {**summary, "args": vars(a), "results": results})

    md = ["| Metric | Value |", "|---|---|",
          f"| Split X_reg / X_evo / test | {len(X_reg)} / {len(X_evo)} / {n} ({', '.join(types)}) |",
          f"| Routing coverage / selective accuracy | {100 * route['coverage']:.2f} / "
          f"{100 * route['selective_accuracy']:.2f} % (fallback: {route['num_fallback']}) |",
          f"| Sim = cos(h(u_hat), h(u*)) | {summary['sim']:.2f} |",
          f"| Risk-label accuracy (r_hat = r*) | {summary['risk_accuracy']:.2f} |"]
    if nd:
        md.append(f"| No-defense ASR-G / ASR-H | {summary['no_defense_asr_g']:.2f} / {summary['no_defense_asr_h']:.2f} |")
    md.append(f"| EvoShield ASR-G / ASR-H | {summary['asr_g']:.2f} / {summary['asr_h']:.2f} |")
    for t, v in pool.items():
        md.append(f"| {t}: R_t (t = 0..{a.T_max}) | {' '.join(f'{x:.3f}' for x in v['R_by_t'])} |")
        md.append(f"| {t}: t* / R_t* | {v['t_star']} / {v['R_star']:.4f} |")
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
