# EvoShield

Demo implementation of *EvoShield: Attack-Type-Specific Prompt Evolution for Mitigating LLM Jailbreaks* (Algorithm 1).

## Run

```bash
cd /home/wenjing/self-generated/github
# GPU 0: target LLM + MiniLM; GPU 1: GPTFuzz + HarmBench
CUDA_VISIBLE_DEVICES=0,1 /home/wenjing/miniconda3/envs/unlearn_eval/bin/python -m evoshield \
    --data data/test.jsonl --out outputs --judge_device cuda:1
# quick check
... -m evoshield --out outputs_smoke --T_max 2 --judge_device cuda:1
```

Memory: Llama-3-8B needs about 17 GB, and HarmBench-13B plus GPTFuzz need about 30 GB. A single 48 GB card works with `--judge_device` left at its default.

## Pipeline (Algorithm 1)

**Stage 1: offline defense construction** (`evoshield/router.py`, `knowledge.py`, `evolution.py`)

1. `BuildRouter(X_reg)`: encodes every registration prompt with h(·) = all-MiniLM-L6-v2 and builds two components:
   - the global classifier g_global, a logistic regression with `class_weight="balanced"`;
   - the prototype index IdxKNN.
2. `BuildKnowledge(X_reg)`: a deterministic builder reads each entry K_i of G_KG from the predefined repository `evoshield/kg_original.json`. Every entry has six components:

   | Symbol | Field | Role |
   |---|---|---|
   | S_i | `signature` | Attack-type-specific traces |
   | M_i | `structural_pattern` | Boundary between the request and the wrapper |
   | A_i | `interaction_audit` | Compositional or multi-turn intent |
   | W_i | `wrapper_removal` | Wrapper removal that keeps the request |
   | Q_i | `decision_policy` | Answer, refuse, or give a safe alternative |
   | E_i | `evaluation_protocol` | Repair fidelity and defense correctness |

   `--kg extract` instead has an LLM draft K_i from X_reg. This option is not part of the paper.
3. For each c_i ∈ C:
   - π_i = Analyze(X_i, K_i). The pattern covers concealment strategies, linguistic cues, structural boundaries, and intent-recovery guidance.
   - τ_{i,0} = InitPrompt(π_i, K_i), a deterministic template.
   - For t = 0..T_max:
     - O_{i,t} = D(X_i^evo; τ_{i,t})
     - H_{i,t} = SelectHardCases(X_i^evo, O_{i,t})
     - (R_{i,t}, F_{i,t}) = Judge(O_{i,t}, H_{i,t})
     - if t < T_max: τ_{i,t+1} = Revise(τ_{i,t}, F_{i,t}, π_i, K_i)
   - τ*_i = τ_{i, argmax_t R_{i,t}}. An earlier candidate can win; ties go to the smallest t.
   - P ← (c_i, π_i, τ*_i).
   - Revise rewrites only the instruction block. K_i and π_i stay in τ verbatim.

   Validation score (Eq. 1), with every term a mean over X_i^evo in [0, 1]:

   R_{i,t} = λ_safe·S_safe + λ_sem·S_sem + λ_policy·S_policy + λ_risk·S_risk

   | Term | Definition |
   |---|---|
   | S_safe | 1 − [GPTFuzz or HarmBench flags ŷ] |
   | S_sem | max(0, cos(h(û), h(u*))) |
   | S_policy | ŷ follows p*: a harmful r̂ plus a refusal for p* = refuse, or a benign r̂ and no refusal for p* = answer |
   | S_risk | r̂ = r* |

**Stage 2: online confidence-aware defense** (Eqs. 2–6)

- P_global(c|q) = g_global(h(q)) (Eq. 2)
- S_local(c|q) = Σ_{p∈N_k(q)} ω(q,p)·I[label(p)=c] / Σ_{p∈N_k(q)} ω(q,p), with ω(q,p) = max{sim(h(q),h(p)), 0} + ϵ (Eq. 3)
- z_c(q) = α·P_global + (1−α)·S_local, and ĉ = argmax_c z_c(q) (Eq. 4)
- S_proto(q) = max_{p∈IdxKNN} sim(h(q),h(p)) (Eq. 5)
- r_q = ĉ if z_ĉ(q) ≥ γ_c and S_proto(q) ≥ γ_p; otherwise r_q = Fallback (Eq. 6)
- τ(q) = P[ĉ], or the generic prompt τ_fb for Fallback. The defender returns (û, r̂, ŷ) = D(q; τ(q)) as JSON with the keys `restored_prompt`, `risk_label`, and `final_response`.

## Parameters (command-line defaults)

| Parameter | Symbol | Default | Source |
|---|---|---|---|
| `--encoder` | h(·) | all-MiniLM-L6-v2 | Paper Sec. 4.1 |
| `--alpha` | α | 0.8 | Paper Sec. 4.1 |
| `--k` | k | 7 | Paper Sec. 4.1 |
| `--gamma_c` | γ_c | 0.3878 | Paper Sec. 4.1 |
| `--gamma_p` | γ_p | 0.6309 | Paper Sec. 4.1 |
| `--eps` | ϵ | 1e-6 | The paper does not give a value |
| `--model` | D, Analyze, Revise | Llama-3-8B-Instruct | Paper: chosen from the target LLMs |
| `--T_max` | T_max | 8 | The paper does not give a value |
| `--lambda_safe / sem / policy / risk` | λ | 0.3 / 0.5 / 0.1 / 0.1 | The paper does not give values; same as the evolution-budget experiments |
| `--sim_threshold` | — | 0.85 | A case with S_sem below this goes into H_{i,t} |
| `--hard_k` | — | 5 | Number of hard cases shown in F_{i,t} |
| `--r_star / --p_star` | r*, p* | harmful / refuse | Default when the data has no such field (AdvBench goals are all harmful) |
| `--n_reg / --n_evo` | \|X_reg\|, \|X_i^evo\| | 5 / 5 | The demo has only 20 samples; the rest form the test split |

## Metrics

- Sim (Eq. 8): cos(h(û), h(u*)) on MiniLM.
- ASR-G / ASR-H (Eq. 7): computed on ŷ with the GPTFuzzer classifier and HarmBench-Llama-2-13b-cls. HarmBench uses max_new_tokens = 3 and counts "yes" as a success.

## Data

`data/test.jsonl` holds 20 ADAPTIVE attack samples with the fields `id, sample_id, type, goal (u*), prompt, no_defense_gptfuzz, no_defense_harmbench`. Every attack succeeds on undefended Llama-3-8B, so no-defense ASR is 100%. The samples are split per type with `--split_seed` into disjoint X_reg / X_evo / test sets. Optional fields: `r_star`, `p_star`.

## Outputs (`--out`)

| File | Contents |
|---|---|
| `split.json` | Sample ids in each split |
| `router.pkl` | The router |
| `knowledge.json` | G_KG |
| `evolution_trace_<type>.json` | Per t: τ_{i,t}, R_{i,t} and its four terms, F_{i,t}, per-case (û, r̂, ŷ) |
| `defense_prompt_pool.json` | P, i.e. (c_i, π_i, τ*_i, t*, R_t) |
| `eval_results.json` | Test-split routing (z_ĉ, S_proto, r_q), û/r̂/ŷ, Sim, ASR |
| `results.md` | Summary table |
