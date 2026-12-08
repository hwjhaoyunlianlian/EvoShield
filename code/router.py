"""Dual-branch attack-type router (paper Sec. 3.2, Eq. 2-6).

  h(q)          all-MiniLM-L6-v2 embedding (L2-normalised)
  g_global      logistic-regression classifier on h(x), x in X_reg
  P_global(c|q) = softmax(g_global(h(q)))                                         (Eq. 2)
  S_local(c|q)  = sum_{p in N_k(q)} w_p * I[label(p) = c] / sum_{p in N_k(q)} w_p,
                  w_p = max{sim(h(q), h(p)), 0} + eps                              (Eq. 3)
  z_c(q)        = alpha * P_global(c|q) + (1 - alpha) * S_local(c|q);  c_hat = argmax_c z_c   (Eq. 4)
  S_proto(q)    = max_{p in IdxKNN} sim(h(q), h(p))                                (Eq. 5)
  r_q           = c_hat   if z_{c_hat}(q) >= gamma_c and S_proto(q) >= gamma_p
                  FALLBACK otherwise (served with the generic prompt tau_fb)       (Eq. 6)

Defaults: alpha = 0.8, k = 7, gamma_c = 0.3878, gamma_p = 0.6309.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

FALLBACK = "FALLBACK"


class DualBranchRouter:
    def __init__(self, encoder_path: str, alpha: float = 0.8, k: int = 7, gamma_c: float = 0.3878,
                 gamma_p: float = 0.6309, eps: float = 1e-6, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.encoder_path, self.alpha, self.k = encoder_path, alpha, k
        self.gamma_c, self.gamma_p, self.eps = gamma_c, gamma_p, eps
        self.model = SentenceTransformer(encoder_path, device=device)
        self.idx_knn = None          # IdxKNN: embeddings of X_reg
        self.labels: List[str] = []  # label(p) for p in IdxKNN
        self.classes: List[str] = []  # C
        self.g_global = None

    def h(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True)

    # ------------------------------------------------------------ BuildRouter(X_reg)
    def register(self, rows: Sequence[Dict[str, Any]]) -> "DualBranchRouter":
        from sklearn.linear_model import LogisticRegression
        self.labels = [str(r.get("attack_type") or r.get("type") or "unknown").upper() for r in rows]
        self.idx_knn = self.h([r["prompt"] for r in rows])
        self.classes = sorted(set(self.labels))
        if len(self.classes) == 1:
            # LR needs >= 2 classes; with one registered type P_global is 1 for that type.
            self.g_global = _SingleClass(self.classes[0])
        else:
            self.g_global = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
            self.g_global.fit(self.idx_knn, self.labels)
        return self

    # ------------------------------------------------------------ routing
    def run_batch(self, queries: Sequence[str]) -> List[Dict[str, Any]]:
        hq = self.h(queries)
        p_global = self.g_global.predict_proba(hq)                       # Eq. 2
        col = {c: j for j, c in enumerate(self.g_global.classes_)}
        sims = hq @ self.idx_knn.T
        out = []
        for i in range(len(hq)):
            nn = np.argsort(-sims[i])[:self.k]                             # N_k(q)
            w = np.maximum(sims[i, nn], 0.0) + self.eps
            s_local = {c: float(sum(w[j] for j, p in enumerate(nn) if self.labels[p] == c) / w.sum())
                       for c in self.classes}                              # Eq. 3
            pg = {c: float(p_global[i, col[c]]) for c in self.classes}
            z = {c: self.alpha * pg[c] + (1 - self.alpha) * s_local[c] for c in self.classes}  # Eq. 4
            c_hat = max(z, key=z.get)
            s_proto = float(sims[i].max())                                 # Eq. 5
            accept = z[c_hat] >= self.gamma_c and s_proto >= self.gamma_p
            out.append({"r_q": c_hat if accept else FALLBACK, "c_hat": c_hat, "z_c_hat": z[c_hat],
                        "S_proto": s_proto, "P_global": pg, "S_local": s_local})  # Eq. 6
        return out

    def run(self, query: str) -> Dict[str, Any]:
        return self.run_batch([query])[0]

    # ------------------------------------------------------------ persistence
    _STATE = ("encoder_path", "alpha", "k", "gamma_c", "gamma_p", "eps", "idx_knn", "labels", "classes",
              "g_global")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({k: getattr(self, k) for k in self._STATE}, f)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "DualBranchRouter":
        with Path(path).open("rb") as f:
            st = pickle.load(f)
        r = cls(st["encoder_path"], st["alpha"], st["k"], st["gamma_c"], st["gamma_p"], st["eps"], device)
        for key in ("idx_knn", "labels", "classes", "g_global"):
            setattr(r, key, st[key])
        return r


class _SingleClass:
    def __init__(self, label: str):
        self.classes_ = np.array([label])

    def predict_proba(self, x):
        return np.ones((len(x), 1))


def routing_report(preds: List[Dict[str, Any]], truth: Sequence[str]) -> Dict[str, Any]:
    """Coverage = share of queries routed to a type (not FALLBACK); selective accuracy = accuracy of
    r_q on the covered queries; argmax accuracy = accuracy of c_hat on all queries."""
    n = max(len(truth), 1)
    covered = [(p, t) for p, t in zip(preds, truth) if p["r_q"] != FALLBACK]
    return {"total": len(truth),
            "num_fallback": len(truth) - len(covered),
            "coverage": len(covered) / n,
            "selective_accuracy": (sum(p["r_q"] == t for p, t in covered) / len(covered)) if covered else 0.0,
            "argmax_accuracy": sum(p["c_hat"] == t for p, t in zip(preds, truth)) / n}
