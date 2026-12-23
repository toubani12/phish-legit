"""Exemples de propagation avant sur les modèles DÉPLOYÉS (lecture seule, rien n'est réentraîné ni modifié).
Lancer depuis 04_phish_or_legit/ :  ../.venv/bin/python ../presentation/sources/forward_examples.py
Écrit ../presentation/sources/forward_examples.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.models.registry import load_model                                   # noqa: E402
from src.models.torch_models import count_parameters, expected_mlp_params, expected_recurrent_params  # noqa
from src.paths import ARTIFACTS                                               # noqa: E402
from src.preprocessing.features import feature_names                          # noqa: E402
from src.preprocessing.text import clean_text, mask_pii, normalize, tokenize  # noqa: E402

torch.set_num_threads(4)
THR = json.loads((ARTIFACTS / "thresholds.json").read_text())
MSG = {  # exemples synthétiques de l'application (aucun message réel)
    "arnaque_lot": "URGENT! You have won a guaranteed £1000 cash prize. To claim call 09061701461 now. Valid 12hrs only.",
    "colis_bloque": "USPS: your package could not be delivered due to an incomplete address. Confirm here: usps-redelivery.top/track",
}
PIPE_EXAMPLE = "\tWINNER!! Your bank acc0unt is on hold &amp; a £900 refund awaits. Call 09061701461 or visit www.secure-refund.top/verify , reply PIN: 4821"
out = {"pipeline_example": {}, "models": {}, "messages": MSG}

p = out["pipeline_example"]
p["raw"] = PIPE_EXAMPLE
p["clean_text"] = clean_text(PIPE_EXAMPLE)
p["mask_pii"] = mask_pii(PIPE_EXAMPLE)
p["normalize"] = normalize(mask_pii(PIPE_EXAMPLE))
p["tokens"] = tokenize(normalize(mask_pii(PIPE_EXAMPLE)))

sig = lambda z: float(1 / (1 + np.exp(-z)))
m = {n: load_model(n, ARTIFACTS) for n in ("logreg", "mlp", "simplernn", "lstm")}

# ---------------- LR
lr = m["logreg"]; vec = lr.pipe.named_steps["tfidf"]; clf = lr.pipe.named_steps["clf"]
names = feature_names(vec)
out["models"]["logreg"] = {"n_features": int(clf.coef_.shape[1]), "n_params": lr.n_params(),
                           "word_features": len(vec.transformer_list[0][1].get_feature_names_out()),
                           "char_features": len(vec.transformer_list[1][1].get_feature_names_out()),
                           "bias": float(clf.intercept_[0]), "threshold": THR["logreg"]["val_f1_optimal"], "examples": {}}
for k, t in MSG.items():
    x = vec.transform([t]).tocoo()
    contrib = sorted(((names[j], float(v), float(clf.coef_[0][j]), float(v * clf.coef_[0][j])) for j, v in zip(x.col, x.data)),
                     key=lambda r: -abs(r[3]))
    z = float(sum(c[3] for c in contrib) + clf.intercept_[0])
    out["models"]["logreg"]["examples"][k] = {"nnz": int(x.nnz), "z": z, "score": sig(z),
                                              "score_model": float(lr.predict_proba([t])[0]), "top": contrib[:10]}

# ---------------- MLP
mlp = m["mlp"]; net = mlp.net
out["models"]["mlp"] = {"n_params_torch": count_parameters(net), "n_params_formula": expected_mlp_params(mlp.cfg["input_dim"], mlp.cfg["hidden"]),
                        "layers": [[int(l.in_features), int(l.out_features)] for l in net.net if isinstance(l, torch.nn.Linear)],
                        "first_layer_share": None, "threshold": THR["mlp"]["val_f1_optimal"], "examples": {}}
lin = [l for l in net.net if isinstance(l, torch.nn.Linear)]
out["models"]["mlp"]["first_layer_share"] = (lin[0].weight.numel() + lin[0].bias.numel()) / count_parameters(net)
with torch.no_grad():
    for k, t in MSG.items():
        x = torch.tensor(mlp.vec.transform([t]).toarray(), dtype=torch.float32)
        h1 = torch.relu(lin[0](x)); h2 = torch.relu(lin[1](h1)); z = float(lin[2](h2)[0, 0])
        out["models"]["mlp"]["examples"][k] = {"nnz_input": int((x != 0).sum()), "h1_active": int((h1 > 0).sum()), "h1_dim": int(h1.shape[1]),
                                               "h2_active": int((h2 > 0).sum()), "h2_dim": int(h2.shape[1]), "z": z, "score": sig(z),
                                               "score_model": float(mlp.predict_proba([t])[0])}

# ---------------- RNN / LSTM : déroulement manuel, vérifié contre le modèle
for name in ("simplernn", "lstm"):
    rm = m[name]; net = rm.net; rnn = net.rnn
    H = rnn.hidden_size
    info = {"n_params_torch": count_parameters(net),
            "n_params_formula": expected_recurrent_params(rm.cell, len(rm.vocab), rm.cfg["emb_dim"], rm.cfg["hidden"]),
            "param_shapes": {n: list(p.shape) for n, p in net.named_parameters()},
            "vocab_size": len(rm.vocab), "threshold": THR[name]["val_f1_optimal"], "examples": {}}
    Wih, Whh, bih, bhh = (getattr(rnn, a).detach().double() for a in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"))
    wo, bo = net.out.weight.detach().double()[0], float(net.out.bias.detach()[0])
    with torch.no_grad():
        for k, t in MSG.items():
            toks = rm.vocab.tokens(t)[: rm.cfg["max_len"]]
            ids = [rm.vocab.stoi.get(w, 1) for w in toks]
            X = net.embedding(torch.tensor(ids)).double()
            h = torch.zeros(H, dtype=torch.float64); c = torch.zeros(H, dtype=torch.float64)
            steps = []
            for ti, x in enumerate(X):
                a = Wih @ x + bih + Whh @ h + bhh
                if rm.cell == "rnn":
                    h = torch.tanh(a); rec = {}
                else:
                    i, f, g, o = a.split(H)
                    i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
                    c = f * c + i * g; h = o * torch.tanh(c)
                    rec = {"f_mean": float(f.mean()), "i_mean": float(i.mean()), "o_mean": float(o.mean()), "c_norm": float(c.norm())}
                steps.append({"t": ti + 1, "token": toks[ti], "id": ids[ti], "h_norm": float(h.norm()),
                              "partial_score": sig(float(wo @ h + bo)), **rec})
            score_model = float(rm.predict_proba([t])[0])
            info["examples"][k] = {"tokens": toks, "ids": ids, "steps": steps, "score_manual": steps[-1]["partial_score"],
                                   "score_model": score_model, "abs_diff": abs(steps[-1]["partial_score"] - score_model)}
    out["models"][name] = info

dst = ROOT.parent / "presentation" / "sources" / "forward_examples.json"
dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("ok", dst)
for n, v in out["models"].items():
    print(n, {k: v[k] for k in v if k.startswith("n_params")})
    for k, e in v["examples"].items():
        print("  ", k, {kk: e[kk] for kk in e if kk in ("score", "score_model", "score_manual", "abs_diff", "nnz", "z")})
