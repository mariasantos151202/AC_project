"""
avaliacao_cv.py: corridas e avaliação da CNN2D (ficheiro a pôr ao lado do train_strategy.py e do cnn_model.py).

Funções principais (todas devolvem DataFrames/dicts prontos a mostrar no notebook):

    run_single_split(...)  treina (ou reutiliza) UMA corrida com split treino/validação e avalia na validação
    run_kfold(...)         treina os folds que faltam (os que já existem em disco são reutilizados) e faz o relatório
    report_cv(...)         só relatório: lê probs.npy / y.npy / pids.npy de cada fold (não treina)
    report_test(...)       ensemble dos modelos dos folds no test.npz (só inferência; usa cache)
    eval_saved_split(...)  avalia uma corrida única já guardada (probs_val.npy, y_val.npy, pids_val.npy)
    run_resnet_split(...)  ResNet50 congelada + cabeça densa (features em cache); thresholds=None|(a, b)|'auto'

Nada é treinado de novo se os ficheiros já existirem, a não ser que se passe force=True.
Os folds e as definições de treino são iguais às do kfold_cv.py (mesmas seeds de partição: 0 e 1).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow import keras

from cnn_model import MurmurCNN
from resnet_model import MurmurResNet
from train_strategy import CLASSES, MurmurTrainer, PatientAggregator


# --------------------------------------------------------------------------
# Auxiliares
# --------------------------------------------------------------------------
def _load_split(dados_dir, name):
    """Lê <name>.npz (chave 'cnn2d') e <name>_info.csv. Devolve X, y, pids (texto)."""
    dados = Path(dados_dir)
    d = np.load(dados / f"{name}.npz", allow_pickle=True)
    X, y = d["cnn2d"], d["y"].astype(int)
    if X.ndim == 3:
        X = X[..., np.newaxis]
    pids = np.array(pd.read_csv(dados / f"{name}_info.csv", dtype={"pid": str})["pid"].tolist(), dtype=str)
    return X, y, pids


def _cm_df(y_true, y_pred):
    """Matriz de confusão por doente: linhas = verdadeiro, colunas = previsto."""
    return pd.DataFrame(
        MurmurTrainer._cm_true_pred(y_true, y_pred),
        index=[f"True {c}" for c in CLASSES],
        columns=[f"Pred {c}" for c in CLASSES],
    )


def _fold_indices(y, pid, fold, n_folds=5):
    """Mesma partição do kfold_cv.py: fold externo (teste do fold) + validação interna (early stopping)."""
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=0)
    tr_idx, te_idx = list(outer.split(np.zeros(len(y)), y, pid))[fold]
    assert not set(pid[tr_idx]) & set(pid[te_idx]), "doentes repetidos entre treino e fold"
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=1)
    a, b = next(inner.split(np.zeros(len(tr_idx)), y[tr_idx], pid[tr_idx]))
    return tr_idx[a], tr_idx[b], te_idx


def _train_one(X_fit, y_fit, X_val, y_val, p_val, weight_mode, strategy, k, decision, seed, epochs):
    """Treina uma CNN2D; o early stopping usa o WA por doente com o agregador (strategy, k, decision)."""
    keras.utils.set_random_seed(seed)
    model = MurmurCNN.build(frames=X_fit.shape[1], n_mels=X_fit.shape[2])
    trainer = MurmurTrainer(model, weight_mode=weight_mode)          # None | 'standard' | 'smoothed'
    agg = PatientAggregator(strategy=strategy, k=k, decision=decision)
    hist = trainer.train(X_fit, y_fit, X_val, y_val, p_val, aggregator=agg, epochs=epochs)
    return model, hist


def _norm_weights(weight_mode):
    return None if weight_mode in (None, "none") else weight_mode


# --------------------------------------------------------------------------
# Corrida única (split treino / validação)
# --------------------------------------------------------------------------
def run_single_split(dados_dir, weight_mode="smoothed", strategy="topk", decision="unweighted", k=3,
                     epochs=30, seed=42, out_root="runs_single", force=False):
    """
    Treina uma corrida com train.npz (treino) e val.npz (validação / early stopping) e avalia na validação.
    Os resultados ficam em <out_root>/<config>/ e são reutilizados nas execuções seguintes.

    Nota: a validação foi usada no early stopping, por isso o WA é ligeiramente otimista
    (o número independente é o do teste).
    Devolve: summary (dict), per_class (DataFrame), cm (DataFrame, linhas = verdadeiro).
    """
    wm = _norm_weights(weight_mode)
    out = Path(out_root) / f"{wm or 'none'}_{strategy}_{decision}_k{k}_s{seed}"

    if force or not (out / "probs_val.npy").exists():
        Xtr, ytr, ptr = _load_split(dados_dir, "train")
        Xva, yva, pva = _load_split(dados_dir, "val")
        model, hist = _train_one(Xtr, ytr, Xva, yva, pva, wm, strategy, k, decision, seed, epochs)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "model.keras")
        pd.DataFrame(hist.history).to_csv(out / "history.csv", index=False)
        np.save(out / "probs_val.npy", model.predict(Xva, batch_size=128, verbose=0))
        np.save(out / "y_val.npy", yva)
        np.save(out / "pids_val.npy", pva)

    return eval_saved_split(out / "probs_val.npy", out / "y_val.npy", out / "pids_val.npy",
                            strategy=strategy, decision=decision, k=k)


def eval_saved_split(probs_val, y_val, pids_val, strategy="topk", decision="unweighted", k=3, thresholds=None):
    """Avalia uma corrida única já guardada (sem treinar). thresholds: None (argmax) ou (th_present, th_unknown)."""
    probs = np.load(probs_val)
    y = np.load(y_val)
    pids = np.load(pids_val, allow_pickle=True)
    agg = PatientAggregator(strategy=strategy, k=k, decision=decision,
                            thresholds=tuple(thresholds) if thresholds is not None else None)
    yt, yp, _ = agg.aggregate(probs, y, pids)
    summary, per_class = MurmurTrainer.compute_metrics(yt, yp)
    return summary, per_class, _cm_df(yt, yp)


# --------------------------------------------------------------------------
# Validação cruzada
# --------------------------------------------------------------------------
def run_kfold(dados_dir, out_dir, k_folds=5, weight_mode="smoothed", strategy="topk", k=3,
              decision="unweighted", epochs=30, seed=42, k_eval=None, force=False):
    """
    Treina os folds que ainda não existem em <runs_dir>/fold{i}/ e devolve o relatório (report_cv).
    Cada fold guarda: model.keras, probs.npy, y.npy, pids.npy, history.csv.

      k        Top-K usado no early stopping dos folds que forem treinados (a tua CV foi feita com 3)
               e, por omissão, também no relatório.
      k_eval   Top-K só para o relatório (por omissão = k). Ex.: k_eval=5 reavalia os mesmos folds com K=5.
      force    True = volta a treinar e SOBRESCREVE os folds existentes (por omissão nunca sobrescreve).

    Se os 5 folds já existirem, não treina nada: só calcula o relatório.
    """
    runs_dir = Path(out_dir)
    n_folds = k_folds
    wm = _norm_weights(weight_mode)
    missing = [f for f in range(n_folds) if force or not (runs_dir / f"fold{f}" / "probs.npy").exists()]

    if missing:
        Xa, ya, pa = _load_split(dados_dir, "train")
        Xb, yb, pb = _load_split(dados_dir, "val")
        X = np.concatenate([Xa, Xb])
        y = np.concatenate([ya, yb])
        pid = np.concatenate([pa, pb])
        del Xa, Xb
        for f in missing:
            fit_idx, in_idx, te_idx = _fold_indices(y, pid, f, n_folds)
            model, hist = _train_one(X[fit_idx], y[fit_idx], X[in_idx], y[in_idx], pid[in_idx],
                                     wm, strategy, k, decision, seed, epochs)
            out = runs_dir / f"fold{f}"
            out.mkdir(parents=True, exist_ok=True)
            model.save(out / "model.keras")
            pd.DataFrame(hist.history).to_csv(out / "history.csv", index=False)
            np.save(out / "probs.npy", model.predict(X[te_idx], batch_size=128, verbose=0))
            np.save(out / "y.npy", y[te_idx])
            np.save(out / "pids.npy", pid[te_idx])
            print(f"fold {f}: guardado em {out}")

    return report_cv(runs_dir, k=k if k_eval is None else k_eval, strategy=strategy,
                     decision=decision, n_folds=n_folds)


def report_cv(runs_dir, k=5, strategy="topk", decision="unweighted", n_folds=5):
    """Métricas por fold, média ± dp (ddof=1), métricas dos 5 folds agregados e por classe. Não treina."""
    agg = PatientAggregator(strategy=strategy, k=k, decision=decision)
    rows, T, P = [], [], []
    for f in range(n_folds):
        d = Path(runs_dir) / f"fold{f}"
        probs, y, pids = (np.load(d / n, allow_pickle=True) for n in ("probs.npy", "y.npy", "pids.npy"))
        yt, yp, _ = agg.aggregate(probs, y, pids)
        s, _ = MurmurTrainer.compute_metrics(yt, yp)
        rows.append({"fold": f, "n_doentes": len(yt), **s})
        T.append(yt)
        P.append(yp)
    per_fold = pd.DataFrame(rows)
    stats = per_fold.drop(columns=["fold", "n_doentes"]).agg(["mean", "std"])
    pooled, per_class = MurmurTrainer.compute_metrics(np.concatenate(T), np.concatenate(P))
    return per_fold, stats, pooled, per_class


# --------------------------------------------------------------------------
# Teste (ensemble dos modelos dos folds)
# --------------------------------------------------------------------------
def report_test(runs_dir, test_npz, test_info, k=5, strategy="topk", decision="unweighted",
                n_folds=5, cache=None):
    """
    Ensemble dos modelos dos folds no test.npz (só inferência). Se `cache` existir, usa-o em vez de
    voltar a prever (não são precisos os dados nem os modelos); se não existir, grava-o.
    """
    runs_dir = Path(runs_dir)
    cache = Path(cache) if cache else None
    if cache is not None and cache.exists():
        c = np.load(cache, allow_pickle=True)
        probs, y, pids = c["probs"], c["y"], c["pids"]
    else:
        data = np.load(test_npz, allow_pickle=True)
        X, y = data["cnn2d"], data["y"].astype(int)
        if X.ndim == 3:
            X = X[..., np.newaxis]
        pids = np.array(pd.read_csv(test_info, dtype={"pid": str})["pid"].tolist(), dtype=str)
        models = [keras.models.load_model(runs_dir / f"fold{f}" / "model.keras") for f in range(n_folds)]
        probs = np.mean([m.predict(X, batch_size=256, verbose=0) for m in models], axis=0)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, probs=probs, y=y, pids=pids)
    agg = PatientAggregator(strategy=strategy, k=k, decision=decision)
    yt, yp, _ = agg.aggregate(probs, y, pids)
    summary, per_class = MurmurTrainer.compute_metrics(yt, yp)
    return summary, per_class, _cm_df(yt, yp)


def calibrate_thresholds_saved(probs_val, y_val, pids_val, strategy="topk", decision="unweighted", k=3):
    """Limiares (th_present, th_unknown) que maximizam o WA numa corrida guardada (calibrados na própria validação: otimista)."""
    probs = np.load(probs_val)
    y = np.load(y_val)
    pids = np.load(pids_val, allow_pickle=True)
    agg = PatientAggregator(strategy=strategy, k=k, decision=decision)
    th, _ = MurmurTrainer(None).find_optimal_thresholds(probs, y, pids, agg)
    return tuple(float(t) for t in th)


def run_resnet_split(dados_dir, weight_mode="smoothed", strategy="topk", decision="unweighted", k=3,
                     epochs=25, batch_size=128, seed=42, out_root="sources_cnn/runs_resnet",
                     thresholds=None, force=False):
    """
    Transfer learning com ResNet50 congelada (extração de features com cache) + cabeça densa.
    Devolve: summary (dict), per_class (DataFrame), cm (DataFrame).
    """
    wm = _norm_weights(weight_mode)
    out_root = Path(out_root)
    feat_dir = out_root / "features"
    out = out_root / f"{wm or 'none'}_{strategy}_{decision}_k{k}_s{seed}"

    if force or not (out / "probs_val.npy").exists():
        Xtr, ytr, _ = _load_split(dados_dir, "train")
        Xva, yva, pva = _load_split(dados_dir, "val")

        # 1. Extrair (ou reutilizar) as 2048 features da ResNet50 congelada
        if not (feat_dir / "Ftr.npy").exists() or not (feat_dir / "Fva.npy").exists():
            feat_dir.mkdir(parents=True, exist_ok=True)
            extractor = MurmurResNet.build_extractor(frames=Xtr.shape[1], n_mels=Xtr.shape[2])
            Ftr = extractor.predict(Xtr, batch_size=64, verbose=1)
            Fva = extractor.predict(Xva, batch_size=64, verbose=1)
            np.save(feat_dir / "Ftr.npy", Ftr)
            np.save(feat_dir / "Fva.npy", Fva)
        else:
            Ftr = np.load(feat_dir / "Ftr.npy")
            Fva = np.load(feat_dir / "Fva.npy")

        # 2. Treinar apenas a cabeça densa sobre as features extraídas
        keras.utils.set_random_seed(seed)
        head = MurmurResNet.build_head(feature_dim=Ftr.shape[1])
        trainer = MurmurTrainer(head, weight_mode=wm)
        agg = PatientAggregator(strategy=strategy, k=k, decision=decision)
        hist = trainer.train(Ftr, ytr, Fva, yva, pva, aggregator=agg, epochs=epochs, batch_size=batch_size)

        out.mkdir(parents=True, exist_ok=True)
        head.save(out / "head.keras")
        pd.DataFrame(hist.history).to_csv(out / "history.csv", index=False)
        np.save(out / "probs_val.npy", head.predict(Fva, batch_size=128, verbose=0))
        np.save(out / "y_val.npy", yva)
        np.save(out / "pids_val.npy", pva)

    files = (out / "probs_val.npy", out / "y_val.npy", out / "pids_val.npy")
    if isinstance(thresholds, str) and thresholds == "auto":
        thresholds = calibrate_thresholds_saved(*files, strategy=strategy, decision=decision, k=k)
        print("limiares calibrados na validação:", thresholds)
    return eval_saved_split(*files, strategy=strategy, decision=decision, k=k, thresholds=thresholds)