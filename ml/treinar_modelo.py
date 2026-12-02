# -*- coding: utf-8 -*-
"""
Treinamento e persistência do modelo de Machine Learning do TigerOver.

Reproduz o pipeline de regressão de `oficina_ML_grupo.ipynb` (ABEX VI — UNO Chapecó)
sobre `dados/BRA.csv` (temporada 2025) e salva o artefato `ml/modelo_tigerover.pkl`.
"""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dados" / "BRA.csv"
MODEL_PATH = Path(__file__).resolve().parent / "modelo_tigerover.pkl"

ALVO = "saldo_gols"
COLUNAS_FORA = [
    "Country", "League", "Season", "Date", "Time", "Home", "Away",
    "HG", "AG", "Res",
    "PSCH", "PSCD", "PSCA", "MaxCH", "MaxCD", "MaxCA",
    "BFECH", "BFECD", "BFECA", "B365CH", "B365CD", "B365CA",
]
SEED = 42
PROPORCAO_TESTE = 0.25


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as regras fixas de limpeza da base BRA.csv para a temporada 2025."""
    d = df.copy()
    d.columns = [c.replace("\ufeff", "") for c in d.columns]
    for col in d.select_dtypes(exclude="number").columns:
        d[col] = (
            d[col]
            .astype(str)
            .str.strip()
            .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        )
    d = d[d["Season"].astype(str) == "2025"]
    for col in ["HG", "AG", "AvgCH", "AvgCD", "AvgCA"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["saldo_gols"] = d["HG"] - d["AG"]
    d["favorito_casa"] = np.where(d["AvgCH"] < d["AvgCA"], "sim", "nao")
    d = d.drop_duplicates()
    d = d[d[ALVO].notna() & d[["AvgCH", "AvgCD", "AvgCA"]].notna().all(axis=1)]
    return d


def criar_atributos(X: pd.DataFrame) -> pd.DataFrame:
    """Deriva probabilidades implícitas (1/odd) e diferença de favoritismo."""
    out = X.copy()
    out["prob_casa"] = 1.0 / out["AvgCH"]
    out["prob_empate"] = 1.0 / out["AvgCD"]
    out["prob_fora"] = 1.0 / out["AvgCA"]
    out["diff_prob"] = out["prob_casa"] - out["prob_fora"]
    return out


def _criar_preparo(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numericas", SimpleImputer(strategy="median"), num_cols),
            (
                "categoricas",
                Pipeline(
                    [
                        ("ausente", SimpleImputer(strategy="constant", fill_value="ausente")),
                        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )


def _metricas(y_real: pd.Series, prev: np.ndarray, mae_ref: float | None = None) -> dict:
    mae = float(mean_absolute_error(y_real, prev))
    rmse = float(np.sqrt(mean_squared_error(y_real, prev)))
    res = {"MAE": mae, "RMSE": rmse}
    if mae_ref:
        res["reducao_mae"] = float(1.0 - mae / mae_ref)
    return res


def treinar_e_salvar(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    """Treina o pipeline de regressão + calibrador de probabilidades e salva em disco."""
    df_bruto = pd.read_csv(data_path, sep=None, engine="python")
    df = limpar(df_bruto)

    y = df[ALVO]
    X = df.drop(columns=[ALVO] + [c for c in COLUNAS_FORA if c in df.columns])

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=PROPORCAO_TESTE, random_state=SEED
    )
    X_treino = criar_atributos(X_treino)
    X_teste = criar_atributos(X_teste)

    num_cols = [c for c in X_treino.columns if pd.api.types.is_numeric_dtype(X_treino[c])]
    cat_cols = [c for c in X_treino.columns if c not in num_cols]

    # Split de validação dentro do treino para selecionar profundidade da árvore
    X_aj, X_val, y_aj, y_val = train_test_split(
        X_treino, y_treino, test_size=0.25, random_state=SEED
    )

    def _pipe(modelo):
        return Pipeline([("preparo", _criar_preparo(num_cols, cat_cols)), ("modelo", modelo)])

    ref_val = _pipe(DummyRegressor(strategy="mean")).fit(X_aj, y_aj)
    mae_ref_val = float(mean_absolute_error(y_val, ref_val.predict(X_val)))

    melhor_prof = 1
    melhor_mae_arv = float("inf")
    for p in range(1, 16):
        m = _pipe(DecisionTreeRegressor(max_depth=p, min_samples_leaf=10, random_state=SEED)).fit(X_aj, y_aj)
        mae_v = float(mean_absolute_error(y_val, m.predict(X_val)))
        if mae_v < melhor_mae_arv:
            melhor_mae_arv = mae_v
            melhor_prof = p

    candidatos_val = {
        "referencia_media": ref_val,
        "regressao_linear": _pipe(LinearRegression()).fit(X_aj, y_aj),
        f"arvore_prof_{melhor_prof}": _pipe(
            DecisionTreeRegressor(max_depth=melhor_prof, min_samples_leaf=10, random_state=SEED)
        ).fit(X_aj, y_aj),
    }
    scores_val = {k: _metricas(y_val, m.predict(X_val), mae_ref_val) for k, m in candidatos_val.items()}
    modelo_escolhido_nome = min(scores_val, key=lambda k: scores_val[k]["MAE"])

    # Ajuste final em todo X_treino e avaliação única em X_teste
    modelos_finais = {
        "referencia_media": _pipe(DummyRegressor(strategy="mean")).fit(X_treino, y_treino),
        "regressao_linear": _pipe(LinearRegression()).fit(X_treino, y_treino),
        f"arvore_prof_{melhor_prof}": _pipe(
            DecisionTreeRegressor(max_depth=melhor_prof, min_samples_leaf=10, random_state=SEED)
        ).fit(X_treino, y_treino),
    }
    mae_ref_teste = float(
        mean_absolute_error(y_teste, modelos_finais["referencia_media"].predict(X_teste))
    )
    metricas_teste = {
        k: _metricas(y_teste, m.predict(X_teste), mae_ref_teste) for k, m in modelos_finais.items()
    }

    # Se a árvore ou linear empatarem ou ficarem piores que a média, mantemos a regressão escolhida
    # mas garantimos que um regressor não-trivial esteja disponível para análise comparativa.
    modelo_regressao = modelos_finais[modelo_escolhido_nome]
    if modelo_escolhido_nome == "referencia_media":
        modelo_regressao = modelos_finais["regressao_linear"]
        modelo_escolhido_nome = "regressao_linear (fallback sobre referencia)"

    # Modelo auxiliar de classificação (H, D, A) para comparar probabilidades (calibração)
    X_full_feat = criar_atributos(X)
    y_res = df.loc[X_full_feat.index, "Res"]
    clf_calib = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    clf_calib.fit(X_full_feat[["prob_casa", "prob_empate", "prob_fora", "diff_prob"]], y_res)

    # Tabela resumida de frequências históricas por faixa de favoritismo para gráficos
    df_hist = X_full_feat[["prob_casa", "prob_empate", "prob_fora", "diff_prob"]].copy()
    df_hist["Res"] = y_res.values
    df_hist["saldo_gols"] = y.values

    artefato = {
        "modelo_regressao": modelo_regressao,
        "modelo_regressao_linear": modelos_finais["regressao_linear"],
        "modelo_escolhido_nome": modelo_escolhido_nome,
        "classificador_calibrado": clf_calib,
        "classes_clf": list(clf_calib.classes_),
        "metricas_teste": metricas_teste,
        "n_jogos_2025": int(len(df)),
        "n_treino": int(len(X_treino)),
        "n_teste": int(len(X_teste)),
        "historico_2025": df_hist,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefato, model_path)
    return artefato


if __name__ == "__main__":
    info = treinar_e_salvar()
    print(f"Modelo salvo em: {MODEL_PATH}")
    print(f"Jogos Brasileirão 2025: {info['n_jogos_2025']}")
    print(f"Modelo escolhido: {info['modelo_escolhido_nome']}")
    for nome, m in info["metricas_teste"].items():
        print(f"  - {nome}: MAE={m['MAE']:.3f}, RMSE={m['RMSE']:.3f}, Redução MAE={m.get('reducao_mae', 0)*100:.1f}%")
