# -*- coding: utf-8 -*-
"""
Inferência de Machine Learning e cálculo dos números frios (overround,
probabilidades implícitas e valor esperado negativo) para o TigerOver.
"""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from ml.treinar_modelo import MODEL_PATH, criar_atributos, treinar_e_salvar


def carregar_artefato() -> dict:
    """Carrega `modelo_tigerover.pkl`; se ainda não existir, treina a partir de BRA.csv."""
    if not MODEL_PATH.exists():
        return treinar_e_salvar()
    return joblib.load(MODEL_PATH)


def calcular_numeros_frios(odd_casa: float, odd_empate: float, odd_fora: float) -> dict:
    """Calcula probabilidades implícitas, overround e probabilidades justas (sem margem)."""
    p_casa = 1.0 / odd_casa
    p_emp = 1.0 / odd_empate
    p_fora = 1.0 / odd_fora
    soma = p_casa + p_emp + p_fora
    overround = (soma - 1.0) * 100.0

    # Probabilidades justas normalizadas para somar 100%
    justa_casa = p_casa / soma
    justa_emp = p_emp / soma
    justa_fora = p_fora / soma

    # Valor esperado negativo (-EV) médio embutido pela margem da casa
    ev_pct = ((1.0 / soma) - 1.0) * 100.0
    # Quanto a casa retém garantido a cada R$ 100 distribuídos proporcionalmente no mercado
    retencao_por_100 = (1.0 - (1.0 / soma)) * 100.0

    return {
        "prob_implicita": {
            "Mandante": p_casa * 100.0,
            "Empate": p_emp * 100.0,
            "Visitante": p_fora * 100.0,
        },
        "soma_prob_pct": soma * 100.0,
        "overround_pct": overround,
        "retencao_por_100": retencao_por_100,
        "prob_justa": {
            "Mandante": justa_casa * 100.0,
            "Empate": justa_emp * 100.0,
            "Visitante": justa_fora * 100.0,
        },
        "ev_teorico_pct": ev_pct,
    }


def _frequencia_historica_similar(df_hist: pd.DataFrame, diff_prob: float) -> dict:
    """Calcula a frequência real de H/D/A em jogos de perfil parecido no Brasileirão 2025."""
    janela = df_hist[(df_hist["diff_prob"] >= diff_prob - 0.15) & (df_hist["diff_prob"] <= diff_prob + 0.15)]
    if len(janela) < 25:
        janela = df_hist
    cont = janela["Res"].value_counts(normalize=True)
    return {
        "n_jogos_similares": int(len(janela)),
        "Mandante": float(cont.get("H", 0.0) * 100.0),
        "Empate": float(cont.get("D", 0.0) * 100.0),
        "Visitante": float(cont.get("A", 0.0) * 100.0),
    }


def consultar_modelo_ml(odd_casa: float, odd_empate: float, odd_fora: float) -> dict:
    """Executa o pipeline completo: números frios + regressão de saldo + calibração."""
    artefato = carregar_artefato()
    numeros = calcular_numeros_frios(odd_casa, odd_empate, odd_fora)

    entrada_bruta = pd.DataFrame(
        [
            {
                "AvgCH": float(odd_casa),
                "AvgCD": float(odd_empate),
                "AvgCA": float(odd_fora),
                "favorito_casa": "sim" if odd_casa < odd_fora else "nao",
            }
        ]
    )
    entrada_feat = criar_atributos(entrada_bruta)

    # 1. Previsão de saldo de gols pelo modelo de regressão de oficina_ML_grupo.ipynb
    saldo_previsto = float(artefato["modelo_regressao"].predict(entrada_feat)[0])
    saldo_linear = float(artefato["modelo_regressao_linear"].predict(entrada_feat)[0])

    # 2. Estimativa probabilística calibrada (H / D / A)
    clf = artefato["classificador_calibrado"]
    classes = list(artefato["classes_clf"])
    probs_raw = clf.predict_proba(entrada_feat[["prob_casa", "prob_empate", "prob_fora", "diff_prob"]])[0]
    mapa_probs = dict(zip(classes, probs_raw))
    prob_modelo = {
        "Mandante": float(mapa_probs.get("H", 0.0) * 100.0),
        "Empate": float(mapa_probs.get("D", 0.0) * 100.0),
        "Visitante": float(mapa_probs.get("A", 0.0) * 100.0),
    }

    # 3. Frequência real histórica no Brasileirão 2025 para jogos com perfil próximo
    diff_prob = float(entrada_feat["diff_prob"].iloc[0])
    freq_hist = _frequencia_historica_similar(artefato["historico_2025"], diff_prob)

    metricas_teste = artefato["metricas_teste"]
    mae_ref = metricas_teste["referencia_media"]["MAE"]
    mae_lin = metricas_teste["regressao_linear"]["MAE"]
    reducao_lin = metricas_teste["regressao_linear"].get("reducao_mae", 0.0) * 100.0

    return {
        "numeros_frios": numeros,
        "saldo_gols_previsto": saldo_previsto,
        "saldo_gols_linear": saldo_linear,
        "prob_modelo": prob_modelo,
        "freq_historica": freq_hist,
        "modelo_info": {
            "modelo_escolhido": artefato["modelo_escolhido_nome"],
            "n_jogos_2025": artefato["n_jogos_2025"],
            "mae_referencia": mae_ref,
            "mae_linear": mae_lin,
            "reducao_mae_pct": reducao_lin,
        },
    }
