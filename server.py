# -*- coding: utf-8 -*-
"""
TigerOver — Servidor Web Rápido e Responsivo (Starlette + Uvicorn)
Serve o Dashboard Interativo (Produto 1) e o TigerOver Agent (Produto 2)
integrado ao modelo de ML (`ml/modelo_tigerover.pkl`) e à API do Claude.

Executar:
    python server.py
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ai.claude_client import (
    extrair_odds_com_claude,
    extrair_odds_regex,
    gerar_explicacao_local_fallback,
    gerar_explicacao_tigerover,
    obter_config_claude,
)
from ml.modelo_ml import consultar_modelo_ml

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dados"
WEB_DIR = ROOT / "web"
ASSETS_DIR = ROOT / "assets"
SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"

CASA_LOGOS = {
    "Média do mercado": "/assets/logos/media_mercado.png",
    "Bet365": "/assets/logos/bet365.png",
    "Pinnacle": "/assets/logos/pinnacle.png",
    "Betfair Exchange": "/assets/logos/betfair_exchange.png",
    "Máxima do mercado": "/assets/logos/maxima_mercado.png",
}


def _slug_clube(nome: str) -> str:
    s = unicodedata.normalize("NFKD", str(nome)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def club_logo_url(nome: str | None) -> str | None:
    if not nome:
        return None
    slug = _slug_clube(nome)
    # Verifica correspondência exata ou parcial nos arquivos em assets/clubes/
    clubes_dir = ASSETS_DIR / "clubes"
    if not clubes_dir.exists():
        return None
    if (clubes_dir / f"{slug}.png").exists():
        return f"/assets/clubes/{slug}.png"
    for p in clubes_dir.glob("*.png"):
        if p.stem in slug or slug in p.stem:
            return f"/assets/clubes/{p.stem}.png"
    return None

MESES = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
}


@lru_cache(maxsize=1)
def _carregar_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    fato = pd.read_csv(DATA_DIR / "fato_odds_partida.csv")
    dcasa = pd.read_csv(DATA_DIR / "dim_casa_aposta.csv")
    dres = pd.read_csv(DATA_DIR / "dim_resultado.csv")
    dtempo = pd.read_csv(DATA_DIR / "dim_tempo.csv")
    dclube = pd.read_csv(DATA_DIR / "dim_clube.csv")

    f = (
        fato.merge(dcasa, on="id_casa")
        .merge(dres, on="id_resultado")
        .merge(dtempo[["id_tempo", "data", "mes"]], on="id_tempo")
    )
    f = f.merge(
        dclube.rename(columns={"id_clube": "id_mandante", "nome_clube": "mandante"}),
        on="id_mandante",
    )
    f = f.merge(
        dclube.rename(columns={"id_clube": "id_visitante", "nome_clube": "visitante"}),
        on="id_visitante",
    )
    return f, dcasa


def _resumo_dashboard(meses: list[int] | None = None, casas: list[str] | None = None) -> dict[str, Any]:
    fato, dcasa = _carregar_base()
    meses_disp = sorted(fato["mes"].dropna().unique().astype(int).tolist())
    casas_disp = list(dcasa["nome_casa"])

    sel_meses = [m for m in (meses or meses_disp) if m in meses_disp] or meses_disp
    sel_casas = [c for c in (casas or casas_disp) if c in casas_disp] or casas_disp

    F = fato[fato["mes"].isin(sel_meses)].copy()
    F_casas = F[F["nome_casa"].isin(sel_casas)].copy()
    casa_base = "Média do mercado" if "Média do mercado" in sel_casas else sel_casas[0]
    jogos = F_casas[F_casas["nome_casa"] == casa_base].copy()
    if jogos.empty:
        jogos = F.drop_duplicates(subset=["id_tempo", "id_mandante", "id_visitante"]).copy()

    ov_media = float(jogos["overround"].mean()) if not jogos.empty else 0.0
    taxa_mand = float((jogos["sigla"] == "H").mean() * 100.0) if not jogos.empty else 0.0
    taxa_emp = float((jogos["sigla"] == "D").mean() * 100.0) if not jogos.empty else 0.0
    taxa_vis = float((jogos["sigla"] == "A").mean() * 100.0) if not jogos.empty else 0.0

    fav = (
        jogos[["odd_casa", "odd_empate", "odd_fora"]]
        .idxmin(axis=1)
        .map({"odd_casa": "H", "odd_empate": "D", "odd_fora": "A"})
    )
    taxa_fav = float((fav.values == jogos["sigla"].values).mean() * 100.0) if not jogos.empty else 0.0

    # Séries mensais baseadas na casa base selecionada
    m_ov = jogos.groupby("mes")["overround"].mean().sort_index()
    m_mand = jogos.groupby("mes")["sigla"].apply(lambda s: float((s == "H").mean() * 100.0)).sort_index()
    m_fav = (
        jogos.assign(acertou=(fav.values == jogos["sigla"].values))
        .groupby("mes")["acertou"]
        .mean()
        .mul(100.0)
        .sort_index()
    )

    # Evolução dinâmica para todas as casas selecionadas nos filtros
    evolucao = {}
    for nome_c in sel_casas:
        sub = F_casas[F_casas["nome_casa"] == nome_c].groupby("mes")["overround"].mean().sort_index()
        if not sub.empty:
            evolucao[nome_c] = {
                "meses": [MESES.get(int(m), str(m)) for m in sub.index],
                "valores": [round(float(v), 2) for v in sub.values],
            }

    # Estatísticas por casa
    d_casa = (
        F[F["nome_casa"].isin(sel_casas)]
        .groupby("nome_casa")["overround"]
        .agg(["mean", "min", "max", "count"])
        .sort_values("mean", ascending=True)
    )
    por_casa = [
        {
            "casa": str(nome),
            "logo": CASA_LOGOS.get(str(nome), "/assets/logos/media_mercado.png"),
            "media": round(float(r["mean"]), 2),
            "min": round(float(r["min"]), 2),
            "max": round(float(r["max"]), 2),
            "count": int(r["count"]),
        }
        for nome, r in d_casa.iterrows()
    ]

    # Distribuição dos resultados
    dist = jogos["sigla"].value_counts().reindex(["H", "D", "A"]).fillna(0)
    distribuicao = {
        "labels": ["Mandante", "Empate", "Visitante"],
        "counts": [int(dist["H"]), int(dist["D"]), int(dist["A"])],
        "pcts": [round(taxa_mand, 1), round(taxa_emp, 1), round(taxa_vis, 1)],
    }

    # Odds x Realidade (calibração)
    calibracao = {
        "categorias": ["Mandante", "Empate", "Visitante"],
        "prob_implicita": [
            round(float(jogos["prob_casa"].mean() * 100.0), 1),
            round(float(jogos["prob_empate"].mean() * 100.0), 1),
            round(float(jogos["prob_fora"].mean() * 100.0), 1),
        ],
        "freq_real": [round(taxa_mand, 1), round(taxa_emp, 1), round(taxa_vis, 1)],
    }

    # Top 5 jogos por overround
    top5_df = jogos.sort_values("overround", ascending=False).head(5)
    top5 = [
        {
            "partida": f"{r['mandante']} × {r['visitante']}",
            "mandante": str(r["mandante"]),
            "visitante": str(r["visitante"]),
            "mandante_logo": club_logo_url(str(r["mandante"])),
            "visitante_logo": club_logo_url(str(r["visitante"])),
            "data": str(r["data"]),
            "placar": f"{int(r['gols_mandante'])}–{int(r['gols_visitante'])}",
            "odds": f"{r['odd_casa']:.2f} / {r['odd_empate']:.2f} / {r['odd_fora']:.2f}",
            "overround": round(float(r["overround"]), 2),
        }
        for _, r in top5_df.iterrows()
    ]

    # Lista completa de jogos reais da base do trabalho (ordenada por data desc) para seleção no modal
    reais_df = jogos.sort_values("data", ascending=False)
    exemplos_reais = [
        {
            "label": f"{r['mandante']} × {r['visitante']} ({r['data']})",
            "data": str(r["data"]),
            "mandante": str(r["mandante"]),
            "visitante": str(r["visitante"]),
            "mandante_logo": club_logo_url(str(r["mandante"])),
            "visitante_logo": club_logo_url(str(r["visitante"])),
            "odd_casa": round(float(r["odd_casa"]), 2),
            "odd_empate": round(float(r["odd_empate"]), 2),
            "odd_fora": round(float(r["odd_fora"]), 2),
            "overround": round(float(r["overround"]), 2),
            "placar_real": f"{int(r['gols_mandante'])}x{int(r['gols_visitante'])}",
        }
        for _, r in reais_df.iterrows()
    ]

    # Indicadores reais por clube (todos os 20 clubes da dim_clube.csv)
    _, _ = _carregar_base()
    todos_clubes = pd.read_csv(DATA_DIR / "dim_clube.csv")["nome_clube"].tolist()
    por_clube = []
    for cl in todos_clubes:
        sub_m = jogos[jogos["mandante"] == cl]
        sub_v = jogos[jogos["visitante"] == cl]
        n_jogos = int(len(sub_m) + len(sub_v))
        vits = int((sub_m["sigla"] == "H").sum() + (sub_v["sigla"] == "A").sum())
        ov_c = float(pd.concat([sub_m["overround"], sub_v["overround"]]).mean()) if n_jogos > 0 else 0.0
        por_clube.append(
            {
                "clube": str(cl),
                "logo": club_logo_url(cl),
                "jogos": n_jogos,
                "vitorias": vits,
                "aproveitamento_vitorias_pct": round((vits / n_jogos * 100.0) if n_jogos else 0.0, 1),
                "overround_medio": round(ov_c, 2),
            }
        )

    return {
        "filtros": {
            "meses_disp": [{"id": m, "nome": MESES.get(m, str(m))} for m in meses_disp],
            "casas_disp": [{"nome": c, "logo": CASA_LOGOS.get(c, "/assets/logos/media_mercado.png")} for c in casas_disp],
            "meses_sel": sel_meses,
            "casas_sel": sel_casas,
        },
        "kpis": {
            "overround_medio": round(ov_media, 2),
            "vitoria_mandante": round(taxa_mand, 1),
            "acerto_favorito": round(taxa_fav, 1),
            "empates": round(taxa_emp, 1),
            "total_jogos": int(len(jogos)),
            "vitorias_mandante_n": int((jogos["sigla"] == "H").sum()),
            "spark_overround": {
                "x": [MESES.get(int(m), str(m)) for m in m_ov.index],
                "y": [round(float(v), 2) for v in m_ov.values],
            },
            "spark_mandante": {
                "x": [MESES.get(int(m), str(m)) for m in m_mand.index],
                "y": [round(float(v), 1) for v in m_mand.values],
            },
            "spark_favorito": {
                "x": [MESES.get(int(m), str(m)) for m in m_fav.index],
                "y": [round(float(v), 1) for v in m_fav.values],
            },
        },
        "evolucao": evolucao,
        "por_casa": por_casa,
        "distribuicao": distribuicao,
        "calibracao": calibracao,
        "top5": top5,
        "por_clube": por_clube,
        "exemplos_reais": exemplos_reais,
    }


async def index(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def api_dashboard(request: Request) -> JSONResponse:
    meses_q = request.query_params.get("meses", "")
    casas_q = request.query_params.get("casas", "")
    meses = [int(x) for x in meses_q.split(",") if x.strip().isdigit()] if meses_q else None
    casas = [x.strip() for x in casas_q.split("|") if x.strip()] if casas_q else None
    return JSONResponse(_resumo_dashboard(meses, casas))


async def api_config_get(request: Request) -> JSONResponse:
    key, base_url, model, ws = obter_config_claude()
    return JSONResponse(
        {
            "has_key": bool(key),
            "key_preview": (key[:12] + "..." + key[-4:]) if len(key) > 16 else ("configurada" if key else ""),
            "is_user_scoped_key": key.startswith("sk-ant-usr-"),
            "has_workspace_id": bool(ws),
            "workspace_id": ws or "",
            "model": model,
            "base_url": base_url or "",
        }
    )


async def api_config_post(request: Request) -> JSONResponse:
    body = await request.json()
    key = str(body.get("api_key", "")).strip()
    ws = str(body.get("workspace_id", "")).strip()
    model = str(body.get("model", "")).strip() or "claude-haiku-5-5"
    base_url = str(body.get("base_url", "")).strip()

    # Atualiza apenas os valores informados preservando chave existente se campo vier vazio
    cur_key, cur_url, cur_mdl, cur_ws = obter_config_claude()
    final_key = key or cur_key
    final_ws = ws if "workspace_id" in body else (cur_ws or "")
    final_mdl = model or cur_mdl
    final_url = base_url if "base_url" in body else (cur_url or "")

    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    linhas = [
        "# Configurado pelo TigerOver (arquivo ignorado no .gitignore)",
        f'ANTHROPIC_API_KEY = "{final_key}"',
        f'ANTHROPIC_MODEL = "{final_mdl}"',
    ]
    if final_ws:
        linhas.append(f'ANTHROPIC_WORKSPACE_ID = "{final_ws}"')
    if final_url:
        linhas.append(f'ANTHROPIC_BASE_URL = "{final_url}"')
    SECRETS_PATH.write_text("\n".join(linhas) + "\n", encoding="utf-8")

    os.environ["ANTHROPIC_API_KEY"] = final_key
    os.environ["ANTHROPIC_MODEL"] = final_mdl
    if final_ws:
        os.environ["ANTHROPIC_WORKSPACE_ID"] = final_ws
    elif "ANTHROPIC_WORKSPACE_ID" in os.environ:
        del os.environ["ANTHROPIC_WORKSPACE_ID"]

    return JSONResponse({"ok": True, "model": final_mdl, "has_workspace_id": bool(final_ws)})


async def api_config_test(request: Request) -> JSONResponse:
    """Testa em tempo real a chave + workspace_id + modelo na API da Anthropic."""
    body = await request.json()
    cur_key, cur_url, cur_mdl, cur_ws = obter_config_claude()
    key = str(body.get("api_key", "")).strip() or cur_key
    ws = str(body.get("workspace_id", "")).strip() or cur_ws
    mdl = str(body.get("model", "")).strip() or cur_mdl

    if not key:
        return JSONResponse({"ok": False, "detail": "Nenhuma chave ANTHROPIC_API_KEY informada."})
    try:
        from ai.claude_client import _criar_cliente, _formatar_erro_api

        client = _criar_cliente(key, cur_url, ws)
        kwargs: dict[str, Any] = {
            "model": mdl,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Responda apenas: OK"}],
        }
        if ws:
            kwargs["workspace_id"] = ws
        resp = client.messages.create(**kwargs)
        txt = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        return JSONResponse({"ok": True, "detail": f"Conexão validada com {mdl} (resposta: {txt})"})
    except Exception as exc:
        from ai.claude_client import _formatar_erro_api

        return JSONResponse({"ok": False, "detail": _formatar_erro_api(exc, key)})


async def api_chat(request: Request) -> JSONResponse:
    """
    Endpoint do TigerOver Agent:
    Recebe multipart/form-data (mensagem + imagem opcional), consulta Claude + Modelo ML
    e retorna os passos executados, métricas frias, dados do gráfico e resposta conversacional.
    """
    form = await request.form()
    texto = str(form.get("message", "") or "").strip()
    contexto_ant_raw = str(form.get("pending_extracao", "") or "").strip()
    contexto_ant = None
    if contexto_ant_raw:
        try:
            contexto_ant = json.loads(contexto_ant_raw)
        except Exception:
            contexto_ant = None
    upload = form.get("file")

    img_bytes: bytes | None = None
    img_mime: str | None = None
    arquivo_meta: dict[str, Any] | None = None
    if upload is not None and hasattr(upload, "read"):
        img_bytes = await upload.read()
        if img_bytes:
            img_mime = getattr(upload, "content_type", None) or "image/png"
            arquivo_meta = {
                "nome": getattr(upload, "filename", "imagem.png"),
                "tipo": img_mime,
                "tamanho_kb": round(len(img_bytes) / 1024.0, 1),
            }

    texto_efetivo = texto or "Analise a imagem enviada e valide as odds com o modelo preditivo."
    cfg_key, cfg_url, cfg_model, cfg_ws = obter_config_claude()

    passos: list[dict[str, str]] = []
    if arquivo_meta:
        passos.append({"etapa": "1. Leitura de arquivo", "detalhe": f"Imagem `{arquivo_meta['nome']}` ({arquivo_meta['tamanho_kb']} KB) recebida para visão."})
    else:
        passos.append({"etapa": "1. Entrada do usuário", "detalhe": "Mensagem recebida para análise."})

    erro_claude: str | None = None
    extracao: dict[str, Any] | None = None

    t0_claude = time.perf_counter()
    try:
        extracao = extrair_odds_com_claude(
            texto_usuario=texto_efetivo,
            image_bytes=img_bytes,
            image_media_type=img_mime,
            api_key=cfg_key,
            base_url=cfg_url,
            model=cfg_model,
            workspace_id=cfg_ws,
            contexto_anterior=contexto_ant,
        )
        ms_ext = int((time.perf_counter() - t0_claude) * 1000)
        passos.append({"etapa": f"2. Claude ({cfg_model})", "detalhe": f"Extração estruturada concluída ({ms_ext} ms)."})
    except Exception as exc:
        ms_ext = int((time.perf_counter() - t0_claude) * 1000)
        erro_claude = str(exc)
        passos.append({"etapa": f"2. Claude ({cfg_model})", "detalhe": f"Erro na chamada: {erro_claude}"})
        extracao = extrair_odds_regex(texto_efetivo)
        if extracao.get("encontrou_odds"):
            passos.append({"etapa": "2b. Fallback numérico local", "detalhe": "Trinca de odds identificada no texto."})

    # Tenta associar os escudos dos clubes (da extração ou citados na mensagem) + verificar partida real na base 2025
    partida_verificada: dict[str, Any] | None = None
    if extracao is not None:
        m_logo = club_logo_url(extracao.get("mandante"))
        v_logo = club_logo_url(extracao.get("visitante"))
        fato_df, _ = _carregar_base()
        if not m_logo or not v_logo:
            clubes_df = pd.read_csv(DATA_DIR / "dim_clube.csv")
            txt_low = texto_efetivo.lower()
            encontrados = []
            for nome_c in clubes_df["nome_clube"].tolist():
                base_n = nome_c.lower().replace(" rj", "").replace("-", " ")
                if base_n in txt_low or nome_c.lower() in txt_low:
                    encontrados.append((txt_low.find(base_n if base_n in txt_low else nome_c.lower()), nome_c))
            encontrados.sort(key=lambda x: x[0])
            if len(encontrados) >= 2:
                extracao["mandante"] = encontrados[0][1]
                extracao["visitante"] = encontrados[1][1]
                m_logo = club_logo_url(encontrados[0][1])
                v_logo = club_logo_url(encontrados[1][1])
        extracao["mandante_logo"] = m_logo
        extracao["visitante_logo"] = v_logo

        # Procura partida correspondente na base do Brasileirão 2025
        if extracao.get("mandante") and extracao.get("visitante"):
            m_slug = _slug_clube(extracao["mandante"])
            v_slug = _slug_clube(extracao["visitante"])
            sub_p = fato_df[
                (fato_df["nome_casa"] == "Média do mercado")
                & (fato_df["mandante"].map(_slug_clube) == m_slug)
                & (fato_df["visitante"].map(_slug_clube) == v_slug)
            ]
            if not sub_p.empty:
                r0 = sub_p.iloc[0]
                partida_verificada = {
                    "data": str(r0["data"]),
                    "mandante": str(r0["mandante"]),
                    "visitante": str(r0["visitante"]),
                    "placar_real": f"{int(r0['gols_mandante'])}x{int(r0['gols_visitante'])}",
                    "odd_media_mercado": {
                        "odd_casa": round(float(r0["odd_casa"]), 2),
                        "odd_empate": round(float(r0["odd_empate"]), 2),
                        "odd_fora": round(float(r0["odd_fora"]), 2),
                        "overround_pct": round(float(r0["overround"]), 2),
                    },
                }

    # Checa se faltam dados obrigatórios (qualquer uma das 3 odds <= 1 ou None)
    odds_ok = bool(
        extracao
        and extracao.get("odd_casa")
        and extracao.get("odd_empate")
        and extracao.get("odd_fora")
        and float(extracao["odd_casa"]) > 1.0
        and float(extracao["odd_empate"]) > 1.0
        and float(extracao["odd_fora"]) > 1.0
    )
    campos_faltando = []
    if extracao and (extracao.get("intencao_validar_aposta") or arquivo_meta) and not odds_ok:
        for k, nome_c in [("odd_casa", "Odd do Mandante"), ("odd_empate", "Odd do Empate"), ("odd_fora", "Odd do Visitante")]:
            if not extracao.get(k) or float(extracao.get(k) or 0) <= 1.0:
                campos_faltando.append(nome_c)
        extracao["encontrou_odds"] = False
        extracao["campos_faltando"] = campos_faltando

    ml_res: dict[str, Any] | None = None
    if extracao and odds_ok:
        extracao["encontrou_odds"] = True
        mand = extracao.get("mandante") or "Mandante"
        vis = extracao.get("visitante") or "Visitante"
        ml_res = consultar_modelo_ml(
            float(extracao["odd_casa"]),
            float(extracao["odd_empate"]),
            float(extracao["odd_fora"]),
        )
        info = ml_res["modelo_info"]
        nf = ml_res["numeros_frios"]
        passos.append(
            {
                "etapa": "3. Modelo Preditivo ML (modelo_tigerover.pkl)",
                "detalhe": (
                    f"{mand} × {vis} | Modelo: {info['modelo_escolhido']} + LogisticRegression | "
                    f"Saldo previsto: {ml_res['saldo_gols_previsto']:+.2f} | "
                    f"Overround: {nf['overround_pct']:.2f}% | -EV: {nf['ev_teorico_pct']:.2f}%"
                ),
            }
        )
    else:
        passos.append({"etapa": "3. Modelo Preditivo ML", "detalhe": "Nenhuma trinca completa de odds 1X2 informada para regressão."})

    dash = _resumo_dashboard()
    resumo_base = {
        "overround_medio_tradicional_pct": dash["kpis"]["overround_medio"],
        "margem_betfair_exchange_pct": 0.60,
        "vitoria_mandante_pct": dash["kpis"]["vitoria_mandante"],
        "acerto_favorito_pct": dash["kpis"]["acerto_favorito"],
        "empates_pct": dash["kpis"]["empates"],
        "total_jogos_temporada": dash["kpis"]["total_jogos"],
    }

    t0_exp = time.perf_counter()
    if erro_claude is None:
        try:
            resposta = gerar_explicacao_tigerover(
                texto_usuario=texto_efetivo,
                extracao=extracao,
                ml_resultado=ml_res,
                resumo_base=resumo_base,
                api_key=cfg_key,
                base_url=cfg_url,
                model=cfg_model,
                workspace_id=cfg_ws,
                partida_verificada=partida_verificada,
            )
            ms_exp = int((time.perf_counter() - t0_exp) * 1000)
            passos.append({"etapa": "4. Resposta conversacional", "detalhe": f"Explicação gerada por {cfg_model} ({ms_exp} ms)."})
        except Exception as exc:
            ms_exp = int((time.perf_counter() - t0_exp) * 1000)
            erro_claude = str(exc)
            resposta = (
                f"**Aviso da API Claude:** {erro_claude}\n\n" + gerar_explicacao_local_fallback(extracao, ml_res)
                if (ml_res and extracao)
                else f"**Erro na API do Claude:** {erro_claude}"
            )
            passos.append({"etapa": "4. Resposta conversacional", "detalhe": "Gerada via cálculo matemático local (fallback)."})
    else:
        ms_exp = int((time.perf_counter() - t0_exp) * 1000)
        if ml_res and extracao:
            resposta = f"**Aviso da API Claude:** {erro_claude}\n\n" + gerar_explicacao_local_fallback(extracao, ml_res)
            passos.append({"etapa": "4. Resposta conversacional", "detalhe": "Gerada via cálculo local + modelo ML."})
        else:
            resposta = (
                f"**Erro na API do Claude:** {erro_claude}\n\n"
                "Enquanto isso, você também pode digitar as 3 odds no texto (ex.: `Flamengo x Vasco 1.85 3.40 4.20`) "
                "para rodar o modelo preditivo ML localmente."
            )
            passos.append({"etapa": "4. Diagnóstico", "detalhe": "Aguardando trinca de odds em texto."})

    # Monta bloco estilo terminal real (comandos + linha a linha + STDOUT real impresso)
    img_repr = f"bytes({arquivo_meta['tamanho_kb']} KB, '{arquivo_meta['tipo']}')" if arquivo_meta else "None"
    ext_sem_logos = {k: v for k, v in (extracao or {}).items() if not k.endswith("_logo")}
    term_linhas = [
        "$ python -m tigerover.agent --executar-validacao",
        f"[in]  texto_usuario = {json.dumps(texto_efetivo, ensure_ascii=False)}",
        f"[in]  anexo_imagem  = {img_repr}",
        "",
        f">>> from ai.claude_client import extrair_odds_com_claude",
        f">>> extracao = extrair_odds_com_claude(model='{cfg_model}', workspace_id='{cfg_ws or ''}', texto_usuario=..., image_bytes=...)",
        f"[out] Claude ({ms_ext} ms) -> {json.dumps(ext_sem_logos, ensure_ascii=False)}",
    ]
    if ml_res and extracao:
        oc = float(extracao["odd_casa"])
        od = float(extracao["odd_empate"])
        oa = float(extracao["odd_fora"])
        pc, pe, pf = 1.0 / oc, 1.0 / od, 1.0 / oa
        diff_p = pc - pf
        fav_c = "sim" if oc < oa else "nao"
        nf = ml_res["numeros_frios"]
        pm = ml_res["prob_modelo"]
        fh = ml_res["freq_historica"]
        info = ml_res["modelo_info"]
        term_linhas.extend(
            [
                "",
                ">>> from ml.modelo_ml import consultar_modelo_ml",
                f">>> ml_res = consultar_modelo_ml(odd_casa={oc:.2f}, odd_empate={od:.2f}, odd_fora={oa:.2f})",
                "[ml]  Carregando artefato treinado: ml/modelo_tigerover.pkl (380 jogos Brasileirao 2025)",
                f"[in]  entrada_feat = {{'AvgCH': {oc:.2f}, 'AvgCD': {od:.2f}, 'AvgCA': {oa:.2f}, 'favorito_casa': '{fav_c}', 'prob_casa': {pc:.4f}, 'prob_empate': {pe:.4f}, 'prob_fora': {pf:.4f}, 'diff_prob': {diff_p:+.4f}}}",
                ">>> saldo = artefato['modelo_regressao'].predict(entrada_feat)[0]",
                f"[out] {info['modelo_escolhido']}.predict() -> saldo_gols = {ml_res['saldo_gols_previsto']:+.3f} (MAE teste={info['mae_linear']:.3f} vs ref={info['mae_referencia']:.3f})",
                ">>> probs = artefato['classificador_calibrado'].predict_proba(entrada_feat[['prob_casa','prob_empate','prob_fora','diff_prob']])[0]",
                f"[out] LogisticRegression.predict_proba() -> Mandante={pm['Mandante']:.1f}% | Empate={pm['Empate']:.1f}% | Visitante={pm['Visitante']:.1f}%",
                f"[out] Historico 2025 (n={fh['n_jogos_similares']} jogos) -> Mandante={fh['Mandante']:.1f}% | Empate={fh['Empate']:.1f}% | Visitante={fh['Visitante']:.1f}%",
                ">>> overround = ((1/odd_casa) + (1/odd_empate) + (1/odd_fora) - 1) * 100",
                f"[out] soma_prob={nf['soma_prob_pct']:.2f}% | overround={nf['overround_pct']:.2f}% | ev_teorico={nf['ev_teorico_pct']:.2f}%",
            ]
        )
    term_linhas.extend(
        [
            "",
            ">>> resposta = gerar_explicacao_tigerover(texto_usuario, extracao, ml_res, resumo_base)",
            f"[out] {cfg_model} ({ms_exp} ms) -> {len(resposta)} caracteres gerados | status=OK" if erro_claude is None else f"[err] {erro_claude}",
        ]
    )
    codigo_executado = "\n".join(term_linhas)

    return JSONResponse(
        {
            "ok": True,
            "claude_model": cfg_model,
            "ml_model": ml_res["modelo_info"]["modelo_escolhido"] + " + LogisticRegression" if ml_res else "modelo_tigerover.pkl (standby)",
            "erro_claude": erro_claude,
            "precisa_completar": bool(campos_faltando),
            "campos_faltando": campos_faltando,
            "arquivo": arquivo_meta,
            "extracao": extracao,
            "ml_resultado": ml_res,
            "passos": passos,
            "codigo_executado": codigo_executado,
            "resposta": resposta,
        }
    )


async def api_download_csv(request: Request) -> FileResponse | JSONResponse:
    """Disponibiliza para download os CSVs reais do esquema estrela e da base de ML."""
    permitidos = {
        "fato_odds_partida.csv",
        "dim_tempo.csv",
        "dim_clube.csv",
        "dim_casa_aposta.csv",
        "dim_resultado.csv",
        "BRA.csv",
    }
    nome = request.path_params.get("filename", "")
    if nome not in permitidos:
        return JSONResponse({"error": "Arquivo não encontrado."}, status_code=404)
    caminho = DATA_DIR / nome
    if not caminho.exists():
        return JSONResponse({"error": "Arquivo ausente."}, status_code=404)
    return FileResponse(
        caminho,
        media_type="text/csv; charset=utf-8",
        filename=nome,
    )


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/dashboard", api_dashboard, methods=["GET"]),
        Route("/api/dados/{filename}", api_download_csv, methods=["GET"]),
        Route("/api/config", api_config_get, methods=["GET"]),
        Route("/api/config", api_config_post, methods=["POST"]),
        Route("/api/config/test", api_config_test, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets"),
        Mount("/vendor", StaticFiles(directory=str(WEB_DIR / "vendor")), name="vendor"),
    ]
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8501, log_level="info")
