# -*- coding: utf-8 -*-
"""
TigerOver — Plataforma Educacional de Análise de Overround & IA (Brasileirão 2025)
ABEX VI — Projeto Integrado III | Ciência da Computação (UNO Chapecó)
Grupo: Mateus Conte e Mário Fribel

Produto 1: Dashboard Interativo de Indicadores (Visão Geral, Margem por Casa, Odds × Realidade)
Produto 2: TigerOver Agent (Chat multimodal com Visão Claude + Validação pelo Modelo de ML)
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai.claude_client import (
    extrair_odds_com_claude,
    extrair_odds_regex,
    gerar_explicacao_local_fallback,
    gerar_explicacao_tigerover,
    obter_config_claude,
)
from ui.icons import svg_icon

# ---------------------------------------------------------------------
# Caminhos e Paleta TigerOver (Dark + Laranja #F83800)
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dados"
MASCOT_WEBP = ROOT / "assets" / "tigerover_face.webp"
MASCOT_PNG = ROOT / "assets" / "tigerover_face.png"

ORANGE = "#F83800"
ORANGE_LIGHT = "#FF6B35"
AMBER = "#FF9F43"
EMERALD = "#10B981"
SLATE_BAR = "#9CA3AF"
SILVER_BAR = "#E5E7EB"
BG_DARK = "#0D0E12"
SIDEBAR_BG = "#14171E"
CARD_BG = "#16181F"
CARD_BORDER = "#262936"
TEXT_MAIN = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
GRAY_BAR = "#4B5563"

MESES = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
}

st.set_page_config(
    page_title="TigerOver — Análise de Overround & IA",
    page_icon=str(MASCOT_PNG) if MASCOT_PNG.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _carregar_mascote_b64() -> tuple[str, str]:
    if MASCOT_WEBP.exists():
        return base64.b64encode(MASCOT_WEBP.read_bytes()).decode("utf-8"), "image/webp"
    if MASCOT_PNG.exists():
        return base64.b64encode(MASCOT_PNG.read_bytes()).decode("utf-8"), "image/png"
    return "", "image/png"


MASCOT_B64, MASCOT_MIME = _carregar_mascote_b64()

# ---------------------------------------------------------------------
# CSS Dark + Laranja (sem fontes remotas bloqueantes, ícone sem borda)
# ---------------------------------------------------------------------
st.markdown(
    f"""
<style>
html, body, [class*="css"] {{
    font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}}
.stApp {{
    background: radial-gradient(circle at top right, rgba(248, 56, 0, 0.12), transparent 36%),
                radial-gradient(circle at bottom left, rgba(248, 56, 0, 0.07), transparent 32%),
                {BG_DARK};
    color: {TEXT_MAIN};
}}
.block-container {{
    padding-top: 1.15rem;
    padding-bottom: 2rem;
}}
section[data-testid="stSidebar"] {{
    background: {SIDEBAR_BG};
    border-right: 1px solid {CARD_BORDER};
}}
/* Containers nativos com borda estilizados como cards escuros */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER} !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.26);
}}
/* Navegação limpa na sidebar */
section[data-testid="stSidebar"] .stRadio > div {{
    gap: 6px;
}}
section[data-testid="stSidebar"] .stRadio label {{
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 8px 12px;
    transition: background 0.15s ease;
}}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {{
    background: linear-gradient(90deg, {ORANGE} 0%, #DF3200 100%);
    box-shadow: 0 4px 14px rgba(248, 56, 0, 0.35);
}}
/* Rosto do mascote na sidebar: sem caixa e sem borda lateral */
.tiger-brand-clean {{
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 4px 0 12px 0;
    margin-bottom: 10px;
    background: transparent;
    border: none;
}}
.tiger-brand-clean img {{
    width: 104px;
    height: 104px;
    object-fit: contain;
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    border-radius: 50%;
}}
.tiger-brand-title {{
    font-size: 1.42rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin-top: 4px;
    line-height: 1.1;
}}
.tiger-brand-sub {{
    font-size: 0.74rem;
    color: {AMBER};
    font-weight: 600;
    margin-top: 3px;
}}
.topbar-status {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 10px 16px;
    margin-bottom: 14px;
}}
.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.80rem;
    color: {TEXT_MUTED};
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid {CARD_BORDER};
    border-radius: 999px;
    padding: 5px 12px;
}}
.dot-green {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {EMERALD};
    box-shadow: 0 0 8px {EMERALD};
    display: inline-block;
}}
.tiger-header {{
    border-left: 5px solid {ORANGE};
    padding-left: 14px;
    margin-bottom: 14px;
}}
.tiger-header h1 {{
    margin: 0;
    font-size: 1.75rem;
    font-weight: 800;
    color: #FFFFFF;
}}
.tiger-header p {{
    margin: 4px 0 0 0;
    color: {TEXT_MUTED};
    font-size: 0.90rem;
}}
.kpi-top {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.kpi-icon {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: radial-gradient(circle at 30% 30%, #FF6B35, {ORANGE});
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 16px rgba(248, 56, 0, 0.38);
    flex-shrink: 0;
}}
.kpi-label {{
    font-size: 0.78rem;
    color: {TEXT_MUTED};
    font-weight: 600;
}}
.kpi-value {{
    font-size: 1.80rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    margin-top: 2px;
}}
.kpi-sub {{
    font-size: 0.76rem;
    color: {EMERALD};
    font-weight: 600;
    margin-top: 6px;
}}
.kpi-sub.warn {{
    color: {AMBER};
}}
.panel-title {{
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.resp-box {{
    background: rgba(248, 56, 0, 0.10);
    border: 1px solid rgba(248, 56, 0, 0.35);
    border-radius: 12px;
    padding: 12px;
    margin-top: 16px;
}}
.resp-title {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 800;
    font-size: 0.75rem;
    color: {AMBER};
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}}
.resp-text {{
    font-size: 0.75rem;
    color: {TEXT_MAIN};
    line-height: 1.4;
}}
.agent-greeting {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 8px 4px 12px 4px;
    border-bottom: 1px solid {CARD_BORDER};
    margin-bottom: 12px;
}}
.agent-greeting img {{
    width: 56px;
    height: 56px;
    border-radius: 50%;
    border: none !important;
    box-shadow: none !important;
    object-fit: contain;
}}
.file-pill-card {{
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid {CARD_BORDER};
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 8px;
}}
.file-pill-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #FFFFFF;
}}
.file-badge {{
    font-size: 0.70rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(248, 56, 0, 0.18);
    color: {AMBER};
    border: 1px solid rgba(248, 56, 0, 0.35);
}}
.file-badge.done {{
    background: rgba(16, 185, 129, 0.16);
    color: {EMERALD};
    border-color: rgba(16, 185, 129, 0.35);
}}
.disclaimer-inline {{
    display: flex;
    align-items: center;
    gap: 10px;
    background: rgba(248, 56, 0, 0.09);
    border-left: 4px solid {ORANGE};
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 0.82rem;
    color: #FDE68A;
    margin-bottom: 12px;
}}
.thinking-box {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: rgba(248, 56, 0, 0.10);
    border: 1px solid rgba(248, 56, 0, 0.30);
    border-radius: 12px;
    padding: 8px 14px;
    font-size: 0.84rem;
    font-weight: 600;
    color: #FFFFFF;
    margin-bottom: 8px;
}}
.typing-dots {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
}}
.typing-dots span {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {ORANGE};
    display: inline-block;
    animation: tigerBounce 1.2s infinite ease-in-out both;
}}
.typing-dots span:nth-child(1) {{ animation-delay: -0.24s; }}
.typing-dots span:nth-child(2) {{ animation-delay: -0.12s; }}
.typing-dots span:nth-child(3) {{ animation-delay: 0s; }}
@keyframes tigerBounce {{
    0%, 80%, 100% {{ transform: scale(0.45); opacity: 0.45; }}
    40% {{ transform: scale(1.0); opacity: 1.0; }}
}}
.model-tag-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
    margin-bottom: 6px;
}}
.model-tag {{
    font-size: 0.73rem;
    color: {TEXT_MUTED};
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid {CARD_BORDER};
    border-radius: 999px;
    padding: 3px 10px;
}}
.model-tag b {{
    color: {AMBER};
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Carregamento em cache dos CSVs do esquema estrela
# ---------------------------------------------------------------------
@st.cache_data
def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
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


fato, dcasa = carregar_dados()


def _plotly_layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MAIN, size=12, family="Segoe UI, system-ui, sans-serif"),
        margin=dict(l=10, r=20, t=14, b=10),
        hoverlabel=dict(
            bgcolor="#1F2430",
            bordercolor=ORANGE,
            font=dict(color="#FFFFFF", size=12),
        ),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    )
    return fig


def _render_kpi_card(
    icon_name: str,
    label: str,
    value: str,
    sub: str,
    xs: list[str],
    ys: list[float],
    unit: str = "%",
    warn: bool = False,
) -> None:
    """Card KPI responsivo com ícone SVG e mini gráfico Plotly interativo (hover com valor)."""
    cor = AMBER if warn else ORANGE
    fill = "rgba(255, 159, 67, 0.15)" if warn else "rgba(248, 56, 0, 0.16)"
    sub_cls = "kpi-sub warn" if warn else "kpi-sub"

    with st.container(border=True):
        c_left, c_spark = st.columns([1.45, 1.0])
        with c_left:
            st.markdown(
                f"""
                <div class='kpi-top'>
                    <div class='kpi-icon'>{svg_icon(icon_name, 20, '#FFFFFF')}</div>
                    <div>
                        <div class='kpi-label'>{label}</div>
                        <div class='kpi-value'>{value}</div>
                    </div>
                </div>
                <div class='{sub_cls}'>{sub}</div>
                """,
                unsafe_allow_html=True,
            )
        with c_spark:
            fig_s = go.Figure(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    line=dict(color=cor, width=2.5, shape="spline"),
                    marker=dict(size=5, color=cor),
                    fill="tozeroy",
                    fillcolor=fill,
                    hovertemplate=f"<b>%{{x}}</b>: %{{y:.2f}}{unit}<extra></extra>",
                )
            )
            fig_s.update_layout(
                height=78,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=2, r=2, t=6, b=2),
                showlegend=False,
                hoverlabel=dict(bgcolor="#1F2430", bordercolor=cor, font_color="#FFFFFF"),
                xaxis=dict(visible=False, showgrid=False),
                yaxis=dict(visible=False, showgrid=False),
            )
            st.plotly_chart(
                fig_s,
                width="stretch",
                config={"displayModeBar": False},
                key=f"spark_{label}",
            )


# ---------------------------------------------------------------------
# Sidebar: Rosto do TigerOver (sem borda) + Navegação + Filtros
# ---------------------------------------------------------------------
with st.sidebar:
    if MASCOT_B64:
        st.markdown(
            f"""
            <div class='tiger-brand-clean'>
                <img src='data:{MASCOT_MIME};base64,{MASCOT_B64}' alt='TigerOver'/>
                <div class='tiger-brand-title'>TigerOver</div>
                <div class='tiger-brand-sub'>ABEX VI • Brasileirão 2025</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("### TigerOver")

    paginas = {
        "Visão Geral": "visao",
        "Margem por Casa": "margem",
        "Odds × Realidade": "odds",
        "TigerOver Agent (IA)": "ia",
    }
    qp = st.query_params.get("page", "visao")
    idx_inicial = list(paginas.values()).index(qp) if qp in paginas.values() else 0
    escolha = st.radio(
        "Navegação",
        list(paginas.keys()),
        index=idx_inicial,
        label_visibility="collapsed",
    )
    st.query_params["page"] = paginas[escolha]

    st.markdown("---")
    meses_disp = sorted(fato["mes"].dropna().unique().astype(int))
    sel_meses = st.multiselect(
        "Mês (Brasileirão 2025)",
        meses_disp,
        default=meses_disp,
        format_func=lambda m: MESES.get(m, str(m)),
    )
    if not sel_meses:
        sel_meses = meses_disp

    casas_disp = list(dcasa["nome_casa"])
    sel_casas = st.multiselect(
        "Casas de aposta",
        casas_disp,
        default=casas_disp,
    )
    if not sel_casas:
        sel_casas = casas_disp

    st.markdown(
        f"""
        <div class='resp-box'>
            <div class='resp-title'>{svg_icon('shield', 14, AMBER)} JOGUE COM RESPONSABILIDADE</div>
            <div class='resp-text'>
                Plataforma acadêmica (UNO Chapecó). Nenhuma análise é recomendação de aposta:
                o overround torna o jogo matematicamente <b>-EV</b> no longo prazo.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Desenvolvido por Mateus Conte")

# Base filtrada para Produto 1
F = fato[fato["mes"].isin(sel_meses)].copy()
jogos = F[F["nome_casa"] == "Média do mercado"].copy()
if jogos.empty:
    jogos = F.drop_duplicates(subset=["id_tempo", "id_mandante", "id_visitante"]).copy()

ov_media = float(F[F["nome_casa"] == "Média do mercado"]["overround"].mean()) if not F.empty else 0.0
taxa_mand = float((jogos["sigla"] == "H").mean()) if not jogos.empty else 0.0
taxa_emp = float((jogos["sigla"] == "D").mean()) if not jogos.empty else 0.0
fav = (
    jogos[["odd_casa", "odd_empate", "odd_fora"]]
    .idxmin(axis=1)
    .map({"odd_casa": "H", "odd_empate": "D", "odd_fora": "A"})
)
taxa_fav = float((fav.values == jogos["sigla"].values).mean()) if not jogos.empty else 0.0

mensal_ov = F[F["nome_casa"] == "Média do mercado"].groupby("mes")["overround"].mean().sort_index()
mensal_mand = jogos.groupby("mes")["sigla"].apply(lambda s: (s == "H").mean() * 100).sort_index()
mensal_fav = (
    jogos.assign(acertou=(fav.values == jogos["sigla"].values))
    .groupby("mes")["acertou"]
    .mean()
    .mul(100)
    .sort_index()
)


# =====================================================================
# PRODUTO 1 — PÁGINA 1: VISÃO GERAL
# =====================================================================
if escolha == "Visão Geral":
    mes_ini = MESES.get(min(sel_meses), str(min(sel_meses)))
    mes_fim = MESES.get(max(sel_meses), str(max(sel_meses)))
    st.markdown(
        f"""
        <div class='topbar-status'>
            <div style='display:flex; gap:10px; flex-wrap:wrap; align-items:center;'>
                <span class='status-pill'>{svg_icon('calendar', 14, AMBER)} {mes_ini}/2025 – {mes_fim}/2025</span>
                <span class='status-pill'>{svg_icon('building', 14, AMBER)} {len(sel_casas)} Casas selecionadas</span>
                <span class='status-pill'>{svg_icon('activity', 14, AMBER)} {len(jogos)} Partidas analisadas</span>
            </div>
            <div class='status-pill'>
                <span class='dot-green'></span>
                <span><b>TigerOver</b> • Série A 2025</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        _render_kpi_card(
            "percent",
            "Margem Média (Overround)",
            f"{ov_media:.2f}%",
            "Retenção garantida pela casa",
            [MESES.get(int(m), str(m)) for m in mensal_ov.index],
            [float(v) for v in mensal_ov.values],
            warn=True,
        )
    with c2:
        _render_kpi_card(
            "trending-up",
            "Vitória do Mandante",
            f"{taxa_mand*100:.1f}%",
            f"{int((jogos['sigla']=='H').sum())} vitórias em {len(jogos)} jogos",
            [MESES.get(int(m), str(m)) for m in mensal_mand.index],
            [float(v) for v in mensal_mand.values],
        )
    with c3:
        _render_kpi_card(
            "trophy",
            "Acerto do Favorito",
            f"{taxa_fav*100:.1f}%",
            f"Empates no recorte: {taxa_emp*100:.1f}%",
            [MESES.get(int(m), str(m)) for m in mensal_fav.index],
            [float(v) for v in mensal_fav.values],
        )

    col_l, col_r = st.columns([1.42, 1.0])
    with col_l:
        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('trending-up', 17, ORANGE)} Evolução Mensal do Overround</div>",
                unsafe_allow_html=True,
            )
            mensal_casas = (
                F[F["nome_casa"].isin(["Média do mercado", "Pinnacle", "Betfair Exchange"])]
                .groupby(["mes", "nome_casa"])["overround"]
                .mean()
                .reset_index()
            )
            fig_ev = go.Figure()
            for nome_casa, cor, fill in [
                ("Média do mercado", ORANGE, "rgba(248,56,0,0.20)"),
                ("Pinnacle", AMBER, "rgba(255,159,67,0.08)"),
                ("Betfair Exchange", EMERALD, "rgba(16,185,129,0.08)"),
            ]:
                sub = mensal_casas[mensal_casas["nome_casa"] == nome_casa].sort_values("mes")
                if not sub.empty:
                    xs = [MESES.get(int(m), m) for m in sub["mes"]]
                    ys = list(sub["overround"])
                    fig_ev.add_trace(
                        go.Scatter(
                            x=xs,
                            y=ys,
                            mode="lines+markers",
                            name=nome_casa,
                            line=dict(color=cor, width=3, shape="spline"),
                            marker=dict(size=7, color=cor),
                            fill="tozeroy",
                            fillcolor=fill,
                            hovertemplate=f"<b>{nome_casa}</b><br>Mês: %{{x}}<br>Overround: %{{y:.2f}}%<extra></extra>",
                        )
                    )
            _plotly_layout(fig_ev, height=285)
            fig_ev.update_layout(
                hovermode="x unified",
                legend=dict(orientation="h", y=1.14, bgcolor="rgba(0,0,0,0)"),
                yaxis_title="Overround (%)",
            )
            st.plotly_chart(fig_ev, width="stretch", config={"displayModeBar": False})

    with col_r:
        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('bar-chart', 17, ORANGE)} Margem Média por Casa de Aposta</div>",
                unsafe_allow_html=True,
            )
            d_casa = (
                F[F["nome_casa"].isin(sel_casas)]
                .groupby("nome_casa")["overround"]
                .agg(mean="mean", min="min", max="max", count="count")
                .sort_values("mean", ascending=True)
            )
            cores = [
                EMERALD if "Betfair" in n else (ORANGE if "Média" in n else GRAY_BAR)
                for n in d_casa.index
            ]
            fig_bar = go.Figure(
                go.Bar(
                    x=d_casa["mean"],
                    y=d_casa.index,
                    orientation="h",
                    marker=dict(color=cores, cornerradius=6),
                    text=[f"{v:.2f}%" for v in d_casa["mean"]],
                    textposition="outside",
                    customdata=d_casa[["min", "max", "count"]].values,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Margem média: <b>%{x:.2f}%</b><br>"
                        "Mínima: %{customdata[0]:.2f}% | Máxima: %{customdata[1]:.2f}%<br>"
                        "Registros: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
            _plotly_layout(fig_bar, height=285)
            fig_bar.update_layout(
                xaxis_title="Overround (%)",
                xaxis=dict(range=[0, float(d_casa["mean"].max()) * 1.24 if len(d_casa) else 10]),
            )
            st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

    col_b1, col_b2 = st.columns([1.0, 1.42])
    with col_b1:
        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('pie-chart', 17, ORANGE)} Distribuição dos Resultados</div>",
                unsafe_allow_html=True,
            )
            dist = jogos["sigla"].value_counts().reindex(["H", "D", "A"]).fillna(0)
            fig_donut = go.Figure(
                go.Pie(
                    labels=["Mandante", "Empate", "Visitante"],
                    values=dist.values,
                    hole=0.68,
                    marker=dict(colors=[ORANGE, AMBER, GRAY_BAR], line=dict(color=CARD_BG, width=3)),
                    textinfo="percent",
                    textfont=dict(color="#FFFFFF", size=12),
                    hovertemplate="<b>%{label}</b><br>Jogos: %{value}<br>Participação: %{percent}<extra></extra>",
                )
            )
            _plotly_layout(fig_donut, height=265)
            fig_donut.update_layout(
                annotations=[
                    dict(
                        text=f"<b>{taxa_mand*100:.1f}%</b><br><span style='font-size:11px;color:{TEXT_MUTED};'>Mandante</span>",
                        x=0.5,
                        y=0.5,
                        font=dict(size=19, color="#FFFFFF"),
                        showarrow=False,
                    )
                ],
                legend=dict(orientation="v", y=0.5, x=1.02, bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=8, r=8, t=8, b=8),
            )
            st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

    with col_b2:
        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('target', 17, ORANGE)} Top 5 Partidas com Maior Overround</div>",
                unsafe_allow_html=True,
            )
            top5 = jogos.sort_values("overround", ascending=False).head(5).iloc[::-1]
            labels_top = [f"{r['mandante']} × {r['visitante']}" for _, r in top5.iterrows()]
            custom_top = [
                [
                    r["data"],
                    f"{int(r['gols_mandante'])}–{int(r['gols_visitante'])}",
                    f"{r['odd_casa']:.2f} / {r['odd_empate']:.2f} / {r['odd_fora']:.2f}",
                ]
                for _, r in top5.iterrows()
            ]
            fig_top = go.Figure(
                go.Bar(
                    x=top5["overround"],
                    y=labels_top,
                    orientation="h",
                    marker=dict(color=ORANGE, cornerradius=6),
                    text=[f"{v:.2f}%" for v in top5["overround"]],
                    textposition="outside",
                    customdata=custom_top,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Data: %{customdata[0]} | Placar: %{customdata[1]}<br>"
                        "Odds (C / E / F): %{customdata[2]}<br>"
                        "Overround: <b>%{x:.2f}%</b><extra></extra>"
                    ),
                )
            )
            _plotly_layout(fig_top, height=265)
            fig_top.update_layout(
                xaxis_title="Overround (%)",
                xaxis=dict(range=[0, float(top5["overround"].max()) * 1.22 if len(top5) else 10]),
            )
            st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})


# =====================================================================
# PRODUTO 1 — PÁGINA 2: MARGEM POR CASA
# =====================================================================
elif escolha == "Margem por Casa":
    st.markdown(
        """
        <div class='tiger-header'>
            <h1>Margem por Casa de Aposta</h1>
            <p>Passe o cursor sobre cada barra para inspecionar mínima, máxima e volume de partidas</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    d = (
        F[F["nome_casa"].isin(sel_casas)]
        .groupby("nome_casa")["overround"]
        .agg(["mean", "min", "max", "count"])
        .sort_values("mean")
    )
    cores = [
        EMERALD if "Betfair" in n else (ORANGE if "Média" in n else GRAY_BAR)
        for n in d.index
    ]
    with st.container(border=True):
        fig = go.Figure(
            go.Bar(
                x=d.index,
                y=d["mean"],
                marker=dict(color=cores, cornerradius=6),
                text=[f"{v:.2f}%" for v in d["mean"]],
                textposition="outside",
                customdata=d[["min", "max", "count"]].values,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Margem média: <b>%{y:.2f}%</b><br>"
                    "Mínima: %{customdata[0]:.2f}% | Máxima: %{customdata[1]:.2f}%<br>"
                    "Partidas: %{customdata[2]}<extra></extra>"
                ),
            )
        )
        _plotly_layout(fig, height=380)
        fig.update_layout(
            yaxis_title="Margem média (%)",
            yaxis=dict(range=[0, float(d["mean"].max()) * 1.22 if len(d) else 10]),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown(
            f"<div class='panel-title'>{svg_icon('building', 17, ORANGE)} Detalhamento por Casa de Aposta</div>",
            unsafe_allow_html=True,
        )
        tab = d.reset_index().rename(
            columns={
                "nome_casa": "Casa",
                "mean": "Margem média (%)",
                "min": "Mínima (%)",
                "max": "Máxima (%)",
                "count": "Nº de registros",
            }
        )
        for col in ("Margem média (%)", "Mínima (%)", "Máxima (%)"):
            tab[col] = tab[col].round(2)
        st.dataframe(tab, width="stretch", hide_index=True)

    st.info(
        "A margem cai de ~6,47% (média do mercado tradicional) para ~0,60% na bolsa de apostas (Betfair Exchange). "
        "Isso comprova que a margem é uma escolha de precificação da operadora, não uma regra do jogo."
    )


# =====================================================================
# PRODUTO 1 — PÁGINA 3: ODDS × REALIDADE
# =====================================================================
elif escolha == "Odds × Realidade":
    st.markdown(
        """
        <div class='tiger-header'>
            <h1>Odds × Realidade (Calibração)</h1>
            <p>Comparação interativa entre a probabilidade implícita nas odds e a frequência real em campo</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob = [
        jogos["prob_casa"].mean() * 100,
        jogos["prob_empate"].mean() * 100,
        jogos["prob_fora"].mean() * 100,
    ]
    real = [
        (jogos["sigla"] == "H").mean() * 100,
        (jogos["sigla"] == "D").mean() * 100,
        (jogos["sigla"] == "A").mean() * 100,
    ]
    cat = ["Mandante", "Empate", "Visitante"]

    with st.container(border=True):
        fig = go.Figure()
        fig.add_bar(
            x=cat,
            y=prob,
            name="Prob. implícita das odds (com margem)",
            marker=dict(color=ORANGE, cornerradius=6),
            text=[f"{v:.1f}%" for v in prob],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Prob. implícita: <b>%{y:.2f}%</b><extra></extra>",
        )
        fig.add_bar(
            x=cat,
            y=real,
            name="Frequência real observada",
            marker=dict(color=AMBER, cornerradius=6),
            text=[f"{v:.1f}%" for v in real],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Frequência real: <b>%{y:.2f}%</b><extra></extra>",
        )
        _plotly_layout(fig, height=390)
        fig.update_layout(
            barmode="group",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
            yaxis_title="Percentual (%)",
            yaxis=dict(range=[0, max(prob + real) * 1.22]),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    c1, c2, c3 = st.columns(3)
    with c1:
        _render_kpi_card(
            "percent",
            "Prob. Implícita (Mandante)",
            f"{prob[0]:.1f}%",
            "Média das odds 2025",
            [MESES.get(int(m), str(m)) for m in mensal_mand.index],
            [float(v) for v in mensal_mand.values],
            warn=True,
        )
    with c2:
        _render_kpi_card(
            "activity",
            "Vitória Real (Mandante)",
            f"{real[0]:.1f}%",
            "Frequência observada em campo",
            [MESES.get(int(m), str(m)) for m in mensal_mand.index],
            [float(v) for v in mensal_mand.values],
        )
    with c3:
        _render_kpi_card(
            "trophy",
            "Acerto do Favorito",
            f"{taxa_fav*100:.1f}%",
            "Menor odd entre os 3 desfechos",
            [MESES.get(int(m), str(m)) for m in mensal_fav.index],
            [float(v) for v in mensal_fav.values],
        )

    st.info(
        "A probabilidade implícita (~49,1%) acompanha muito de perto a frequência real (~50,3%): "
        "a casa não precisa errar a previsão. É a margem distribuída nos três desfechos que garante o lucro."
    )


# =====================================================================
# PRODUTO 2 — TIGEROVER AGENT (ESTILO WORKSPACE DE AGENTE 2 COLUNAS)
# =====================================================================
else:
    if "mensagens_tiger" not in st.session_state:
        st.session_state.mensagens_tiger = []
    if "arquivos_analise" not in st.session_state:
        st.session_state.arquivos_analise = []
    if "historico_analises" not in st.session_state:
        st.session_state.historico_analises = []

    cfg_key, _, cfg_model, cfg_ws = obter_config_claude()

    st.markdown(
        f"""
        <div class='disclaimer-inline'>
            {svg_icon('alert', 16, AMBER)}
            <span>
                <b>Aviso Acadêmico (ABEX VI — UNO Chapecó):</b> Análise estritamente educacional sobre overround e calibração.
                O TigerOver <b>nunca recomenda apostas</b>; apostar possui valor esperado negativo (<b>-EV</b>) no longo prazo.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_hist, col_chat = st.columns([0.95, 2.05], gap="medium")

    # -----------------------------------------------------------------
    # COLUNA ESQUERDA: Arquivos em Análise + Histórico (Chat Results)
    # -----------------------------------------------------------------
    with col_hist:
        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('file-image', 17, ORANGE)} Arquivos em Análise</div>",
                unsafe_allow_html=True,
            )
            if not st.session_state.arquivos_analise:
                st.caption("Anexe uma foto/print das odds diretamente na barra de conversa ao lado para vê-la listada aqui durante o processamento.")
            else:
                for arq in reversed(st.session_state.arquivos_analise[-4:]):
                    badge_cls = "file-badge done" if arq["status"] == "Analisado" else "file-badge"
                    st.markdown(
                        f"""
                        <div class='file-pill-card'>
                            <div class='file-pill-head'>
                                <span>{svg_icon('file-image', 14, AMBER)} {arq['nome']}</span>
                                <span class='{badge_cls}'>{arq['status']}</span>
                            </div>
                            <div style='font-size:0.74rem; color:{TEXT_MUTED}; margin-top:4px;'>
                                {arq['tipo']} • {arq['tamanho_kb']:.1f} KB • {arq['resumo']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if arq.get("bytes"):
                        st.image(arq["bytes"], width="stretch")

        with st.container(border=True):
            st.markdown(
                f"<div class='panel-title'>{svg_icon('cpu', 17, ORANGE)} Histórico de Validações</div>",
                unsafe_allow_html=True,
            )
            if not st.session_state.historico_analises:
                st.caption("As partidas validadas pelo modelo de ML aparecerão aqui para consulta rápida.")
            else:
                for item in reversed(st.session_state.historico_analises[-5:]):
                    st.markdown(
                        f"""
                        <div class='file-pill-card'>
                            <div class='file-pill-head'>
                                <span>{item['partida']}</span>
                                <span class='file-badge done'>{item['overround']:.2f}%</span>
                            </div>
                            <div style='font-size:0.74rem; color:{TEXT_MUTED}; margin-top:4px;'>
                                Odds: {item['odds']} • -EV: {item['ev']:.2f}% • Saldo ML: {item['saldo']:+.2f}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # -----------------------------------------------------------------
    # COLUNA DIREITA: Workspace Conversacional do Agente TigerOver
    # -----------------------------------------------------------------
    with col_chat:
        with st.container(border=True):
            h_col1, h_col2 = st.columns([3.2, 1.0])
            with h_col1:
                st.markdown(
                    f"""
                    <div class='agent-greeting'>
                        {"<img src='data:" + MASCOT_MIME + ";base64," + MASCOT_B64 + "' alt='TigerOver'/>" if MASCOT_B64 else ""}
                        <div>
                            <div style='font-size:1.12rem; font-weight:800; color:#FFFFFF;'>
                                TigerOver Agent
                            </div>
                            <div style='font-size:0.84rem; color:{TEXT_MUTED};'>
                                Olá! Envie a foto de uma aposta ou informe as odds para eu validar com o modelo de ML.
                            </div>
                            <div style='font-size:0.73rem; color:{AMBER}; margin-top:3px;'>
                                Modelo IA: <code>{cfg_model}</code> • ML: <code>ml/modelo_tigerover.pkl</code>
                                {"• Chave configurada" if cfg_key else "• Chave não configurada"}
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with h_col2:
                if st.button("Novo Chat", width="stretch"):
                    st.session_state.mensagens_tiger = []
                    st.rerun()

            # Sugestões rápidas estilo cards clicáveis quando o chat está vazio
            prompt_rapido: str | None = None
            if not st.session_state.mensagens_tiger:
                q1, q2 = st.columns(2)
                with q1:
                    if st.button("Testar Favorito (1.58 / 3.66 / 6.75)", width="stretch"):
                        prompt_rapido = "Valide Flamengo x Vasco: Mandante 1.58, Empate 3.66, Visitante 6.75"
                with q2:
                    if st.button("Testar Jogo Equilibrado (2.45 / 3.15 / 2.85)", width="stretch"):
                        prompt_rapido = "Valide Palmeiras x Atlético-MG: Mandante 2.45, Empate 3.15, Visitante 2.85"

            def _plotar_comparativo(extracao: dict, ml_res: dict, idx_key: int) -> None:
                nf = ml_res["numeros_frios"]
                pm = ml_res["prob_modelo"]
                fh = ml_res["freq_historica"]
                cats = ["Mandante", "Empate", "Visitante"]

                fig_cmp = go.Figure()
                fig_cmp.add_bar(
                    x=cats,
                    y=[nf["prob_implicita"][c] for c in cats],
                    name="Prob. Implícita (Casa)",
                    marker=dict(color=ORANGE, cornerradius=6),
                    text=[f"{nf['prob_implicita'][c]:.1f}%" for c in cats],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Prob. implícita: <b>%{y:.2f}%</b><extra></extra>",
                )
                fig_cmp.add_bar(
                    x=cats,
                    y=[pm[c] for c in cats],
                    name="Estimativa Modelo ML",
                    marker=dict(color=AMBER, cornerradius=6),
                    text=[f"{pm[c]:.1f}%" for c in cats],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Modelo ML: <b>%{y:.2f}%</b><extra></extra>",
                )
                fig_cmp.add_bar(
                    x=cats,
                    y=[fh[c] for c in cats],
                    name=f"Histórico 2025 (n={fh['n_jogos_similares']})",
                    marker=dict(color=SILVER_BAR, cornerradius=6),
                    text=[f"{fh[c]:.1f}%" for c in cats],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Freq. histórica: <b>%{y:.2f}%</b><extra></extra>",
                )
                _plotly_layout(fig_cmp, height=320)
                mand = extracao.get("mandante") or "Mandante"
                vis = extracao.get("visitante") or "Visitante"
                fig_cmp.update_layout(
                    barmode="group",
                    hovermode="x unified",
                    title=dict(text=f"Calibração: {mand} × {vis}", font=dict(size=13, color="#FFFFFF")),
                    legend=dict(orientation="h", y=1.15, bgcolor="rgba(0,0,0,0)"),
                    yaxis_title="Probabilidade (%)",
                    yaxis=dict(
                        range=[
                            0,
                            max(
                                max(nf["prob_implicita"].values()),
                                max(pm.values()),
                                max(fh[c] for c in cats),
                            )
                            * 1.25,
                        ]
                    ),
                )
                st.plotly_chart(
                    fig_cmp,
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"cmp_chart_{idx_key}",
                )

            def _renderizar_ml_bloco(extracao: dict, ml_res: dict, idx_key: int) -> None:
                nf = ml_res["numeros_frios"]
                info = ml_res["modelo_info"]
                st.markdown(
                    f"""
                    <div class='model-tag-bar'>
                        <span class='model-tag'><b>IA Visão/Texto:</b> {cfg_model}</span>
                        <span class='model-tag'><b>Modelo ML:</b> {info['modelo_escolhido']} + LogisticRegression (380 jogos 2025)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Margem (Overround)", f"{nf['overround_pct']:.2f}%", delta=f"Soma {nf['soma_prob_pct']:.1f}%", delta_color="inverse")
                m2.metric("Valor Esperado (-EV)", f"{nf['ev_teorico_pct']:.2f}%", delta="Contra o apostador", delta_color="inverse")
                m3.metric("Saldo Previsto (ML)", f"{ml_res['saldo_gols_previsto']:+.2f} gols", delta=f"MAE {info['mae_linear']:.2f} vs {info['mae_referencia']:.2f}")
                m4.metric("Ganho ML vs Ingênuo", f"{info['reducao_mae_pct']:.1f}%", delta="Não bate a margem")
                _plotar_comparativo(extracao, ml_res, idx_key)

            # Histórico conversacional do chat
            avatar_tiger = str(MASCOT_PNG) if MASCOT_PNG.exists() else None
            for idx, msg in enumerate(st.session_state.mensagens_tiger):
                av = avatar_tiger if msg["role"] == "assistant" else None
                with st.chat_message(msg["role"], avatar=av):
                    if msg.get("anexos"):
                        cols_anx = st.columns(min(len(msg["anexos"]), 3))
                        for k, anx in enumerate(msg["anexos"]):
                            with cols_anx[k % 3]:
                                st.image(anx["bytes"], caption=anx["nome"], width=180)
                    st.markdown(msg["content"])
                    if msg.get("ml_resultado") and msg.get("extracao"):
                        _renderizar_ml_bloco(msg["extracao"], msg["ml_resultado"], idx)

            # Barra nativa de chat com anexo direto de imagem/print
            entrada_chat = st.chat_input(
                "Pergunte ao TigerOver ou anexe a foto/print das odds...",
                accept_file="multiple",
                file_type=["png", "jpg", "jpeg", "webp"],
            )

            texto_usuario = ""
            arquivos_enviados = []
            if prompt_rapido:
                texto_usuario = prompt_rapido
            elif entrada_chat is not None:
                if isinstance(entrada_chat, str):
                    texto_usuario = entrada_chat
                else:
                    texto_usuario = (getattr(entrada_chat, "text", None) or entrada_chat.get("text") or "").strip()
                    arquivos_enviados = list(getattr(entrada_chat, "files", None) or entrada_chat.get("files") or [])

            if texto_usuario or arquivos_enviados:
                anexos_msg = []
                for f_up in arquivos_enviados:
                    raw = f_up.getvalue()
                    mime = getattr(f_up, "type", None) or "image/png"
                    anexo_info = {
                        "nome": f_up.name,
                        "tipo": mime,
                        "tamanho_kb": len(raw) / 1024.0,
                        "bytes": raw,
                        "status": "Processando",
                        "resumo": "Enviado para visão computacional",
                    }
                    anexos_msg.append(anexo_info)
                    st.session_state.arquivos_analise.append(anexo_info)

                texto_exibicao = texto_usuario or "Analise a imagem enviada e valide as odds com o modelo de ML."
                st.session_state.mensagens_tiger.append(
                    {
                        "role": "user",
                        "content": texto_exibicao,
                        "anexos": anexos_msg,
                        "ml_resultado": None,
                        "extracao": None,
                    }
                )

                with st.chat_message("user"):
                    if anexos_msg:
                        for anx in anexos_msg:
                            st.image(anx["bytes"], caption=anx["nome"], width=220)
                    st.markdown(texto_exibicao)

                resumo_base = {
                    "overround_medio_tradicional_pct": round(ov_media, 2),
                    "margem_betfair_exchange_pct": 0.60,
                    "vitoria_mandante_pct": round(taxa_mand * 100, 1),
                    "acerto_favorito_pct": round(taxa_fav * 100, 1),
                    "empates_pct": round(taxa_emp * 100, 1),
                    "total_jogos_temporada": int(len(jogos)),
                }

                with st.chat_message("assistant", avatar=avatar_tiger):
                    erro_claude: str | None = None
                    extracao: dict | None = None
                    ml_res: dict | None = None

                    pensando_ph = st.empty()
                    pensando_ph.markdown(
                        f"""
                        <div class='thinking-box'>
                            <span>TigerOver está pensando (IA: <code>{cfg_model}</code> + ML: <code>modelo_tigerover.pkl</code>)</span>
                            <span class='typing-dots'><span></span><span></span><span></span></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.status(
                        f"Processando com {cfg_model} e modelo preditivo ML...",
                        expanded=True,
                    ) as status:
                        if anexos_msg:
                            nomes_arq = ", ".join(a["nome"] for a in anexos_msg)
                            st.write(f"1. **Lendo arquivo(s) anexado(s):** `{nomes_arq}`")
                        else:
                            st.write("1. **Lendo mensagem enviada pelo usuário...**")

                        st.write(f"2. **Conectando ao modelo `{cfg_model}` (Visão / Extração Estruturada)...**")
                        img_bytes = anexos_msg[0]["bytes"] if anexos_msg else None
                        img_mime = anexos_msg[0]["tipo"] if anexos_msg else None

                        try:
                            extracao = extrair_odds_com_claude(
                                texto_usuario=texto_exibicao,
                                image_bytes=img_bytes,
                                image_media_type=img_mime,
                            )
                            st.write("   -> Extração estruturada concluída via Claude.")
                        except Exception as exc:
                            erro_claude = str(exc)
                            st.warning(f"   -> Falha na API Claude: {erro_claude}")
                            st.write("   -> Executando fallback local para identificar odds numéricas no texto...")
                            extracao = extrair_odds_regex(texto_exibicao)

                        if extracao and extracao.get("encontrou_odds") and all(
                            extracao.get(k) for k in ("odd_casa", "odd_empate", "odd_fora")
                        ):
                            mand_n = extracao.get("mandante") or "Mandante"
                            vis_n = extracao.get("visitante") or "Visitante"
                            st.write(
                                f"3. **Entrando em contato com o modelo de ML (`ml/modelo_tigerover.pkl`)** "
                                f"para `{mand_n} × {vis_n}` ({extracao['odd_casa']} / {extracao['odd_empate']} / {extracao['odd_fora']})..."
                            )
                            # Importação sob demanda para manter o carregamento inicial instantâneo
                            from ml.modelo_ml import consultar_modelo_ml

                            ml_res = consultar_modelo_ml(
                                float(extracao["odd_casa"]),
                                float(extracao["odd_empate"]),
                                float(extracao["odd_fora"]),
                            )
                            st.write(
                                f"   -> Modelo `{ml_res['modelo_info']['modelo_escolhido']}` retornou saldo estimado "
                                f"`{ml_res['saldo_gols_previsto']:+.2f}` gols | Overround `{ml_res['numeros_frios']['overround_pct']:.2f}%` "
                                f"| -EV `{ml_res['numeros_frios']['ev_teorico_pct']:.2f}%`."
                            )

                            st.session_state.historico_analises.append(
                                {
                                    "partida": f"{mand_n} × {vis_n}",
                                    "odds": f"{extracao['odd_casa']:.2f} / {extracao['odd_empate']:.2f} / {extracao['odd_fora']:.2f}",
                                    "overround": ml_res["numeros_frios"]["overround_pct"],
                                    "ev": ml_res["numeros_frios"]["ev_teorico_pct"],
                                    "saldo": ml_res["saldo_gols_previsto"],
                                }
                            )
                            for a in anexos_msg:
                                a["status"] = "Analisado"
                                a["resumo"] = f"{mand_n} × {vis_n} (Overround {ml_res['numeros_frios']['overround_pct']:.2f}%)"
                        else:
                            for a in anexos_msg:
                                a["status"] = "Analisado"
                                a["resumo"] = "Sem trinca completa de odds 1X2"
                            st.write("3. **Nenhuma trinca completa de odds 1X2 detectada; seguindo resposta conversacional.**")

                        st.write("4. **Montando resposta conversacional e gráfico interativo...**")
                        if erro_claude is None:
                            try:
                                resposta_texto = gerar_explicacao_tigerover(
                                    texto_usuario=texto_exibicao,
                                    extracao=extracao,
                                    ml_resultado=ml_res,
                                    resumo_base=resumo_base,
                                )
                            except Exception as exc:
                                erro_claude = str(exc)
                                if ml_res and extracao:
                                    resposta_texto = (
                                        f"> **Aviso API Claude:** {erro_claude}\n\n"
                                        + gerar_explicacao_local_fallback(extracao, ml_res)
                                    )
                                else:
                                    resposta_texto = (
                                        f"Não foi possível consultar a API do Claude ({erro_claude}). "
                                        "Para validar com o modelo de ML mesmo offline, informe as 3 odds no chat "
                                        "(ex.: `Flamengo x Palmeiras 1.85 3.40 4.20`)."
                                    )
                        else:
                            if ml_res and extracao:
                                resposta_texto = (
                                    f"> **Aviso API Claude:** {erro_claude}\n\n"
                                    + gerar_explicacao_local_fallback(extracao, ml_res)
                                )
                            else:
                                resposta_texto = (
                                    f"Não foi possível consultar a API do Claude ({erro_claude}).\n\n"
                                    "Para validar com o modelo de ML mesmo sem a API de Visão, informe as 3 odds no texto "
                                    "(ex.: `Flamengo x Palmeiras 1.85 3.40 4.20`)."
                                )

                        status.update(
                            label=f"Concluído com {cfg_model} + modelo_tigerover.pkl",
                            state="complete",
                            expanded=False,
                        )
                    pensando_ph.empty()

                    # Exibe a resposta de forma progressiva (conversacional)
                    def _stream_texto(txt: str):
                        for palavra in txt.split(" "):
                            yield palavra + " "
                            time.sleep(0.012)

                    st.write_stream(_stream_texto(resposta_texto))

                    if ml_res and extracao:
                        _renderizar_ml_bloco(extracao, ml_res, len(st.session_state.mensagens_tiger))

                st.session_state.mensagens_tiger.append(
                    {
                        "role": "assistant",
                        "content": resposta_texto,
                        "anexos": None,
                        "ml_resultado": ml_res,
                        "extracao": extracao,
                    }
                )
                st.rerun()

st.caption("TigerOver • Fonte: football-data.co.uk (Brasileirão Série A 2025, 380 jogos). ABEX VI — UNO Chapecó.")
