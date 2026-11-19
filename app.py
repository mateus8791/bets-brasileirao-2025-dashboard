# -*- coding: utf-8 -*-
"""
Dashboard — Bets no Brasileirão 2025: a margem garantida da casa
ABEX VI | Grupo: Mateus Conte e Mário Fribel
Rodar:  streamlit run app.py
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
DATA = Path(__file__).parent / "dados"

ORANGE = "#F83800"; ORANGED = "#C42D00"; INK = "#1A1A1A"; GRAY = "#8A8A8A"; LIGHT = "#F4F4F4"

st.set_page_config(page_title="Bets no Brasileirão 2025", layout="wide", page_icon="⚽")

# ---------- estilo ----------
st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 2rem;}}
h1,h2,h3 {{color: {INK};}}
[data-testid="stMetricValue"] {{color: {ORANGE}; font-weight: 700;}}
[data-testid="stMetricLabel"] {{color: {INK};}}
.stApp {{background: white;}}
.titulo {{border-left: 8px solid {ORANGE}; padding-left: 14px;}}
</style>
""", unsafe_allow_html=True)

# ---------- dados ----------
@st.cache_data
def carregar():
    fato = pd.read_csv(DATA / "fato_odds_partida.csv")
    dcasa = pd.read_csv(DATA / "dim_casa_aposta.csv")
    dres = pd.read_csv(DATA / "dim_resultado.csv")
    dtempo = pd.read_csv(DATA / "dim_tempo.csv")
    dclube = pd.read_csv(DATA / "dim_clube.csv")
    f = (fato.merge(dcasa, on="id_casa").merge(dres, on="id_resultado")
             .merge(dtempo[["id_tempo", "data", "mes"]], on="id_tempo"))
    f = f.merge(dclube.rename(columns={"id_clube": "id_mandante", "nome_clube": "mandante"}), on="id_mandante")
    f = f.merge(dclube.rename(columns={"id_clube": "id_visitante", "nome_clube": "visitante"}), on="id_visitante")
    return f, dcasa

fato, dcasa = carregar()
MESES = {1:"Jan",2:"Fev",3:"Mar",4:"Abr",5:"Mai",6:"Jun",7:"Jul",8:"Ago",9:"Set",10:"Out",11:"Nov",12:"Dez"}

# ---------- sidebar: filtros + navegação ----------
st.sidebar.markdown("### ⚽ Bets no Brasileirão 2025")
st.sidebar.caption("Grupo: Mateus Conte e Mário Fribel")
paginas = {"Visão geral": "visao", "Margem por casa": "margem", "Odds × realidade": "odds"}
qp = st.query_params.get("page", "visao")
rev = {v: k for k, v in paginas.items()}
idx = list(paginas.values()).index(qp) if qp in paginas.values() else 0
escolha = st.sidebar.radio("Página", list(paginas.keys()), index=idx)
st.query_params["page"] = paginas[escolha]

st.sidebar.markdown("---")
meses_disp = sorted(fato["mes"].dropna().unique().astype(int))
sel_meses = st.sidebar.multiselect("Mês", meses_disp, default=meses_disp,
                                   format_func=lambda m: MESES.get(m, m))
casas_disp = list(dcasa["nome_casa"])
sel_casas = st.sidebar.multiselect("Casas de aposta (comparação)", casas_disp, default=casas_disp)

F = fato[fato["mes"].isin(sel_meses)].copy()
# base por jogo (1 linha por partida) = média do mercado
jogos = F[F["nome_casa"] == "Média do mercado"].copy()

def pct(x): return f"{x*100:.1f}%"

# ---------- indicadores ----------
ov_media = F[F["nome_casa"] == "Média do mercado"]["overround"].mean()
taxa_mand = (jogos["sigla"] == "H").mean()
taxa_emp = (jogos["sigla"] == "D").mean()
fav = jogos[["odd_casa","odd_empate","odd_fora"]].idxmin(axis=1).map({"odd_casa":"H","odd_empate":"D","odd_fora":"A"})
taxa_fav = (fav.values == jogos["sigla"].values).mean()

# =====================================================================
if escolha == "Visão geral":
    st.markdown(f"<h1 class='titulo'>Bets no Brasileirão 2025</h1>", unsafe_allow_html=True)
    st.markdown("#### A margem garantida da casa — painel de indicadores")
    c = st.columns(4)
    c[0].metric("Margem média da casa (overround)", f"{ov_media:.2f}%", help="Indicador principal")
    c[1].metric("Vitória do mandante", pct(taxa_mand))
    c[2].metric("Acerto do favorito", pct(taxa_fav))
    c[3].metric("Empates", pct(taxa_emp))
    st.markdown("---")
    cc = st.columns([1.3, 1])
    with cc[0]:
        st.markdown("##### Margem média por casa de aposta")
        d = (F[F["nome_casa"].isin(sel_casas)].groupby("nome_casa")["overround"].mean()
             .sort_values(ascending=True))
        cores = [ORANGE if "Média" in n else GRAY for n in d.index]
        fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker_color=cores,
                               text=[f"{v:.2f}%" for v in d.values], textposition="outside"))
        fig.update_layout(height=300, margin=dict(l=10,r=30,t=10,b=10), plot_bgcolor="white",
                          xaxis_title="margem (%)", font=dict(size=13),
                          xaxis=dict(range=[0, float(d.values.max())*1.18]))
        st.plotly_chart(fig, use_container_width=True)
    with cc[1]:
        st.markdown("##### Distribuição dos resultados")
        dist = jogos["sigla"].value_counts().reindex(["H","D","A"]).fillna(0)
        nomes = ["Mandante","Empate","Visitante"]
        fig2 = go.Figure(go.Bar(x=nomes, y=dist.values, marker_color=[ORANGE,GRAY,"#C9C9C9"],
                                text=[f"{int(v)}" for v in dist.values], textposition="outside"))
        fig2.update_layout(height=300, margin=dict(l=10,r=10,t=10,b=10), plot_bgcolor="white", font=dict(size=13))
        st.plotly_chart(fig2, use_container_width=True)
    st.info("Leitura: numa casa tradicional, a soma das probabilidades passa de 100%; "
            f"o excedente ({ov_media:.2f}%) é o lucro garantido da casa, ganhe quem ganhar em campo.")

elif escolha == "Margem por casa":
    st.markdown(f"<h1 class='titulo'>Margem por casa de aposta</h1>", unsafe_allow_html=True)
    st.markdown("#### Onde se aposta muda o quanto a casa retém")
    d = (F[F["nome_casa"].isin(sel_casas)].groupby("nome_casa")["overround"]
         .agg(["mean","count"]).sort_values("mean"))
    cores = [ORANGE if "Média" in n else GRAY for n in d.index]
    fig = go.Figure(go.Bar(x=d.index, y=d["mean"], marker_color=cores,
                           text=[f"{v:.2f}%" for v in d["mean"]], textposition="outside"))
    fig.update_layout(height=430, margin=dict(l=10,r=10,t=10,b=10), plot_bgcolor="white",
                      yaxis_title="margem média (%)", font=dict(size=13),
                      yaxis=dict(range=[0, float(d["mean"].max())*1.18]))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("##### Detalhe por casa")
    tab = d.reset_index().rename(columns={"nome_casa":"Casa","mean":"Margem média (%)","count":"Nº de jogos"})
    tab["Margem média (%)"] = tab["Margem média (%)"].round(2)
    st.dataframe(tab, use_container_width=True, hide_index=True)
    st.info("A margem cai de 6,47% (média do mercado tradicional) para 0,60% na bolsa de apostas (Betfair). "
            "A margem é uma escolha de preço da casa, não uma regra do jogo.")

else:  # Odds × realidade
    st.markdown(f"<h1 class='titulo'>Odds × realidade (calibração)</h1>", unsafe_allow_html=True)
    st.markdown("#### As odds erram, ou só embutem a margem?")
    prob = [jogos["prob_casa"].mean()*100, jogos["prob_empate"].mean()*100, jogos["prob_fora"].mean()*100]
    real = [(jogos["sigla"]=="H").mean()*100, (jogos["sigla"]=="D").mean()*100, (jogos["sigla"]=="A").mean()*100]
    cat = ["Mandante","Empate","Visitante"]
    fig = go.Figure()
    fig.add_bar(x=cat, y=prob, name="Prob. implícita (odds)", marker_color=ORANGE,
                text=[f"{v:.1f}%" for v in prob], textposition="outside")
    fig.add_bar(x=cat, y=real, name="Frequência real", marker_color=GRAY,
                text=[f"{v:.1f}%" for v in real], textposition="outside")
    fig.update_layout(barmode="group", height=430, margin=dict(l=10,r=10,t=10,b=10),
                      plot_bgcolor="white", font=dict(size=13), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    c = st.columns(3)
    c[0].metric("Prob. implícita do mandante", pct(jogos["prob_casa"].mean()))
    c[1].metric("Vitória real do mandante", pct(taxa_mand))
    c[2].metric("Acerto do favorito", pct(taxa_fav))
    st.info("A probabilidade implícita (49,1%) é quase igual à frequência real (50,3%): a casa não precisa "
            "errar a previsão. É a margem, distribuída entre os três resultados, que garante o lucro.")

st.caption("Fonte: football-data.co.uk — Brasileirão Série A 2025 (380 jogos). Elaborado pelo grupo.")
