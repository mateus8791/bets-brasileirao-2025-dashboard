# Bets no Brasileirão 2025 — Dashboard

Dashboard interativo sobre a **margem garantida das casas de aposta** (overround) no
Campeonato Brasileiro Série A de 2025, construído em **Streamlit**.

**Disciplina:** ABEX VI — Projeto Integrado III (Ciências da Computação)
**Grupo:** Mateus Conte e Mário Fribel

## O que o painel mostra

- **Indicador principal:** margem média da casa (overround) — em média **6,47%** por jogo.
- Comparação da margem **entre casas de aposta** (de 0,60% na bolsa a 6,47% nas tradicionais).
- **Calibração:** probabilidade implícita das odds × frequência real dos resultados.
- Taxas de vitória do mandante, acerto do favorito e empates.

Filtros por mês e por casa de aposta na barra lateral.

## Dados

Fonte pública: [football-data.co.uk](https://www.football-data.co.uk/brazil.php) — Brasileirão 2025 (380 jogos).
Os dados estão modelados em **esquema estrela** na pasta [`dados/`](dados/):

| Arquivo | Papel |
|---|---|
| `fato_odds_partida.csv` | Tabela fato (uma linha = uma partida por casa de aposta) |
| `dim_tempo.csv` | Dimensão tempo (data, mês, ano) |
| `dim_clube.csv` | Dimensão clube (mandante/visitante) |
| `dim_casa_aposta.csv` | Dimensão casa de aposta |
| `dim_resultado.csv` | Dimensão resultado (mandante/empate/visitante) |

## Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre em `http://localhost:8501`.

## Publicação

Publicado gratuitamente no **Streamlit Community Cloud** a partir deste repositório
(arquivo principal: `app.py`).
