# TigerOver — Análise de Overround & IA (Brasileirão 2025)

Plataforma acadêmica desenvolvida para a disciplina **ABEX VI — Projeto Integrado III (Ciência da Computação, UNO Chapecó)** por **Mateus Conte**.

**Tese central:** as casas de apostas lucram pela **margem embutida nas odds (overround)** — em média **6,47%** por jogo no mercado tradicional, contra **0,60%** na bolsa Betfair Exchange — levando o apostador ao prejuízo matemático no longo prazo (**valor esperado negativo, -EV**), mesmo quando se utiliza Machine Learning.

> **Aviso Acadêmico:** Todo o conteúdo tem caráter estritamente educacional e analítico. A plataforma nunca recomenda apostas.

---

## Estrutura do Projeto

```text
tigerover/
├── server.py                   # Servidor web rápido e responsivo (Starlette + Uvicorn)
├── app.py                      # Versão alternativa em Streamlit
├── requirements.txt            # Dependências Python
├── web/
│   ├── index.html              # Interface responsiva (Dashboard + TigerOver Agent)
│   └── vendor/                 # Plotly.js e RemixIcon locais
├── assets/
│   ├── tigerover_face.webp     # Mascote TigerOver
│   ├── tigerover_face.png
│   ├── logos/                  # Logos PNG das casas de aposta e do Brasileirão Série A
│   └── clubes/                 # Escudos PNG dos 20 clubes da Série A 2025
├── ai/
│   ├── __init__.py
│   └── claude_client.py        # Cliente Claude API (Visão + explicação educacional)
├── ml/
│   ├── __init__.py
│   ├── treinar_modelo.py       # Treinamento do modelo (oficina_ML_grupo.ipynb)
│   ├── modelo_ml.py            # Inferência ML + cálculo de overround, retenção por R$ 100 e -EV
│   └── modelo_tigerover.pkl    # Artefato treinado (LinearRegression + LogisticRegression)
├── dados/
│   ├── BRA.csv                 # Base bruta (football-data.co.uk) usada no treino de ML
│   ├── fato_odds_partida.csv   # Tabela fato do esquema estrela (1.678 linhas)
│   ├── dim_casa_aposta.csv
│   ├── dim_clube.csv
│   ├── dim_resultado.csv
│   └── dim_tempo.csv
└── .streamlit/
    ├── config.toml             # Tema escuro + laranja #F83800
    └── secrets.toml            # Credenciais locais (protegido pelo .gitignore)
```

---

## Como rodar localmente

1. Instale as dependências:

```bash
pip install -r requirements.txt
```

2. (Opcional) Re-treine o modelo de Machine Learning a partir de `dados/BRA.csv`:

```bash
python -m ml.treinar_modelo
```

3. Configure sua chave da API do Claude em `.streamlit/secrets.toml` (ou via variáveis de ambiente `ANTHROPIC_API_KEY` e `ANTHROPIC_WORKSPACE_ID` se sua chave tiver prefixo `sk-ant-usr-`):

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
ANTHROPIC_WORKSPACE_ID = "wrkspc_..."
ANTHROPIC_MODEL = "claude-haiku-5-5"
```

4. Execute a plataforma web responsiva:

```bash
python server.py
```

Acesse em `http://127.0.0.1:8501`. *(Também é possível executar a versão alternativa em Streamlit via `streamlit run app.py`.)*
