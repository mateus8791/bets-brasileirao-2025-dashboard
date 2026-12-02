# -*- coding: utf-8 -*-
"""
Cliente da API da Anthropic (Claude com Visão) para a plataforma TigerOver.

Responsável por:
1. Extrair de forma estruturada times e odds (1X2: Mandante, Empate, Visitante)
   a partir de imagens (prints de apostas/odds) e/ou mensagens em texto.
2. Gerar a explicação conversacional e estritamente educacional sobre os números
   calculados pelo módulo de Machine Learning (overround, probabilidade implícita,
   calibração e valor esperado negativo -EV).
"""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

from anthropic import Anthropic, AuthenticationError, APIConnectionError, APIStatusError


DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT_TIGEROVER = """Você é o mascote e assistente analítico da plataforma educacional **TigerOver** (projeto acadêmico ABEX VI — Ciência da Computação, UNO Chapecó).

Sua tese central é: as casas de apostas lucram pela MARGEM embutida nas odds (o overround — em média 6,47% por jogo no mercado tradicional do Brasileirão 2025, contra 0,60% na bolsa Betfair Exchange), e NÃO por prever melhor os resultados.

REGRAS OBRIGATÓRIAS DE CONDUTA:
1. NUNCA dê palpite de aposta, NUNCA diga "aposte nisso", "vale a pena apostar", "vai ganhar" ou "boa entrada".
2. Sempre deixe claro que apostar é matematicamente -EV (valor esperado negativo) no longo prazo por causa da margem da casa, e que nem mesmo o modelo de Machine Learning bate a margem.
3. Use tom descritivo, claro, honesto e acessível em português brasileiro, explicando os números frios recebidos do modelo de ML.
4. Quando analisar um jogo específico, cite explicitamente: a margem (overround) embutida, as probabilidades implícitas vs. estimativa do modelo/frequência histórica, e a conclusão matemática.
5. Se faltar algum dado obrigatório para calcular (ex.: faltou a odd do empate, do mandante ou do visitante, ou a imagem não estava legível), peça educadamente ao usuário exatamente o que falta para você continuar a análise.
6. Se `partida_verificada_base` estiver presente no contexto, use os dados reais verificados da base do Brasileirão 2025 (placar real, data e odds da base). Nunca invente odds ou estatísticas fora do contexto."""


def obter_config_claude() -> tuple[str, str | None, str, str | None]:
    """Obtém chave, base_url opcional, modelo e workspace_id opcional."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip() or None
    model = os.environ.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip() or None

    if not api_key or not workspace_id:
        try:
            import tomllib
            from pathlib import Path

            sec_path = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"
            if sec_path.exists():
                sec = tomllib.loads(sec_path.read_text(encoding="utf-8"))
                api_key = api_key or str(sec.get("ANTHROPIC_API_KEY", "")).strip()
                base_url = base_url or (str(sec.get("ANTHROPIC_BASE_URL", "")).strip() or None)
                model = str(sec.get("ANTHROPIC_MODEL", model)).strip() or DEFAULT_MODEL
                workspace_id = workspace_id or (str(sec.get("ANTHROPIC_WORKSPACE_ID", "")).strip() or None)
        except Exception:
            pass

    return api_key, base_url, model, workspace_id


def _criar_cliente(
    api_key: str,
    base_url: str | None = None,
    workspace_id: str | None = None,
) -> Anthropic:
    headers = {"anthropic-workspace-id": workspace_id} if workspace_id else None
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    if headers:
        kwargs["default_headers"] = headers
    return Anthropic(**kwargs)


def _limpar_json_texto(texto: str) -> dict[str, Any]:
    """Extrai objeto JSON mesmo que venha envolvido em bloco markdown ```json ... ```."""
    match = re.search(r"\{[\s\S]*\}", texto)
    if not match:
        raise ValueError("Resposta da IA não continha JSON válido.")
    return json.loads(match.group(0))


def extrair_odds_regex(texto: str) -> dict[str, Any]:
    """Fallback local simples para extrair 3 odds numéricas de texto (ex: 1.85 / 3.40 / 4.20)."""
    numeros = re.findall(r"\b([1-9]\d?(?:[.,]\d{1,2}))\b", texto or "")
    odds = []
    for n in numeros:
        val = float(n.replace(",", "."))
        if 1.01 <= val <= 50.0:
            odds.append(val)
    if len(odds) >= 3:
        return {
            "encontrou_odds": True,
            "mandante": "Mandante (texto)",
            "visitante": "Visitante (texto)",
            "casa_aposta": "Informada pelo usuário",
            "odd_casa": odds[0],
            "odd_empate": odds[1],
            "odd_fora": odds[2],
            "observacao_extracao": "Odds extraídas localmente do texto digitado.",
        }
    return {
        "encontrou_odds": False,
        "mandante": None,
        "visitante": None,
        "casa_aposta": None,
        "odd_casa": None,
        "odd_empate": None,
        "odd_fora": None,
        "observacao_extracao": "Não foram encontradas 3 odds (Mandante, Empate, Visitante).",
    }


def _formatar_erro_api(exc: Exception, api_key: str) -> str:
    prefixo = api_key[:12] + "..." if len(api_key) > 12 else "(vazia)"
    msg = str(exc)
    if "anthropic-workspace-id" in msg:
        return (
            f"A chave `{prefixo}` é uma chave de usuário/organização (não vinculada a um workspace). "
            "A Anthropic exige o ID do workspace (`wrkspc_...`) no cabeçalho `anthropic-workspace-id`, "
            "ou uma chave gerada diretamente para um workspace (`sk-ant-api03-...`). "
            "Você pode configurar isso em Configurações da API aqui no app ou em `.streamlit/secrets.toml`."
        )
    if isinstance(exc, AuthenticationError):
        return (
            f"Erro de autenticação (401) na API do Claude com a chave `{prefixo}`. "
            "Verifique se a chave está ativa no Console da Anthropic."
        )
    if isinstance(exc, APIConnectionError):
        return "Não foi possível conectar ao servidor da API do Claude. Verifique sua conexão."
    if isinstance(exc, APIStatusError):
        return f"Erro na API do Claude (HTTP {exc.status_code}): {exc.message}"
    return f"Erro ao consultar a API do Claude: {exc}"


def extrair_odds_com_claude(
    texto_usuario: str,
    image_bytes: bytes | None = None,
    image_media_type: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    workspace_id: str | None = None,
    contexto_anterior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Etapa 1 do Produto 2: usa Claude (com Visão quando há imagem) para extrair
    times, casa de aposta e as 3 odds 1X2 em JSON estruturado.
    """
    cfg_key, cfg_url, cfg_model, cfg_ws = obter_config_claude()
    key = (api_key or cfg_key).strip()
    url = base_url or cfg_url
    mdl = model or cfg_model
    ws = workspace_id or cfg_ws

    if not key:
        raise RuntimeError(
            "Chave `ANTHROPIC_API_KEY` não configurada. Defina em `.streamlit/secrets.toml`."
        )

    conteudo: list[dict[str, Any]] = []
    if image_bytes and image_media_type:
        b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
        conteudo.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image_media_type,
                    "data": b64,
                },
            }
        )

    ctx_ant_txt = (
        f"\nContexto parcial da mensagem anterior (complete apenas o que o usuário acabou de responder): "
        f"{json.dumps(contexto_anterior, ensure_ascii=False)}\n"
        if contexto_anterior
        else ""
    )

    instrucao = (
        "Analise a imagem (se houver) e a mensagem do usuário abaixo para identificar uma partida "
        "de futebol, a casa de aposta e suas odds 1X2 (Mandante/Casa, Empate, Visitante/Fora).\n"
        "Se alguma das 3 odds não estiver clara/presente, devolva null no campo faltante e `encontrou_odds: false`.\n"
        "Responda SOMENTE com um objeto JSON válido com exatamente estas chaves:\n"
        "{\n"
        '  "intencao_validar_aposta": true ou false (true se o usuário quer validar uma aposta/jogo/imagem),\n'
        '  "encontrou_odds": true somente se TODAS as 3 odds (odd_casa, odd_empate, odd_fora) estiverem presentes e > 1.0,\n'
        '  "mandante": "nome do time da casa ou null",\n'
        '  "visitante": "nome do time visitante ou null",\n'
        '  "casa_aposta": "nome da casa se visível/citada ou null",\n'
        '  "odd_casa": numero float ou null,\n'
        '  "odd_empate": numero float ou null,\n'
        '  "odd_fora": numero float ou null,\n'
        '  "campos_faltando": ["lista dos campos que faltam se intencao_validar_aposta for true, ex: odd_empate, odd_fora"],\n'
        '  "observacao_extracao": "breve descrição do que foi lido"\n'
        "}\n"
        f"{ctx_ant_txt}\n"
        f"Mensagem do usuário: {texto_usuario or '(apenas imagem enviada)'}"
    )
    conteudo.append({"type": "text", "text": instrucao})

    client = _criar_cliente(key, url, ws)
    try:
        kwargs: dict[str, Any] = {
            "model": mdl,
            "max_tokens": 700,
            "messages": [{"role": "user", "content": conteudo}],
        }
        if "haiku-5" in mdl or "sonnet-4" in mdl or "opus-4" in mdl:
            kwargs["thinking"] = {"type": "disabled"}
        if ws:
            kwargs["workspace_id"] = ws
        resp = client.messages.create(**kwargs)
        texto_resp = "".join(
            bloco.text for bloco in resp.content if getattr(bloco, "type", "") == "text"
        )
        dados = _limpar_json_texto(texto_resp)
        for campo in ("odd_casa", "odd_empate", "odd_fora"):
            if dados.get(campo) is not None:
                dados[campo] = float(str(dados[campo]).replace(",", "."))
        return dados
    except (AuthenticationError, APIConnectionError, APIStatusError) as exc:
        raise RuntimeError(_formatar_erro_api(exc, key)) from exc


def gerar_explicacao_tigerover(
    texto_usuario: str,
    extracao: dict[str, Any] | None,
    ml_resultado: dict[str, Any] | None,
    resumo_base: dict[str, Any],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    workspace_id: str | None = None,
    partida_verificada: dict[str, Any] | None = None,
) -> str:
    """
    Etapa 5 do Produto 2: gera a resposta conversacional educativa do mascote TigerOver
    a partir dos números calculados pelo modelo de ML e pela base do Brasileirão 2025.
    """
    cfg_key, cfg_url, cfg_model, cfg_ws = obter_config_claude()
    key = (api_key or cfg_key).strip()
    url = base_url or cfg_url
    mdl = model or cfg_model
    ws = workspace_id or cfg_ws

    if not key:
        raise RuntimeError("Chave `ANTHROPIC_API_KEY` não configurada.")

    contexto = {
        "pergunta_usuario": texto_usuario,
        "dados_extraidos": extracao,
        "partida_verificada_base": partida_verificada,
        "resultado_modelo_ml": ml_resultado,
        "resumo_brasileirao_2025": resumo_base,
    }

    prompt_usuario = (
        "Com base exclusivamente nos dados estruturados abaixo (extração + partida verificada da base + "
        "saída do modelo de ML do Brasileirão 2025), escreva uma análise clara, concisa, educativa e completa (sem cortar no meio).\n"
        "- Se `dados_extraidos.encontrou_odds` for false e `dados_extraidos.intencao_validar_aposta` for true, "
        "explique amigavelmente o que você conseguiu ler e **peça ao usuário os dados que faltam** (`campos_faltando`, ex.: odd do Mandante, Empate ou Visitante).\n"
        "- Se houver odds analisadas, explique: a margem (overround) embutida, a comparação entre probabilidade implícita, "
        "estimativa do modelo de ML e frequência histórica, a estimativa de saldo de gols e por que apostar é -EV no longo prazo.\n"
        "- Se `partida_verificada_base` existir, confirme que o jogo consta na base oficial do Brasileirão 2025.\n\n"
        f"```json\n{json.dumps(contexto, ensure_ascii=False, indent=2)}\n```"
    )

    client = _criar_cliente(key, url, ws)
    try:
        kwargs_exp: dict[str, Any] = {
            "model": mdl,
            "max_tokens": 2200,
            "system": SYSTEM_PROMPT_TIGEROVER,
            "messages": [{"role": "user", "content": prompt_usuario}],
        }
        if "haiku-5" in mdl or "sonnet-4" in mdl or "opus-4" in mdl:
            kwargs_exp["thinking"] = {"type": "disabled"}
        if ws:
            kwargs_exp["workspace_id"] = ws
        resp = client.messages.create(**kwargs_exp)
        return "".join(
            bloco.text for bloco in resp.content if getattr(bloco, "type", "") == "text"
        ).strip()
    except (AuthenticationError, APIConnectionError, APIStatusError) as exc:
        raise RuntimeError(_formatar_erro_api(exc, key)) from exc


def gerar_explicacao_local_fallback(
    extracao: dict[str, Any], ml_resultado: dict[str, Any]
) -> str:
    """
    Explicação matemática determinística usada quando a API da Claude está indisponível
    (ou em modo offline/demonstração), mantendo a tese educacional do projeto.
    """
    nf = ml_resultado["numeros_frios"]
    pm = ml_resultado["prob_modelo"]
    fh = ml_resultado["freq_historica"]
    info = ml_resultado["modelo_info"]
    mand = extracao.get("mandante") or "Mandante"
    vis = extracao.get("visitante") or "Visitante"

    return (
        f"#### Análise TigerOver — {mand} × {vis}\n\n"
        f"- **Margem embutida (overround):** **{nf['overround_pct']:.2f}%** "
        f"(a soma das probabilidades implícitas é **{nf['soma_prob_pct']:.2f}%**, acima dos 100%).\n"
        f"- **Valor Esperado teórico (-EV):** **{nf['ev_teorico_pct']:.2f}%** por unidade apostada no longo prazo.\n"
        f"- **Probabilidade implícita (odds):** Mandante **{nf['prob_implicita']['Mandante']:.1f}%** | "
        f"Empate **{nf['prob_implicita']['Empate']:.1f}%** | Visitante **{nf['prob_implicita']['Visitante']:.1f}%**.\n"
        f"- **Estimativa do modelo ML + histórico ({fh['n_jogos_similares']} jogos parecidos em 2025):** "
        f"Mandante **{pm['Mandante']:.1f}%** (histórico {fh['Mandante']:.1f}%), "
        f"Empate **{pm['Empate']:.1f}%** (histórico {fh['Empate']:.1f}%), "
        f"Visitante **{pm['Visitante']:.1f}%** (histórico {fh['Visitante']:.1f}%).\n"
        f"- **Regressão de saldo de gols (`{info['modelo_escolhido']}`):** "
        f"saldo estimado de **{ml_resultado['saldo_gols_previsto']:+.2f} gols** "
        f"(MAE no teste: **{info['mae_linear']:.3f}** vs. referência ingênua **{info['mae_referencia']:.3f}**, "
        f"ganho de apenas **{info['reducao_mae_pct']:.1f}%**).\n\n"
        "**Conclusão matemática:** mesmo que o modelo estime probabilidades próximas da frequência real, "
        "a margem cobrada pela casa garante vantagem matemática para a operadora no longo prazo — não existe "
        "\"aposta certa\"."
    )
