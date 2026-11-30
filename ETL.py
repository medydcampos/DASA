"""
ETL.py - Pipeline de limpeza da base de jornada de agendamento (base_jornada_agendamento.xlsx).

Etapa atual (incremental - mais passos serao adicionados depois):
    1. Remocao de duplicatas exatas
    2. Remocao de trafego de QA interno (ID_Usuario == "USR_QA_INTERNO")
    3. Normalizacao da coluna Plataforma para 4 categorias canonicas, programming-friendly

Uso:
    python3 ETL.py
"""

# ============================================================
# 1. Importacao de bibliotecas
# ============================================================
import unicodedata
from pathlib import Path

import pandas as pd

# ============================================================
# 2. Importacao de dados
# ============================================================
BASE_DIR = Path(__file__).resolve().parent / "data"  # bases de entrada e saída ficam em data/
INPUT_FILE = BASE_DIR / "base_jornada_agendamento.xlsx"
OUTPUT_FILE = BASE_DIR / "base_jornada_agendamento_clean.csv"
OUTPUT_AGREGADO = BASE_DIR / "base_agregada.csv"
SHEET_NAME = "Base_Eventos"

df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME, engine="openpyxl")
TOTAL_ORIGINAL = len(df)
print(f"[LOAD] {TOTAL_ORIGINAL:,} linhas carregadas de '{INPUT_FILE.name}' (aba '{SHEET_NAME}')")

# ============================================================
# 3. Definicao de mapeamentos e dicionarios
# ============================================================
QA_USER_ID = "USR_QA_INTERNO"

# Palavras-chave (minusculas) usadas para reconhecer cada categoria canonica de Plataforma,
# cobrindo as variacoes de case/acento/espaco/abreviacao encontradas na base.
PLATAFORMA_CANONICA = {
    "android": "app_android",
    "ios": "app_ios",
    "mweb": "site_mobile",
    "mobile": "site_mobile",
    "desktop": "site_desktop",
}

# As 7 etapas oficiais da jornada (dicionario), em snake_case.
ETAPA_CANONICAS = {
    "acesso",
    "busca_exame",
    "selecao_unidade",
    "selecao_horario",
    "login_cadastro",
    "pagamento_validacao",
    "agendamento_confirmado",
}

# Abreviacoes que nao batem com o nome canonico so com normalizacao de texto (case/acento/espaco).
# "pagamento" validado contra Pagamento_Validacao pelo mesmo perfil de Codigo_Erro;
# "confirmado" validado contra Agendamento_Confirmado por ter Valor_Pedido preenchido em 100% dos casos.
ETAPA_ALIASES = {
    "pagamento": "pagamento_validacao",
    "confirmado": "agendamento_confirmado",
}

# Valores sentinela em Tempo_Etapa_seg: tempos "impossiveis" (-1) ou suspeitosamente
# redondos/no limite (99999, 86400 = 24h) usados pelo SDK de tracking quando a duracao
# real da etapa nao foi capturada. Nao sao medidas reais e distorcem media/desvio-padrao.
TEMPO_SENTINELAS = {-1, 99999, 86400}

# Erro de "+1 ano" identificado em DataHora_UTC: todas as linhas com ano 2027 pertencem a
# sessoes que tambem tem eventos em 2026 no mesmo mes/dia/hora/minuto/segundo, e a Etapa
# da linha de 2027 sempre preenche um passo que estava faltando na jornada daquela sessao
# em 2026. Ou seja, nao sao eventos futuros reais - o ano foi gravado errado.
ANO_INCORRETO = 2027
ANO_CORRETO = 2026

# Nomes de mes em pt-BR, usados para formatar mes_sessao (ex.: "janeiro/2026") sem
# depender de locale do sistema operacional.
MESES_PT_BR = {
    1: "janeiro", 2: "fevereiro", 3: "marco", 4: "abril",
    5: "maio", 6: "junho", 7: "julho", 8: "agosto",
    9: "setembro", 10: "outubro", 11: "novembro", 12: "dezembro",
}

# ============================================================
# 4. Definindo funcoes
# ============================================================
def remover_duplicatas_exatas(df: pd.DataFrame, total_original: int) -> pd.DataFrame:
    n_antes = len(df)
    df_limpo = df.drop_duplicates().reset_index(drop=True)
    n_removidas = n_antes - len(df_limpo)
    proporcao = n_removidas / total_original * 100
    print(f"[DEDUP] {n_removidas:,} duplicatas exatas removidas ({proporcao:.2f}% da amostra original)")
    return df_limpo


def remover_trafego_qa(df: pd.DataFrame, total_original: int, qa_user_id: str = QA_USER_ID) -> pd.DataFrame:
    n_antes = len(df)
    mascara_qa = df["ID_Usuario"] == qa_user_id
    n_removidas = int(mascara_qa.sum())
    df_limpo = df.loc[~mascara_qa].reset_index(drop=True)
    proporcao = n_removidas / total_original * 100
    print(f"[QA] {n_removidas:,} eventos de trafego QA ('{qa_user_id}') removidos ({proporcao:.2f}% da amostra original)")
    return df_limpo


def normalizar_plataforma(df: pd.DataFrame, col: str = "Plataforma") -> pd.DataFrame:
    valores_antes = df[col].value_counts(dropna=False)

    def classificar(valor):
        if pd.isna(valor):
            return pd.NA
        chave = str(valor).strip().lower()
        for palavra_chave, canonico in PLATAFORMA_CANONICA.items():
            if palavra_chave in chave:
                return canonico
        return "indefinido"  # nao reconhecido - marcado para revisao manual, nunca descartado silenciosamente

    df = df.copy()
    df[col] = df[col].map(classificar)

    n_indefinidos = int((df[col] == "indefinido").sum())
    if n_indefinidos:
        print(f"[PLATAFORMA] ATENCAO: {n_indefinidos} valores nao reconhecidos, marcados como 'indefinido'. Revisar manualmente.")

    print(f"\n[PLATAFORMA] Categorias ANTES da normalizacao ({valores_antes.shape[0]} variacoes distintas):")
    print(valores_antes.to_string())

    valores_depois = df[col].value_counts(dropna=False)
    print(f"\n[PLATAFORMA] Categorias DEPOIS da normalizacao ({valores_depois.shape[0]} categorias):")
    print(valores_depois.to_string())

    return df


def _normalizar_texto(valor: str) -> str:
    """Remove acentos, baixa a caixa e padroniza separadores (espaco/'/') para underscore."""
    texto = unicodedata.normalize("NFKD", valor).encode("ascii", "ignore").decode("ascii")
    texto = texto.strip().lower().replace("/", "_").replace(" ", "_")
    while "__" in texto:
        texto = texto.replace("__", "_")
    return texto


def normalizar_etapa(df: pd.DataFrame, col: str = "Etapa") -> pd.DataFrame:
    valores_antes = df[col].value_counts(dropna=False)

    def classificar(valor):
        if pd.isna(valor):
            return pd.NA
        texto = _normalizar_texto(str(valor))
        texto = ETAPA_ALIASES.get(texto, texto)
        if texto in ETAPA_CANONICAS:
            return texto
        return "indefinido"  # nao reconhecido - marcado para revisao manual, nunca descartado silenciosamente

    df = df.copy()
    df[col] = df[col].map(classificar)

    n_indefinidos = int((df[col] == "indefinido").sum())
    if n_indefinidos:
        print(f"[ETAPA] ATENCAO: {n_indefinidos} valores nao reconhecidos, marcados como 'indefinido'. Revisar manualmente.")

    print(f"\n[ETAPA] Categorias ANTES da normalizacao ({valores_antes.shape[0]} variacoes distintas):")
    print(valores_antes.to_string())

    valores_depois = df[col].value_counts(dropna=False)
    print(f"\n[ETAPA] Categorias DEPOIS da normalizacao ({valores_depois.shape[0]} categorias):")
    print(valores_depois.to_string())

    return df


def tratar_sentinelas_tempo(
    df: pd.DataFrame, col: str = "Tempo_Etapa_seg", sentinelas: set = TEMPO_SENTINELAS
) -> pd.DataFrame:
    """Converte valores sentinela (ex.: -1, 99999) para nulo, sem descartar a linha do evento."""
    df = df.copy()
    media_antes = df[col].mean()
    desvio_antes = df[col].std()

    mascara_sentinela = df[col].isin(sentinelas)
    n_total = int(mascara_sentinela.sum())
    proporcao = n_total / len(df) * 100

    for valor in sorted(sentinelas):
        n_valor = int((df[col] == valor).sum())
        print(f"[TEMPO] {n_valor:,} ocorrencias de '{valor}' convertidas para nulo")

    df.loc[mascara_sentinela, col] = pd.NA

    print(f"[TEMPO] {n_total:,} valores sentinela tratados como ausentes em '{col}' ({proporcao:.2f}% da amostra)")
    print(f"[TEMPO] media ANTES: {media_antes:.2f}s (desvio {desvio_antes:.2f}s) -> "
          f"media DEPOIS: {df[col].mean():.2f}s (desvio {df[col].std():.2f}s)")

    return df


def adicionar_pagamento_sinal(
    df: pd.DataFrame, col_valor: str = "Valor_Pedido", nova_col: str = "pagamento_sinal"
) -> pd.DataFrame:
    """1 = Valor_Pedido positivo, 0 = negativo. Nulo quando nao ha Valor_Pedido (etapa
    diferente de Agendamento_Confirmado) ou quando o valor e exatamente 0 (Convenio,
    sem sinal de pagamento definido)."""
    df = df.copy()
    df[nova_col] = pd.NA
    df.loc[df[col_valor] > 0, nova_col] = 1
    df.loc[df[col_valor] < 0, nova_col] = 0

    n_pos = int((df[nova_col] == 1).sum())
    n_neg = int((df[nova_col] == 0).sum())
    n_na = int(df[nova_col].isna().sum())
    print(f"[PAGAMENTO_SINAL] {n_pos:,} positivos (1) | {n_neg:,} negativos (0) | "
          f"{n_na:,} nao aplicavel (sem Valor_Pedido ou Valor_Pedido == 0)")

    return df


def corrigir_ano_datas(
    df: pd.DataFrame,
    col: str = "DataHora_UTC",
    ano_incorreto: int = ANO_INCORRETO,
    ano_correto: int = ANO_CORRETO,
) -> pd.DataFrame:
    """Corrige o erro de '+1 ano' em DataHora_UTC, preservando mes/dia/hora/minuto/segundo."""
    df = df.copy()
    dt = pd.to_datetime(df[col])
    mascara = dt.dt.year == ano_incorreto
    n_corrigidas = int(mascara.sum())

    dt_corrigido = dt.mask(mascara, dt - pd.DateOffset(years=ano_incorreto - ano_correto))
    df[col] = dt_corrigido.dt.strftime("%Y-%m-%d %H:%M:%S")

    proporcao = n_corrigidas / len(df) * 100
    print(f"[DATA] {n_corrigidas:,} linhas com ano {ano_incorreto} corrigidas para {ano_correto} "
          f"({proporcao:.3f}% da amostra)")

    return df


def agregar_por_sessao(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega a base de eventos para 1 linha por ID_Sessao (cada sessao = uma jornada/visita)."""
    df = df.copy()
    df["_dt"] = pd.to_datetime(df["DataHora_UTC"])
    df = df.sort_values(["ID_Sessao", "_dt"])

    df["_confirmado"] = (df["Etapa"] == "agendamento_confirmado") & (df["Status_Evento"] == "Sucesso")
    df["_erro"] = df["Status_Evento"] == "Erro"

    g = df.groupby("ID_Sessao")

    jornada_completa = g["_confirmado"].any().astype(int)
    ultima_etapa = g["Etapa"].last()  # df ja esta ordenado por _dt dentro de cada sessao
    etapa_onde_parou = ultima_etapa.where(jornada_completa == 0)

    # Codigo_Erro: lista dos codigos de erro da sessao (na ordem em que ocorreram), separados
    # por ';' em vez de lista Python literal - evita virgula/colchetes/aspas poluindo o CSV.
    codigo_erro_lista = g["Codigo_Erro"].apply(lambda s: ";".join(s.dropna()))
    codigo_erro_lista = codigo_erro_lista.replace("", pd.NA)

    # mes_sessao: mes/ano do PRIMEIRO evento da sessao (inicio da jornada), formatado
    # como "janeiro/2026". Usamos o primeiro e nao o ultimo evento porque representa
    # o momento em que o usuario comecou a jornada; na pratica isso raramente difere
    # do ultimo evento, ja que as sessoes duram poucos minutos.
    inicio_sessao = g["_dt"].first()
    mes_sessao = inicio_sessao.apply(lambda d: f"{MESES_PT_BR[d.month]}/{d.year}")

    agregado = pd.DataFrame(
        {
            "ID_Usuario": g["ID_Usuario"].first(),
            "mes_sessao": mes_sessao,
            "jornada_completa": jornada_completa,
            "etapa_onde_parou": etapa_onde_parou,
            "tempo_total_navegacao_seg": g["Tempo_Etapa_seg"].sum(min_count=1),
            "Usuario_Novo": g["Usuario_Novo"].first(),
            "UF": g["UF"].first(),
            "Categoria_Exame": g["Categoria_Exame"].first(),
            "Modalidade": g["Modalidade"].first(),
            "Tipo_Pagador": g["Tipo_Pagador"].first(),
            "Valor_Pedido": g["Valor_Pedido"].sum(min_count=1),
            "pagamento_sinal": g["pagamento_sinal"].sum(min_count=1),
            "Codigo_Erro": codigo_erro_lista,
            "Canal_Aquisicao": g["Canal_Aquisicao"].first(),
            "Versao_App": g["Versao_App"].first(),
            "Plataforma": g["Plataforma"].first(),
            "qtd_eventos_sessao": g.size(),
            "qtd_erros_sessao": g["_erro"].sum(),
        }
    ).reset_index()

    n_completas = int(agregado["jornada_completa"].sum())
    n_com_erro = int(agregado["Codigo_Erro"].notna().sum())
    print(f"[AGREGACAO] {len(agregado):,} sessoes agregadas a partir de {len(df):,} eventos")
    print(f"[AGREGACAO] {n_completas:,} jornadas completas ({n_completas / len(agregado) * 100:.2f}%)")
    print(f"[AGREGACAO] {n_com_erro:,} sessoes tiveram pelo menos 1 erro registrado")

    return agregado


# ============================================================
# 5. Aplicando funcoes
# ============================================================

# ------------------------------------------------------------
# 5.1 Funcoes aplicadas
# ------------------------------------------------------------
df = remover_duplicatas_exatas(df, TOTAL_ORIGINAL)
df = remover_trafego_qa(df, TOTAL_ORIGINAL)
df = normalizar_plataforma(df)
df = normalizar_etapa(df)
df = tratar_sentinelas_tempo(df)

# ------------------------------------------------------------
# 5.2 Limpezas adicionais
# ------------------------------------------------------------
# pagamento_sinal: nova coluna que marca o sinal do Valor_Pedido (1 = valor positivo,
# 0 = valor negativo / possivel reembolso). Nao apaga nenhuma linha - so deixa explicita
# a decisao de incluir ou nao esses casos em analises futuras de receita.
df = adicionar_pagamento_sinal(df)

# corrigir_ano_datas: 40 linhas tinham ano 2027 em vez de 2026 (erro de '+1 ano' na geracao
# do evento). Identificado porque cada uma delas pertence a uma sessao com outros eventos em
# 2026 no mesmo mes/dia/horario, preenchendo um passo da jornada que estava faltando -
# corrigimos o ano em vez de apagar a linha, para nao perder esse passo real do funil.
df = corrigir_ano_datas(df)

df.to_csv(OUTPUT_FILE, index=False)
print(f"\n[SAVE] Base parcialmente limpa salva em '{OUTPUT_FILE.name}' ({len(df):,} linhas finais)")

# ============================================================
# 6. Agregacao
# ============================================================
# Uma linha por ID_Sessao (cada sessao = uma jornada). Nao agregamos por usuario porque
# ~29% dos eventos sao de usuarios anonimos (ID_Usuario nulo) e a maioria dos usuarios
# identificados tem mais de uma sessao - agregar por usuario misturaria tentativas de
# jornada diferentes numa so linha.
print()
base_agregada = agregar_por_sessao(df)
base_agregada.to_csv(OUTPUT_AGREGADO, index=False)
print(f"[SAVE] Base agregada salva em '{OUTPUT_AGREGADO.name}' ({len(base_agregada):,} linhas)")
