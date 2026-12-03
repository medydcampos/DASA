# =============================================================================
# 1. Importação de bibliotecas
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import statsmodels.formula.api as smf

# Paleta dos gráficos (a mesma da apresentação)
COR_DESTAQUE = "#0B4F6C"   # azul petróleo: conversão / etapa final
COR_GARGALO = "#D9482B"    # coral: etapa mais crítica
COR_BASE = "#9DB7C4"       # azul acinzentado: demais etapas
COR_VAZIO = "#E3E8EB"      # cinza claro: sessões que não converteram
COR_TEXTO = "#1F2A33"
COR_TEXTO_SUAVE = "#5F6B75"

plt.rcParams["font.family"] = "Arial"


# =============================================================================
# 2. Definição de funções
# =============================================================================

# -----------------------------------------------------------------------------
# 2.1 Q1: Funil e gargalos
# -----------------------------------------------------------------------------

def distribuicao_eventos_sessao(df: pd.DataFrame, meses_excluir: list = None, caminho: str = None):
    """Histograma do nº de eventos por sessão (qtd_eventos_sessao) e estatísticas
    descritivas impressas no console.

    Cada barra é um valor inteiro de eventos; o rótulo mostra o nº e o % de sessões.
    caminho : se informado, salva a imagem (ex.: 'output/q1_eventos_sessao.png').
    """
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]
    eventos = df["qtd_eventos_sessao"]

    # Estatísticas descritivas no console
    estatisticas = eventos.describe()
    estatisticas["moda"] = eventos.mode().iloc[0]
    estatisticas["assimetria"] = eventos.skew()
    print("Estatísticas descritivas: qtd_eventos_sessao")
    print(estatisticas.round(2).to_string())

    # Histograma: uma barra por valor inteiro
    contagem = eventos.value_counts().sort_index()
    pct = contagem / contagem.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    barras = ax.bar(contagem.index, contagem.values, color=COR_BASE, width=0.8)
    for barra, n, p in zip(barras, contagem.values, pct.values):
        ax.text(barra.get_x() + barra.get_width() / 2, n, f"{n:,}".replace(",", ".") + f"\n({p:.1f}%)".replace(".", ","),
                ha="center", va="bottom", fontsize=9, color=COR_TEXTO)

    ax.set_xticks(contagem.index)
    ax.set_xlabel("Nº de eventos na sessão", color=COR_TEXTO_SUAVE)
    ax.set_ylabel("Nº de sessões", color=COR_TEXTO_SUAVE)
    ax.set_ylim(0, contagem.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Distribuição do nº de eventos por sessão", loc="left",
                 fontsize=14, fontweight="bold", color=COR_TEXTO)

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# Ordem oficial da jornada (dicionário do ETL). A última etapa é a conclusão.
ETAPAS_FUNIL = [
    "acesso",
    "busca_exame",
    "selecao_unidade",
    "selecao_horario",
    "login_cadastro",
    "pagamento_validacao",
    "agendamento_confirmado",
]


def funil_gargalos(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Tabela do funil com três colunas por etapa:

    - Nº de sessões que chegaram: número de sessões que chegaram à etapa
    - % que desistiu nesta etapa: número de sessões que pararam na etapa / número de sessões que chegaram à etapa
    - % do total que chegou até aqui: número de sessões que chegaram à etapa / total de sessões

    Uma sessão "chegou" a uma etapa se parou nela ou em qualquer etapa posterior.
    Sessões com etapa_onde_parou vazio concluíram o agendamento.
    """
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]

    # Quantas sessões pararam em cada etapa (vazio = concluiu)
    pararam = (
        df["etapa_onde_parou"]
        .fillna("agendamento_confirmado")
        .value_counts()
        .reindex(ETAPAS_FUNIL, fill_value=0)
    )

    # Chegaram = pararam nesta etapa + em todas as seguintes (soma de baixo para cima)
    chegaram = pararam[::-1].cumsum()[::-1]

    funil = pd.DataFrame({
        "Nº de sessões que chegaram": chegaram,
        "% que desistiu nesta etapa": (pararam / chegaram * 100).round(1),
        "% do total que chegou até aqui": (chegaram / chegaram.iloc[0] * 100).round(1),
    })
    funil.loc["agendamento_confirmado", "% que desistiu nesta etapa"] = None  # etapa final
    funil.index.name = "Etapa"
    return funil


# Nomes das etapas para exibição nos gráficos
NOMES_ETAPAS = {
    "acesso": "Acesso",
    "busca_exame": "Busca de exame",
    "selecao_unidade": "Seleção de unidade",
    "selecao_horario": "Seleção de horário",
    "login_cadastro": "Login / cadastro",
    "pagamento_validacao": "Pagamento / validação",
    "agendamento_confirmado": "Agendamento confirmado",
}


def _pct(x: float) -> str:
    """27.9 -> '27,9%' (formato brasileiro)."""
    return f"{x:.1f}%".replace(".", ",")


def grafico_conversao_waffle(funil: pd.DataFrame, caminho: str = None):
    """Grade 20x5 (formato de slide): de cada 100 sessões, quantas viram agendamento.
    Os quadrados são pintados coluna a coluna, da esquerda para a direita.

    funil : tabela devolvida por funil_gargalos().
    caminho : se informado, salva a imagem (ex.: 'output/q1_conversao.png').
    """
    conversao = funil["% do total que chegou até aqui"].iloc[-1]
    n_pintados = round(conversao)
    n_colunas, n_linhas = 20, 5

    fig, ax = plt.subplots(figsize=(12, 4.6))
    lado, folga = 1, 0.18
    for i in range(100):
        coluna, linha = divmod(i, n_linhas)
        cor = COR_DESTAQUE if i < n_pintados else COR_VAZIO
        ax.add_patch(Rectangle((coluna, n_linhas - 1 - linha), lado - folga, lado - folga, color=cor, lw=0))

    ax.set_xlim(-0.1, n_colunas)
    ax.set_ylim(-0.1, n_linhas)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.text(0.05, 0.93, f"De cada 100 sessões, {n_pintados} terminam em agendamento",
             fontsize=17, fontweight="bold", color=COR_TEXTO, ha="left")
    fig.text(0.05, 0.85, f"Taxa de conversão: {_pct(conversao)} das sessões",
             fontsize=12, color=COR_TEXTO_SUAVE, ha="left")
    # Legenda
    fig.patches.extend([
        Rectangle((0.05, 0.06), 0.015, 0.04, color=COR_DESTAQUE, transform=fig.transFigure),
        Rectangle((0.20, 0.06), 0.015, 0.04, color=COR_VAZIO, transform=fig.transFigure),
    ])
    fig.text(0.072, 0.065, "Agendaram", fontsize=11, color=COR_TEXTO)
    fig.text(0.222, 0.065, "Não agendaram", fontsize=11, color=COR_TEXTO)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.78, bottom=0.16)

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def grafico_funil(funil: pd.DataFrame, caminho: str = None, n_gargalos: int = 2):
    """Funil em barras horizontais: nº e % de sessões que chegam a cada etapa,
    com a desistência de cada etapa ao lado e os gargalos destacados.

    funil : tabela devolvida por funil_gargalos().
    caminho : se informado, salva a imagem (ex.: 'output/q1_funil.png').
    n_gargalos : quantas etapas destacar (as de maior % de desistência).
    """
    n = funil["Nº de sessões que chegaram"]
    chegou = funil["% do total que chegou até aqui"]
    desistiu = funil["% que desistiu nesta etapa"]
    gargalos = desistiu.nlargest(n_gargalos).index
    ultima = funil.index[-1]

    cores = [COR_GARGALO if e in gargalos else COR_DESTAQUE if e == ultima else COR_BASE
             for e in funil.index]
    y = range(len(funil))[::-1]  # primeira etapa no topo
    col_direita = 150             # posição da coluna "Desistiu nesta etapa"

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(list(y), chegou, color=cores, height=0.62)

    for yi, etapa in zip(y, funil.index):
        # nº e % de sessões, no fim da barra
        rotulo = f"{n[etapa]:,}".replace(",", ".") + f" ({_pct(chegou[etapa])})"
        ax.text(chegou[etapa] + 1.2, yi, rotulo, va="center",
                fontsize=11, color=COR_TEXTO, fontweight="bold" if etapa == ultima else "normal")
        # desistência da etapa, numa coluna à direita
        if etapa != ultima:
            destaque = etapa in gargalos
            ax.text(col_direita, yi, f"−{_pct(desistiu[etapa])}", va="center", ha="right", fontsize=11,
                    color=COR_GARGALO if destaque else COR_TEXTO_SUAVE,
                    fontweight="bold" if destaque else "normal")

    ax.set_yticks(list(y))
    ax.set_yticklabels([NOMES_ETAPAS.get(e, e) for e in funil.index], fontsize=11, color=COR_TEXTO)
    ax.set_xlim(0, col_direita + 2)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)

    # Cabeçalhos das duas "colunas" de números
    topo = len(funil) - 0.35
    ax.text(0, topo, "N. e % de sessões que chegam a esta etapa", fontsize=10, color=COR_TEXTO_SUAVE, va="bottom")
    ax.text(col_direita, topo, "Desistiu nesta etapa", fontsize=10, color=COR_TEXTO_SUAVE, va="bottom", ha="right")

    fig.subplots_adjust(left=0.2, right=0.97, top=0.93, bottom=0.04)

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# Meses em pt-BR (como em mes_sessao) para ordenar cronologicamente
MESES_PT = ["janeiro", "fevereiro", "marco", "abril", "maio", "junho",
            "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]


def conversao_mensal(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Taxa de conversão (% de sessões com agendamento confirmado) por mês,
    em ordem cronológica, junto com o nº de sessões do mês."""
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]

    por_mes = df.groupby("mes_sessao").agg(
        sessoes=("ID_Sessao", "count"),
        agendamentos=("jornada_completa", "sum"),
    )
    nome, ano = por_mes.index.str.split("/").str[0], por_mes.index.str.split("/").str[1].astype(int)
    por_mes["ordem"] = ano * 100 + nome.map(MESES_PT.index) + 1
    por_mes = por_mes.sort_values("ordem").drop(columns="ordem")

    por_mes["Taxa de conversão (%)"] = (por_mes["agendamentos"] / por_mes["sessoes"] * 100).round(1)
    por_mes.index.name = "Mês"
    return por_mes


def grafico_conversao_mensal(mensal: pd.DataFrame, caminho: str = None):
    """Linha da taxa de conversão mês a mês, com a taxa do período como referência.

    mensal : tabela devolvida por conversao_mensal().
    caminho : se informado, salva a imagem (ex.: 'output/q1_conversao_mensal.png').
    """
    taxa = mensal["Taxa de conversão (%)"]
    taxa_periodo = mensal["agendamentos"].sum() / mensal["sessoes"].sum() * 100
    rotulos = [m.split("/")[0][:3].capitalize() for m in mensal.index]  # 'janeiro/2026' -> 'Jan'
    x = range(len(taxa))

    fig, ax = plt.subplots(figsize=(10, 4.6))
    # Linha de referência: taxa do período inteiro (para logo após o último mês)
    ax.hlines(taxa_periodo, -0.4, len(taxa) - 0.6, color=COR_TEXTO_SUAVE, lw=1, ls="--")
    ax.text(len(taxa) - 0.5, taxa_periodo, f"Período: {_pct(taxa_periodo)}", va="center",
            fontsize=10, color=COR_TEXTO_SUAVE)
    ax.plot(x, taxa, color=COR_DESTAQUE, lw=2, marker="o", markersize=7)

    # Rótulo acima do ponto se estiver acima da média do período; abaixo, se estiver abaixo
    for xi, v in zip(x, taxa):
        acima = v >= taxa_periodo
        ax.text(xi, v + (1.3 if acima else -1.3), _pct(v), ha="center",
                va="bottom" if acima else "top", fontsize=10, color=COR_TEXTO)

    ax.set_xticks(list(x))
    ax.set_xticklabels(rotulos, fontsize=11, color=COR_TEXTO)
    ax.set_ylim(0, 35)
    ax.set_xlim(-0.4, len(taxa) + 0.6)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", labelsize=10, colors=COR_TEXTO_SUAVE, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=COR_VAZIO, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ax.spines.values():
        lado.set_visible(False)

    anos = sorted({m.split("/")[1] for m in mensal.index})  # ex.: ['2026']
    ax.set_title(f"Taxa de conversão por mês, {'–'.join(anos)} (% de sessões com agendamento confirmado)",
                 loc="left", fontsize=10, color=COR_TEXTO_SUAVE, pad=12)
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# -----------------------------------------------------------------------------
# 2.2 Q2: Investigando problemas
# -----------------------------------------------------------------------------

# Nomes dos códigos de erro para exibição nos gráficos
NOMES_ERROS = {
    "CONV_TIMEOUT": "Timeout na validação\ndo convênio",
    "CONV_NAO_ELEGIVEL": "Convênio\nnão elegível",
    "CONV_CARTEIRINHA_INVALIDA": "Carteirinha\ninválida",
    "PAG_TIMEOUT_GATEWAY": "Timeout no\ngateway",
    "PAG_RECUSADO": "Pagamento\nrecusado",
    "APP_PAG_FALHA_SDK": "Falha\nSDK app",
    "Sem erro registrado": "Sem erro\nregistrado",
}

# Cor de cada tipo de pagador (a mesma em todos os gráficos da Q2)
COR_PAGADOR = {"Convênio": COR_GARGALO, "Particular": COR_DESTAQUE}

# Tons de cada pagador para os erros (do mais ao menos frequente) e cinza para "sem erro"
CORES_ERROS = {
    "Convênio": ["#A93219", "#D9482B", "#EC8B74"],    # corais
    "Particular": ["#0B4F6C", "#2F7FA3", "#7FB3CF"],  # azuis
}
COR_SEM_ERRO = "#D5DCE0"


def sessoes_pagamento(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Sessões interrompidas na etapa de pagamento, com duas colunas auxiliares:

    - tem_erro : True se a sessão tem código de erro registrado
    - codigo : código de erro da sessão (um por sessão, mesmo quando repetido),
               ou 'Sem erro registrado'
    """
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]

    pagamento = df[df["etapa_onde_parou"] == "pagamento_validacao"].copy()
    pagamento["tem_erro"] = pagamento["Codigo_Erro"].notna()
    pagamento["codigo"] = pagamento["Codigo_Erro"].str.split(";").str[0].fillna("Sem erro registrado")
    return pagamento


def _fmt_n(n: int) -> str:
    """3351 -> '3.351' (formato brasileiro)."""
    return f"{int(n):,}".replace(",", ".")


def _donut(valores: list, nomes: list, cores: list, rotulo_centro: str, titulo: str, caminho: str = None):
    """Donut genérico: a primeira fatia começa no topo e gira no sentido horário.
    O % da primeira fatia vai no centro; cada fatia recebe um rótulo com n e % ao lado."""
    import math

    total = sum(valores)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.pie(valores, colors=cores, startangle=90, counterclock=False,
           wedgeprops={"width": 0.32, "edgecolor": "white", "linewidth": 2})

    ax.text(0, 0.1, _pct(valores[0] / total * 100), ha="center", va="center",
            fontsize=30, fontweight="bold", color=COR_TEXTO)
    ax.text(0, -0.22, rotulo_centro, ha="center", va="center", fontsize=11, color=COR_TEXTO_SUAVE)

    # Rótulo de cada fatia na direção do meio da fatia
    acumulado = 0
    for v, nome in zip(valores, nomes):
        angulo = math.radians(90 - (acumulado + v / 2) / total * 360)
        x, y = 1.2 * math.cos(angulo), 1.2 * math.sin(angulo)
        ax.text(x, y, f"{nome}\n{_fmt_n(v)} sessões ({_pct(v / total * 100)})",
                ha="left" if x >= 0 else "right", va="center", fontsize=11, color=COR_TEXTO)
        acumulado += v

    ax.set_title(titulo, loc="left", fontsize=10, color=COR_TEXTO_SUAVE, x=-0.55)
    ax.set_aspect("equal")
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def grafico_donut_tipo_pagador(pagamento: pd.DataFrame, caminho: str = None):
    """Donut: composição Convênio vs. Particular das sessões interrompidas no pagamento
    (indicador 2.1).

    pagamento : tabela devolvida por sessoes_pagamento().
    caminho : se informado, salva a imagem (ex.: 'output/q2_donut_tipo_pagador.png').
    """
    contagem = pagamento["Tipo_Pagador"].value_counts()  # maior grupo primeiro
    cores = [COR_PAGADOR.get(p, COR_VAZIO) for p in contagem.index]
    return _donut(
        valores=contagem.tolist(),
        nomes=contagem.index.tolist(),
        cores=cores,
        rotulo_centro=contagem.index[0].lower(),
        titulo=f"Sessões interrompidas no pagamento por tipo de pagador (n = {_fmt_n(len(pagamento))})",
        caminho=caminho,
    )


def grafico_erro_donut(pagamento: pd.DataFrame, caminho: str = None):
    """Donut: sessões interrompidas no pagamento com erro registrado vs. abandono sem erro
    (indicadores 2.2 e 2.3).

    pagamento : tabela devolvida por sessoes_pagamento().
    caminho : se informado, salva a imagem (ex.: 'output/q2_erro_donut.png').
    """
    n_com = int(pagamento["tem_erro"].sum())
    return _donut(
        valores=[n_com, len(pagamento) - n_com],
        nomes=["Com erro registrado", "Abandono sem erro registrado"],
        cores=[COR_GARGALO, COR_SEM_ERRO],
        rotulo_centro="com erro registrado",
        titulo=f"Sessões interrompidas no pagamento (n = {_fmt_n(len(pagamento))})",
        caminho=caminho,
    )


def grafico_erros_pagador(pagamento: pd.DataFrame, caminho: str = None, base_pct: str = "total"):
    """Barras horizontais empilhadas em número absoluto de sessões: sessões interrompidas
    no pagamento por código de erro, uma barra por tipo de pagador (indicador 2.4).

    Segmentos largos recebem o rótulo dentro da barra. Quando a barra tem segmentos
    estreitos demais, os rótulos vão para uma lista ao lado dela, na mesma ordem e cor.

    pagamento : tabela devolvida por sessoes_pagamento().
    caminho : se informado, salva a imagem (ex.: 'output/q2_erros_pagador.png').
    base_pct : denominador das porcentagens dos rótulos
        - "total" (padrão): % do total de sessões interrompidas no pagamento (todos os
          segmentos, das duas barras, somam 100%)
        - "pagador": % dentro do tipo de pagador (cada barra soma 100%)
    """
    if base_pct not in ("total", "pagador"):
        raise ValueError("base_pct deve ser 'total' ou 'pagador'")
    tabela = pd.crosstab(pagamento["Tipo_Pagador"], pagamento["codigo"])
    total_geral = tabela.values.sum()
    pagadores = tabela.sum(axis=1).sort_values(ascending=False).index  # maior pagador no topo
    escala = tabela.sum(axis=1).max() * 1.02
    largura_minima = escala * 0.11  # abaixo disso, o rótulo não cabe dentro do segmento

    fig, ax = plt.subplots(figsize=(11, 3.8))
    for yi, pagador in enumerate(pagadores[::-1]):
        linha = tabela.loc[pagador]
        total = linha.sum()
        denominador = total_geral if base_pct == "total" else total
        # Erros do pagador, do mais ao menos frequente; "sem erro" sempre no fim
        erros = linha.drop("Sem erro registrado", errors="ignore")
        erros = erros[erros > 0].sort_values(ascending=False)
        segmentos = list(erros.items()) + [("Sem erro registrado", linha.get("Sem erro registrado", 0))]
        rotulos_dentro = all(n >= largura_minima for _, n in segmentos)

        inicio = 0
        for i, (codigo, n) in enumerate(segmentos):
            sem_erro = codigo == "Sem erro registrado"
            tons = CORES_ERROS.get(pagador, CORES_ERROS["Convênio"])
            cor = COR_SEM_ERRO if sem_erro else tons[min(i, len(tons) - 1)]
            ax.barh(yi, n, left=inicio, color=cor, height=0.6, edgecolor="white", linewidth=2)
            rotulo = f"{NOMES_ERROS.get(codigo, codigo)}\n{_fmt_n(n)} ({_pct(n / denominador * 100)})"

            if rotulos_dentro:
                cor_texto = COR_TEXTO if (sem_erro or i >= 2) else "white"
                ax.text(inicio + n / 2, yi, rotulo, ha="center", va="center",
                        fontsize=9, color=cor_texto, linespacing=1.25)
            else:
                # Lista ao lado da barra: quadradinho da cor + rótulo em uma linha
                y_item = yi + 0.27 - i * 0.18
                x_item = total + escala * 0.03
                ax.scatter(x_item, y_item, marker="s", s=60, color=cor, linewidths=0)
                nome = NOMES_ERROS.get(codigo, codigo).replace("\n", " ")
                ax.text(x_item + escala * 0.012, y_item, f"{nome}: {_fmt_n(n)} ({_pct(n / denominador * 100)})",
                        va="center", fontsize=9.5, color=COR_TEXTO)
            inicio += n

    ax.set_yticks(range(len(pagadores)))
    ax.set_yticklabels([f"{p}\n{_fmt_n(tabela.loc[p].sum())} sessões\n({_pct(tabela.loc[p].sum() / total_geral * 100)} do total)"
                        for p in pagadores[::-1]], fontsize=11, color=COR_TEXTO)
    ax.set_xlim(0, escala)
    ax.set_ylim(-0.55, len(pagadores) - 0.45)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)

    explicacao = (f"% do total de {_fmt_n(total_geral)} sessões interrompidas no pagamento"
                  if base_pct == "total" else "% dentro do tipo de pagador")
    ax.set_title(f"Nº de sessões interrompidas no pagamento, por código de erro e tipo de pagador ({explicacao})",
                 loc="left", fontsize=10, color=COR_TEXTO_SUAVE, pad=10)
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# Nomes das plataformas para exibição
NOMES_PLATAFORMAS = {
    "app_android": "App Android",
    "app_ios": "App iOS",
    "site_mobile": "Site mobile",
    "site_desktop": "Site desktop",
}


def _abandono_pagamento_por(df: pd.DataFrame, coluna: str, meses_excluir: list = None) -> pd.DataFrame:
    """Taxa de abandono no pagamento por <coluna> e tipo de pagador.

    Base: sessões que chegaram ao pagamento (interrompidas nele + concluídas).
    Devolve uma tabela <coluna> x tipo de pagador com a taxa (%), ordenada da maior
    para a menor taxa do convênio.
    """
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]

    chegaram = df[df["etapa_onde_parou"].isna() | (df["etapa_onde_parou"] == "pagamento_validacao")]
    interrompida = chegaram["etapa_onde_parou"] == "pagamento_validacao"

    taxa = (interrompida.groupby([chegaram[coluna], chegaram["Tipo_Pagador"]]).mean() * 100).round(1)
    tabela = taxa.unstack("Tipo_Pagador").sort_values("Convênio", ascending=False)
    tabela.index.name = coluna
    return tabela


def abandono_pagamento_plataforma(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Taxa de abandono no pagamento por plataforma e tipo de pagador (indicador 2.6)."""
    return _abandono_pagamento_por(df, "Plataforma", meses_excluir)


def abandono_pagamento_categoria(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Taxa de abandono no pagamento por categoria de exame e tipo de pagador (indicador 2.9)."""
    return _abandono_pagamento_por(df, "Categoria_Exame", meses_excluir)


def _grafico_abandono_por(tabela: pd.DataFrame, nomes: dict = None, caminho: str = None):
    """Barras horizontais agrupadas: taxa de abandono no pagamento por categoria da tabela,
    uma barra por tipo de pagador (Convênio em coral, Particular em azul).

    tabela : tabela devolvida por _abandono_pagamento_por() (ou seus atalhos).
    nomes : dicionário opcional para exibir nomes legíveis no eixo y.
    caminho : se informado, salva a imagem.
    """
    nomes = nomes or {}
    pagadores = [p for p in ["Convênio", "Particular"] if p in tabela.columns]
    altura = 0.36
    y_base = list(range(len(tabela)))[::-1]  # primeira linha da tabela no topo

    fig, ax = plt.subplots(figsize=(10, 5))
    for j, pagador in enumerate(pagadores):
        # Convênio em cima, Particular embaixo, dentro de cada grupo
        y = [yb + altura / 2 - j * altura for yb in y_base]
        valores = tabela[pagador]
        ax.barh(y, valores, height=altura - 0.04, color=COR_PAGADOR[pagador], label=pagador)
        for yi, v in zip(y, valores):
            ax.text(v + 0.6, yi, _pct(v), va="center", fontsize=10.5, color=COR_TEXTO)

    ax.set_yticks(y_base)
    ax.set_yticklabels([nomes.get(i, i) for i in tabela.index], fontsize=11, color=COR_TEXTO)
    ax.set_xlim(0, tabela[pagadores].max().max() * 1.15)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="x", labelsize=10, colors=COR_TEXTO_SUAVE, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=COR_VAZIO, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ax.spines.values():
        lado.set_visible(False)

    ax.set_xlabel("Taxa de abandono no pagamento (% das sessões que chegaram ao pagamento)",
                  fontsize=10, color=COR_TEXTO_SUAVE, labelpad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(pagadores), frameon=False,
              fontsize=10.5, handlelength=1.2, handleheight=1.0, borderaxespad=0.3)
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def grafico_abandono_plataforma(tabela: pd.DataFrame, caminho: str = None):
    """Gráfico do indicador 2.6 (ex.: caminho='output/q2_abandono_plataforma.png')."""
    return _grafico_abandono_por(tabela, NOMES_PLATAFORMAS, caminho)


def grafico_abandono_categoria(tabela: pd.DataFrame, caminho: str = None):
    """Gráfico do indicador 2.9 (ex.: caminho='output/q2_abandono_categoria.png')."""
    return _grafico_abandono_por(tabela, caminho=caminho)


def _ordem_versao(versao: str) -> tuple:
    """'5.2.1' -> (5, 2, 1), para ordenar versões cronologicamente."""
    return tuple(int(x) for x in str(versao).split("."))


def abandono_pagamento_versao(df: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Taxa de abandono no pagamento por plataforma, versão do app e tipo de pagador
    (indicador 2.7). Base: sessões de app que chegaram ao pagamento.

    Devolve uma tabela com índice (plataforma, versão) e uma coluna por tipo de pagador.
    """
    if meses_excluir:
        df = df[~df["mes_sessao"].isin(meses_excluir)]

    app = df[df["Plataforma"].str.startswith("app")]
    chegaram = app[app["etapa_onde_parou"].isna() | (app["etapa_onde_parou"] == "pagamento_validacao")]
    interrompida = chegaram["etapa_onde_parou"] == "pagamento_validacao"

    taxa = (interrompida.groupby([chegaram["Plataforma"], chegaram["Versao_App"], chegaram["Tipo_Pagador"]])
            .mean() * 100).round(1)
    tabela = taxa.unstack("Tipo_Pagador")
    ordem = sorted(tabela.index, key=lambda i: (i[0], _ordem_versao(i[1])))
    return tabela.loc[ordem]


def falhas_sdk_versao(pagamento: pd.DataFrame) -> pd.DataFrame:
    """Sessões interrompidas no pagamento com falha do SDK, por plataforma e versão (indicador 2.8).

    pagamento : tabela devolvida por sessoes_pagamento().
    """
    sdk = pagamento[pagamento["codigo"] == "APP_PAG_FALHA_SDK"]
    return pd.crosstab(sdk["Plataforma"], sdk["Versao_App"], margins=True, margins_name="Total")


def grafico_abandono_versao(tabela: pd.DataFrame, caminho: str = None):
    """Barras horizontais agrupadas, um painel por plataforma de app: taxa de abandono no
    pagamento por versão do app, uma barra por tipo de pagador (Convênio coral, Particular azul).

    tabela : tabela devolvida por abandono_pagamento_versao().
    caminho : se informado, salva a imagem (ex.: 'output/q2_abandono_versao.png').
    """
    plataformas = list(dict.fromkeys(tabela.index.get_level_values(0)))
    pagadores = [p for p in ["Convênio", "Particular"] if p in tabela.columns]
    limite = tabela[pagadores].max().max() * 1.18
    altura = 0.36

    fig, eixos = plt.subplots(1, len(plataformas), figsize=(11, 4.2), sharex=True)
    eixos = [eixos] if len(plataformas) == 1 else list(eixos)

    for ax, plataforma in zip(eixos, plataformas):
        dados = tabela.loc[plataforma]
        y_base = list(range(len(dados)))[::-1]  # versão mais antiga no topo
        for j, pagador in enumerate(pagadores):
            y = [yb + altura / 2 - j * altura for yb in y_base]
            ax.barh(y, dados[pagador], height=altura - 0.04, color=COR_PAGADOR[pagador], label=pagador)
            for yi, v in zip(y, dados[pagador]):
                ax.text(v + limite * 0.012, yi, _pct(v), va="center", fontsize=10, color=COR_TEXTO)

        ax.set_yticks(y_base)
        ax.set_yticklabels([f"Versão {v}" for v in dados.index], fontsize=11, color=COR_TEXTO)
        ax.set_xlim(0, limite)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.tick_params(axis="x", labelsize=9.5, colors=COR_TEXTO_SUAVE, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=COR_VAZIO, lw=0.8)
        ax.set_axisbelow(True)
        for lado in ax.spines.values():
            lado.set_visible(False)
        ax.set_title(NOMES_PLATAFORMAS.get(plataforma, plataforma), loc="left",
                     fontsize=12, fontweight="bold", color=COR_TEXTO, pad=8)

    eixos[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=len(pagadores), frameon=False,
                    fontsize=10.5, handlelength=1.2, handleheight=1.0)
    fig.supxlabel("Taxa de abandono no pagamento (% das sessões de app que chegaram ao pagamento)",
                  fontsize=10, color=COR_TEXTO_SUAVE)
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# -----------------------------------------------------------------------------
# Análise de regressão: P(erro | evento de pagamento)
# -----------------------------------------------------------------------------

# Variáveis explicativas (todas categóricas). Codigo_Erro fica de fora de propósito:
# ele só existe quando há erro, então "explicaria" o resultado por construção (vazamento).
FORMULA_REG = (
    "erro ~ C(Tipo_Pagador, Treatment('Particular')) * C(plataforma_versao, Treatment('site_desktop'))"
    " + C(Canal_Aquisicao, Treatment('Orgânico'))"
    " + C(Usuario_Novo, Treatment('Não'))"
    " + C(Modalidade, Treatment('Unidade'))"
    " + C(Categoria_Exame, Treatment('Análises Clínicas'))"
    " + C(UF, Treatment('SP'))"
)


def base_regressao(eventos: pd.DataFrame, meses_excluir: list = None) -> pd.DataFrame:
    """Eventos da etapa de pagamento (base granular), prontos para a regressão.

    eventos : base granular (base_jornada_agendamento_clean.csv), um evento por linha.
    meses_excluir : meses a excluir, no formato de mes_sessao (ex.: ['outubro/2026']).
                    O mês é o do primeiro evento da sessão, como na base agregada.

    Cria:
      - erro : 1 se Status_Evento == 'Erro', 0 caso contrário (variável dependente)
      - plataforma_versao : plataforma + versão do app (ex.: 'app_android_5.2.0');
                            sessões de site ficam só com a plataforma
    """
    ev = eventos.copy()
    inicio = pd.to_datetime(ev.groupby("ID_Sessao")["DataHora_UTC"].transform("min"))
    ev["mes_sessao"] = [f"{MESES_PT[d.month - 1]}/{d.year}" for d in inicio]
    if meses_excluir:
        ev = ev[~ev["mes_sessao"].isin(meses_excluir)]

    pag = ev[ev["Etapa"] == "pagamento_validacao"].copy()
    pag["erro"] = (pag["Status_Evento"] == "Erro").astype(int)
    pag["plataforma_versao"] = pag["Plataforma"].where(
        pag["Versao_App"].isna(), pag["Plataforma"] + "_" + pag["Versao_App"].astype(str))
    for col in ["Canal_Aquisicao", "UF"]:
        pag[col] = pag[col].fillna("Não informado")
    return pag


def _nome_termo(termo: str) -> str:
    """Encurta o nome que o statsmodels dá aos termos, para a tabela ficar legível.
    Ex.: "C(Tipo_Pagador, Treatment('Particular'))[T.Convênio]" -> "Tipo_Pagador: Convênio"."""
    import re
    partes = []
    for p in termo.split(":"):
        m = re.match(r"C\((\w+).*\)\[T\.(.+)\]", p)
        partes.append(f"{m.group(1)}: {m.group(2)}" if m else p)
    return " × ".join(partes)


def roda_reg(eventos: pd.DataFrame, meses_excluir: list = None, alfa: float = 0.05,
             tolerancia_pp: float = 2.0, tipo_tabela: str = "tudo", tabelas_html: str = "off",
             caminho_html: str = "output/regressao_tabelas.html") -> dict:
    """Roda o MQO (modelo de probabilidade linear) e o logit para P(erro | pagamento),
    imprime as duas tabelas e dá um veredito comparando os modelos.

    Ambos usam erros-padrão agrupados por sessão (uma sessão pode ter duas tentativas).

    Comparação (veredito):
      1. Termos sem interação (canal, usuário novo, modalidade, categoria, UF): o coeficiente
         do MQO e o efeito marginal médio do logit devem concordar em sinal e significância.
      2. Efeito do convênio em cada plataforma-versão (o efeito de interesse, que depende da
         interação): diferença média entre a probabilidade prevista com Tipo_Pagador = Convênio
         e com Tipo_Pagador = Particular, mantendo as demais variáveis de cada evento. O efeito
         calculado pelos dois modelos deve diferir no máximo `tolerancia_pp` pontos percentuais.
         (Comparar a probabilidade média prevista por combinação não serviria: com a interação
         completa, ela é igual à observada nos dois modelos, por construção.)
      Se ambos os critérios passam: modelos alinhados, reporta-se o MQO.
      Caso contrário: reporta-se o logit, que respeita os limites de 0 a 100% e captura
      relações não lineares que o MQO aproxima.

    Parâmetros de exibição:
      tipo_tabela : quais termos aparecem nas tabelas do MQO e do logit
        - "tudo" (padrão): todos os termos
        - "5_porcento": só os significantes a 5% (p < 0,05)
        - "5/10_porcento": os significantes a 5% ou a 10% (p < 0,10)
        - "variaveis_insignificantes": só os não significantes a 10% (p >= 0,10)
        O filtro usa o p-valor de cada modelo. A comparação e o veredito sempre aparecem
        completos, porque usam todos os termos.
      tabelas_html : "off" (padrão) imprime as tabelas no console; "on" salva as tabelas
        numa página HTML (caminho_html) e abre no navegador. O veredito sempre sai no console.

    A tabela do logit traz o efeito marginal médio (p.p.) e o odds ratio (exp do coeficiente),
    cada um com erro-padrão, p-valor, IC e significância.

    Retorna um dicionário com as tabelas completas (sem filtro) e o veredito.
    """
    dados = base_regressao(eventos, meses_excluir)
    grupos = {"groups": pd.factorize(dados["ID_Sessao"])[0]}

    mqo = smf.ols(FORMULA_REG, data=dados).fit(cov_type="cluster", cov_kwds=grupos)
    logit = smf.logit(FORMULA_REG, data=dados).fit(cov_type="cluster", cov_kwds=grupos, disp=False)

    # Tabela do MQO (coeficientes já em pontos percentuais)
    ic = mqo.conf_int(alfa)
    tab_mqo = pd.DataFrame({
        "Efeito (p.p.)": mqo.params * 100,
        "Erro-padrão": mqo.bse * 100,
        "p-valor": mqo.pvalues,
        "IC inf.": ic[0] * 100,
        "IC sup.": ic[1] * 100,
    }).round(3)
    tab_mqo.index = [_nome_termo(t) for t in tab_mqo.index]

    # Tabela do logit: efeitos marginais médios (em p.p.), comparáveis ao MQO
    me = logit.get_margeff(at="overall", method="dydx", dummy=True).summary_frame(alpha=alfa)
    tab_logit = pd.DataFrame({
        "Efeito marginal (p.p.)": me["dy/dx"] * 100,
        "Erro-padrão": me["Std. Err."] * 100,
        "p-valor": me["Pr(>|z|)"],
        "IC inf.": me.iloc[:, 4] * 100,
        "IC sup.": me.iloc[:, 5] * 100,
    })
    # Odds ratio = exp(coeficiente); erro-padrão pelo método delta (OR × EP do coeficiente)
    ic_lg = logit.conf_int(alfa)
    tab_or = pd.DataFrame({
        "Odds ratio": np.exp(logit.params),
        "EP (OR)": np.exp(logit.params) * logit.bse,
        "p-valor (OR)": logit.pvalues,
        "OR IC inf.": np.exp(ic_lg[0]),
        "OR IC sup.": np.exp(ic_lg[1]),
    })
    tab_logit = tab_or.join(tab_logit)[list(tab_logit.columns) + list(tab_or.columns)].round(3)
    tab_logit.index = [_nome_termo(t) for t in tab_logit.index]

    # --- Critério 1: sinal e significância dos termos sem interação ---
    termos = [t for t in tab_mqo.index if t != "Intercept" and "×" not in t
              and not t.startswith(("Tipo_Pagador", "plataforma_versao"))]
    sig_mqo = tab_mqo.loc[termos, "p-valor"] < alfa
    sig_logit = tab_logit.loc[termos, "p-valor"] < alfa
    mesmo_sinal = (tab_mqo.loc[termos, "Efeito (p.p.)"] * tab_logit.loc[termos, "Efeito marginal (p.p.)"] >= 0)
    discordantes = [t for t in termos if (sig_mqo[t] != sig_logit[t]) or (sig_mqo[t] and not mesmo_sinal[t])]

    # --- Critério 2: efeito do convênio em cada plataforma-versão (contrafactual) ---
    linhas_efeito = []
    for pv in sorted(dados["plataforma_versao"].unique()):
        base = dados.assign(plataforma_versao=pv)
        conv, part = base.assign(Tipo_Pagador="Convênio"), base.assign(Tipo_Pagador="Particular")
        linhas_efeito.append({
            "plataforma_versao": pv,
            "Efeito convênio MQO (p.p.)": (mqo.predict(conv) - mqo.predict(part)).mean() * 100,
            "Efeito convênio logit (p.p.)": (logit.predict(conv) - logit.predict(part)).mean() * 100,
        })
    efeito_conv = pd.DataFrame(linhas_efeito).set_index("plataforma_versao")
    efeito_conv["diferença (p.p.)"] = (efeito_conv.iloc[:, 0] - efeito_conv.iloc[:, 1]).abs()
    efeito_conv = efeito_conv.round(1)
    maior_dif = efeito_conv["diferença (p.p.)"].max()
    prev_mqo = mqo.predict(dados)
    fora_limites = ((prev_mqo < 0) | (prev_mqo > 1)).mean() * 100

    alinhados = not discordantes and maior_dif <= tolerancia_pp
    if alinhados:
        veredito = "1. Modelos estão alinhados: reporte o MQO."
    else:
        razoes = []
        if discordantes:
            razoes.append(f"{len(discordantes)} termo(s) com sinal ou significância diferentes "
                          f"({', '.join(discordantes)})")
        if maior_dif > tolerancia_pp:
            razoes.append(f"efeito do convênio difere até {maior_dif:.1f} p.p. entre os modelos "
                          f"(tolerância: {tolerancia_pp:.1f} p.p.)")
        veredito = ("2. Modelos destoam, escolha: logit. Razão: " + "; ".join(razoes)
                    + ". O logit respeita os limites de 0 a 100% e captura a não linearidade "
                      "que o MQO aproxima.")

    # --- Filtro das tabelas e coluna de significância ---
    filtros = {
        "tudo": lambda pv: pv == pv,  # sempre True
        "5_porcento": lambda pv: pv < 0.05,
        "5/10_porcento": lambda pv: pv < 0.10,
        "variaveis_insignificantes": lambda pv: pv >= 0.10,
    }
    if tipo_tabela not in filtros:
        raise ValueError(f"tipo_tabela deve ser um de: {', '.join(filtros)}")

    def _prepara(tab):
        # No logit há dois p-valores (efeito marginal e odds ratio): cada um ganha sua coluna de
        # significância, e o filtro usa o menor deles (o intercepto só tem o do odds ratio).
        tab = tab.copy()
        sig = lambda serie: ["5%" if pv < 0.05 else "10%" if pv < 0.10 else "—" for pv in serie]
        tab["Significância"] = sig(tab["p-valor"])
        if "p-valor (OR)" in tab:
            tab["Significância (OR)"] = sig(tab["p-valor (OR)"])
        p_filtro = tab[[c for c in ["p-valor", "p-valor (OR)"] if c in tab]].min(axis=1)
        return tab[filtros[tipo_tabela](p_filtro)]

    mqo_exibir, logit_exibir = _prepara(tab_mqo), _prepara(tab_logit)
    descricao_filtro = {
        "tudo": "todos os termos",
        "5_porcento": "só termos significantes a 5%",
        "5/10_porcento": "só termos significantes a 5% ou 10%",
        "variaveis_insignificantes": "só termos não significantes a 10%",
    }[tipo_tabela]

    cab_mqo = (f"MODELO 1: MQO (probabilidade linear)  |  n = {_fmt_n(mqo.nobs)} eventos de pagamento, "
               f"{_fmt_n(dados['ID_Sessao'].nunique())} sessões  |  R² = {mqo.rsquared:.3f}")
    cab_logit = (f"MODELO 2: LOGIT (efeitos marginais médios em p.p. e odds ratio)  |  "
                 f"pseudo-R² = {logit.prsquared:.3f}")
    nota_mqo = ("Variável dependente: erro no evento de pagamento (1 = erro). "
                f"Erros-padrão agrupados por sessão. Exibindo: {descricao_filtro}.")
    nota_logit = ("Odds ratio = exp(coeficiente), com IC exponenciado e erro-padrão pelo método delta; "
                  "no intercepto, é a chance de erro na categoria base. Os efeitos de termos com "
                  "interação (×) não devem ser lidos isoladamente: veja a tabela de comparação.")
    cab_comp = "COMPARAÇÃO: efeito do convênio (vs. particular) na probabilidade de erro, por plataforma-versão"
    resumo_comp = [
        f"Termos sem interação com sinal ou significância diferentes: {len(discordantes)}",
        f"Maior diferença no efeito do convênio: {maior_dif:.1f} p.p. (tolerância: {tolerancia_pp:.1f} p.p.)",
        f"Previsões do MQO fora de 0–100%: {fora_limites:.1f}% dos eventos",
    ]
    vazio = "(nenhum termo atende ao filtro)"

    linha = "=" * 100
    if str(tabelas_html).lower() in ("on", "true", "1"):
        _salva_html_reg(caminho_html, [
            (cab_mqo, nota_mqo, mqo_exibir),
            (cab_logit, nota_logit, logit_exibir),
            (cab_comp, None, efeito_conv),
        ], resumo_comp, veredito, vazio)
        print(linha)
        print(f"Tabelas salvas em {caminho_html} e abertas no navegador ({descricao_filtro}).")
        print("VEREDITO:", veredito)
        print(linha)
    else:
        pd.set_option("display.width", 300)
        pd.set_option("display.max_rows", 100)
        for cab, nota, tab in [(cab_mqo, nota_mqo, mqo_exibir), (cab_logit, nota_logit, logit_exibir)]:
            print(linha); print(cab); print(nota); print(linha)
            print(tab.to_string(na_rep="—") if len(tab) else vazio)
            print()
        print(linha); print(cab_comp); print(linha)
        print(efeito_conv.to_string())
        print()
        print("\n".join(resumo_comp))
        print()
        print("VEREDITO:", veredito)
        print(linha)

    return {"mqo": tab_mqo, "logit": tab_logit, "efeito_convenio": efeito_conv, "veredito": veredito,
            "modelos": {"mqo": mqo, "logit": logit}, "dados": dados}


def _salva_html_reg(caminho: str, blocos: list, resumo: list, veredito: str, vazio: str):
    """Monta uma página HTML com as tabelas da regressão e abre no navegador."""
    import html
    import os
    import webbrowser

    estilo = f"""
    body {{ font-family: Arial, sans-serif; color: {COR_TEXTO}; margin: 32px; max-width: 1100px; }}
    h2 {{ font-size: 16px; margin: 32px 0 4px; }}
    p.nota {{ color: {COR_TEXTO_SUAVE}; font-size: 13px; margin: 0 0 10px; }}
    table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
    th, td {{ padding: 6px 10px; border-bottom: 1px solid {COR_VAZIO}; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    thead th {{ background: {COR_DESTAQUE}; color: white; }}
    tr:hover td {{ background: #F4F7F9; }}
    .veredito {{ margin-top: 28px; padding: 14px 16px; background: #EEF4F7; border-radius: 6px; font-weight: bold; }}
    ul {{ font-size: 13px; color: {COR_TEXTO_SUAVE}; }}
    """
    partes = [f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
              f"<title>Regressão: erro no pagamento</title><style>{estilo}</style></head><body>",
              "<h1 style='font-size:20px'>Regressão: probabilidade de erro no pagamento</h1>"]
    for cab, nota, tab in blocos:
        partes.append(f"<h2>{html.escape(cab)}</h2>")
        if nota:
            partes.append(f"<p class='nota'>{html.escape(nota)}</p>")
        partes.append(tab.to_html(border=0, na_rep="—", float_format=lambda v: f"{v:.3f}") if len(tab)
                      else f"<p class='nota'>{vazio}</p>")
    partes.append("<ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in resumo) + "</ul>")
    partes.append(f"<div class='veredito'>VEREDITO: {html.escape(veredito)}</div></body></html>")

    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("".join(partes))
    from pathlib import Path
    webbrowser.open(Path(caminho).resolve().as_uri())  # as_uri() codifica espaços no caminho


# Categoria de referência de cada variável com interação no modelo (a mesma de FORMULA_REG)
REFERENCIAS_REG = {"Tipo_Pagador": "Particular", "plataforma_versao": "site_desktop"}
NOMES_PLATAFORMA_VERSAO = {
    "app_android_5.1.4": "App Android 5.1.4", "app_android_5.2.0": "App Android 5.2.0",
    "app_android_5.2.1": "App Android 5.2.1", "app_ios_5.1.4": "App iOS 5.1.4",
    "app_ios_5.2.0": "App iOS 5.2.0", "app_ios_5.2.1": "App iOS 5.2.1",
    "site_mobile": "Site mobile", "site_desktop": "Site desktop",
}


def grafico_efeito_reg(resultado: dict, variavel: str, nivel: str, modelo: str = "mqo",
                       caminho: str = None):
    """Reta do efeito de um coeficiente: probabilidade de erro no pagamento prevista pelo modelo
    na categoria de referência e na categoria de interesse.

    Eixo x: categoria de referência -> categoria de interesse (`nivel`).
    Eixo y: probabilidade de erro prevista. A reta sobe ou desce conforme o efeito.

    Como o modelo tem a interação Tipo_Pagador × plataforma_versao, a outra variável da
    interação fica na sua categoria de referência (Particular ou site desktop). Assim, a
    inclinação da reta é exatamente o coeficiente do MQO. As demais variáveis (canal, UF etc.)
    ficam com os valores observados de cada evento, e a probabilidade é a média prevista.

    resultado : dicionário devolvido por roda_reg().
    variavel : 'Tipo_Pagador' ou 'plataforma_versao'.
    nivel : categoria de interesse (ex.: 'Convênio' ou 'app_android_5.2.0').
    modelo : 'mqo' (padrão) ou 'logit'.
    caminho : se informado, salva a imagem.
    """
    if variavel not in REFERENCIAS_REG:
        raise ValueError(f"variavel deve ser uma de: {', '.join(REFERENCIAS_REG)}")
    dados = resultado["dados"]
    reg = resultado["modelos"][modelo]
    referencia = REFERENCIAS_REG[variavel]
    outra = "plataforma_versao" if variavel == "Tipo_Pagador" else "Tipo_Pagador"
    fixa = REFERENCIAS_REG[outra]
    nome = lambda v: NOMES_PLATAFORMA_VERSAO.get(v, v)

    # Probabilidade média prevista nas duas categorias, com a outra variável na referência
    base = dados.assign(**{outra: fixa})
    prev = [reg.predict(base.assign(**{variavel: x})).mean() * 100 for x in (referencia, nivel)]
    efeito = prev[1] - prev[0]

    # Cor: a do pagador envolvido (Convênio coral; para plataforma, o pagador fixo = Particular, azul)
    pagador = nivel if variavel == "Tipo_Pagador" else fixa
    cor = COR_PAGADOR.get(pagador, COR_TEXTO)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], prev, color=cor, lw=3, marker="o", markersize=10, zorder=3)
    for xi, v in zip([0, 1], prev):
        ax.text(xi, v + 2.2, _pct(v), ha="center", va="bottom", fontsize=12, fontweight="bold", color=COR_TEXTO)

    # Efeito anotado no meio da reta
    sinal = "+" if efeito >= 0 else "−"
    efeito_txt = f"{abs(efeito):.1f}".replace(".", ",")
    ax.text(0.5, (prev[0] + prev[1]) / 2, f"  {sinal}{efeito_txt} p.p.", ha="left",
            va="top" if efeito >= 0 else "bottom", fontsize=13, fontweight="bold", color=cor)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{nome(referencia)}\n(referência)", nome(nivel)], fontsize=12, color=COR_TEXTO)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, max(60, max(prev) * 1.25))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", labelsize=10, colors=COR_TEXTO_SUAVE, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=COR_VAZIO, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ax.spines.values():
        lado.set_visible(False)

    condicao = f"para o pagador {fixa.lower()}" if outra == "Tipo_Pagador" else f"no {nome(fixa).lower()}"
    ax.set_title(f"Probabilidade de erro no pagamento prevista ({modelo.upper()}), {condicao}",
                 loc="left", fontsize=10, color=COR_TEXTO_SUAVE, pad=12)
    fig.tight_layout()

    if caminho:
        fig.savefig(caminho, dpi=200, bbox_inches="tight", facecolor="white")
    return fig
