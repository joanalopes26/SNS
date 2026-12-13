"""Dashboard do projeto de Visualização de Dados sobre o SNS."""

import unicodedata
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sns_analise import (
    MES_CIRURGIA, REGIOES, coordenadas_instituicoes, demora_agregada, evolucao_cirurgia,
    fluxos_mensais, grafico_bimestres, grafico_demografia, grafico_fluxos,
    mapa_pontos, mapa_regional, normalizar_regiao,
)

st.set_page_config(page_title="SNS — Assimetrias Regionais", layout="wide")

st.markdown("""
<style>
    /* Header */
    .main-header {
        font-size: 0.75rem;
        color: inherit;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 0;
    }
    .main-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E1B4B;
        margin-top: 0;
    }

    /* KPI cards */
    .kpi-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #6B21A8;
        font-weight: 600;
        margin-bottom: 2px;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E1B4B;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #9CA3AF;
    }

    /* Section headers */
    .section-tag {
        display: inline-block;
        background: #6B21A8;
        color: white;
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        padding: 3px 10px;
        border-radius: 4px;
        margin-right: 8px;
    }
    .section-question {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1E1B4B;
        display: inline;
    }

    /* Chart cards */
    .chart-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
    }
    .chart-title {
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #6B21A8;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .chart-subtitle {
        font-size: 0.85rem;
        color: #374151;
        font-weight: 600;
        margin-bottom: 8px;
    }

    /* Conclusions */
    .conclusion-card {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
    }
    .conclusion-p1a { background: #F3E8FF; border-left: 4px solid #6B21A8; }
    .conclusion-p1b { background: #F3E8FF; border-left: 4px solid #A855F7; }
    .conclusion-p2a { background: #F3E8FF; border-left: 4px solid #C084FC; }
    .conclusion-tag {
        font-size: 0.6rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 700;
        color: #6B21A8;
    }
    .conclusion-text {
        font-size: 0.82rem;
        color: #374151;
        margin-top: 4px;
    }

    .block-container { padding-top: 3.75rem; }
    div[data-testid="stMetric"] { background: #F5F3FF; color: #1E1B4B; border: 1px solid #A78BFA; border-radius: 12px; padding: 12px; }
    div[data-testid="stMetric"] * { color: #1E1B4B !important; }
    div[data-testid="stMetricLabel"] p { white-space: normal; }
</style>
""", unsafe_allow_html=True)



PASTA = Path(__file__).resolve().parent / "data" / "prepared"
CORES = dict(zip(REGIOES, ["#3383E5", "#EF6345", "#0CA984", "#9C61E1", "#D98A29"]))
CORES_LEGENDA = dict(zip(REGIOES, ["blue", "red", "green", "violet", "orange"]))
TODAS = "Todas"
CHAVES_REGIAO = ("regiao_urgencias", "regiao_evolucao", "regiao_mapa_cirurgia", "regiao_ranking")


def aplicar_regiao_global(origem_key: str) -> None:
    valor = st.session_state.get(origem_key, TODAS)
    if isinstance(valor, list):
        regiao = valor[0] if len(valor) == 1 else TODAS
    else:
        regiao = valor
    for k in CHAVES_REGIAO:
        if k == "regiao_evolucao":
            st.session_state[k] = [] if regiao == TODAS else [regiao]
        else:
            st.session_state[k] = regiao
    st.session_state["instituicao_ranking"] = TODAS


def selecionar_regiao_scatter(chave_scatter: str, chave_regiao: str, regioes: list[str]) -> None:
    pontos = st.session_state.get(chave_scatter, {}).get("selection", {}).get("points", [])
    if not pontos:
        return
    regiao = pontos[0].get("hovertext")
    if regiao in regioes:
        st.session_state[chave_regiao] = regiao


def selecionar_instituicao_scatter(chave_scatter: str, opcoes: list[str]) -> None:
    pontos = st.session_state.get(chave_scatter, {}).get("selection", {}).get("points", [])
    if not pontos:
        return
    nome = pontos[0].get("hovertext")
    if nome in opcoes:
        st.session_state["instituicao_ranking"] = nome


@st.cache_data(show_spinner=False)
def ler_csv(caminho, versao):
    dados = pd.read_csv(caminho)
    if "data_parsed" in dados:
        dados["data_parsed"] = pd.to_datetime(dados["data_parsed"], errors="raise")
    return dados


def carregar(nome):
    caminho = PASTA / f"{nome}.csv"
    if not caminho.is_file():
        st.error(f"Falta {caminho.name}. Executa todas as células do notebook para gerar os dados.")
        st.stop()
    return ler_csv(caminho, caminho.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def ler_coordenadas(caminho, versao):
    colunas = ["tempo", "regiao", "instituicao", "localizacao_geografica"]
    return coordenadas_instituicoes(pd.read_csv(caminho, sep=";", usecols=colunas))


def juntar_coordenadas(dados, nome):
    caminho = PASTA.parent / "raw" / f"{nome}.csv"
    if not caminho.is_file():
        return dados.assign(lat=float("nan"), lon=float("nan"))
    coordenadas = ler_coordenadas(caminho, caminho.stat().st_mtime_ns)
    return dados.merge(coordenadas, on=["regiao_norm", "instituicao"], how="left", validate="one_to_one")


def selecionar_regiao_mapa(chave_mapa, chave_regiao, regioes):
    pontos = st.session_state[chave_mapa]["selection"]["points"]
    if pontos and pontos[0]["customdata"][0] in regioes:
        st.session_state[chave_regiao] = pontos[0]["customdata"][0]


def mostrar_mapa(regional, unidades, valor, rotulo, chave_regiao, regioes, *,
                 valor_unidades=None, hover_regional=None, hover_unidades=None):
    regiao = st.session_state.get(chave_regiao)
    if regiao not in regioes:
        chave_mapa = f"{chave_regiao}_mapa"
        fig = mapa_regional(regional, valor, rotulo, hover=hover_regional)
        st.plotly_chart(
            fig, key=chave_mapa, width="stretch", selection_mode="points",
            on_select=lambda: selecionar_regiao_mapa(chave_mapa, chave_regiao, regioes),
        )
        return

    unidades = unidades[unidades["regiao_norm"].eq(regiao)]
    localizadas = unidades.dropna(subset=["lat", "lon"])
    if localizadas.empty:
        st.info("Sem instituições georreferenciadas para esta região no período selecionado.")
        return
    fig = mapa_pontos(
        localizadas, valor_unidades, rotulo, nome="instituicao",
        hover=hover_unidades, aproximar=True,
    )
    st.plotly_chart(fig, key=f"{chave_regiao}_unidades_{regiao}", width="stretch")
    por_localizar = len(unidades) - len(localizadas)
    nota = f" · {por_localizar} sem coordenadas" if por_localizar else ""
    st.caption(f"{regiao} · {len(localizadas)} no mapa{nota}")


def normalizar_pesquisa(texto):
    normalizado = unicodedata.normalize("NFKD", texto.casefold())
    sem_acentos = "".join(letra for letra in normalizado if not unicodedata.combining(letra))
    return " ".join("".join(letra if letra.isalnum() else " " for letra in sem_acentos).split())


sns24 = carregar("sns24_12m")
urgencias = carregar("urgencias_12m")
cirurgia = carregar("cirurgia_periodo")
demografia = carregar("demografia_tempos_espera")
demografia["regiao_norm"] = normalizar_regiao(demografia["ars"])

st.markdown('<p class="main-header">Visualização de Dados 2026/2027 · SNS</p>', unsafe_allow_html=True)
st.title("Assimetrias regionais na capacidade de resposta do SNS")

fluxos = fluxos_mensais(sns24, urgencias)
comparacao_nacional = fluxos.dropna().reset_index()
medidas_nacional = comparacao_nacional[["chamadas_transferidas", "total_urgencias"]]
pearson_nacional = (
    medidas_nacional.corr().iloc[0, 1]
    if len(comparacao_nacional) >= 3 and medidas_nacional.nunique().min() > 1
    else float("nan")
)
cirurgia_agosto = cirurgia[cirurgia["data_parsed"].eq(MES_CIRURGIA)]
demora_global = cirurgia_agosto["n_dias"].sum() / cirurgia_agosto["n_episodios"].sum()
k1, k2, k3 = st.columns(3)
k1.metric("Atendimentos nas urgências", f"{fluxos['total_urgencias'].sum(min_count=1):,.0f}".replace(",", " "))
k2.metric("Demora pré-operatória global", f"{demora_global:.2f} dias".replace(".", ","))
k3.metric("Regiões com série completa", len(demografia), help="Cobertura diária da série de espera nas urgências.")

st.header("1A · Transferências e atendimentos nas urgências")
st.caption("Setembro de 2025 a agosto de 2026. A comparação usa os totais nacionais. "
           "Os atendimentos mensais são obtidos por diferença entre acumulados consecutivos.")
meses_fluxos = list(fluxos.index)
col_slider, _ = st.columns([1, 1.4])
inicio_fluxo, fim_fluxo = col_slider.select_slider(
    "Intervalo de meses (fluxos)",
    options=meses_fluxos,
    value=(meses_fluxos[0], meses_fluxos[-1]),
    format_func=lambda data: pd.Timestamp(data).strftime("%Y-%m"),
    key="intervalo_fluxos",
)
fluxos_vista = fluxos.loc[inicio_fluxo:fim_fluxo]
comparacao_vista = fluxos_vista.dropna().reset_index()

esquerda, direita = st.columns(2)
with esquerda:
    st.plotly_chart(grafico_fluxos(fluxos_vista), width="stretch")
with direita:
    medidas_vista = comparacao_vista[["chamadas_transferidas", "total_urgencias"]]
    if len(comparacao_vista) >= 3 and medidas_vista.nunique().min() > 1:
        fig = px.scatter(comparacao_vista, x="chamadas_transferidas", y="total_urgencias",
                         trendline="ols", hover_data={"Mês": "|%Y-%m"}, template="plotly_white",
                         labels={"chamadas_transferidas": "Transferências CODU → SNS 24",
                                 "total_urgencias": "Atendimentos nas urgências"})
        st.plotly_chart(fig, width="stretch")
        pearson_vista = medidas_vista.corr().iloc[0, 1]
        spearman_vista = medidas_vista.corr(method="spearman").iloc[0, 1]
        st.caption(f"Cada ponto é um mês. Pearson {pearson_vista:.2f} e Spearman {spearman_vista:.2f} "
                   f"em {len(comparacao_vista)} meses. São medidas de associação.")
    else:
        st.info("Seleciona pelo menos 3 meses com variação para calcular a correlação e a linha de tendência.")

st.subheader("Atendimentos de urgência geral por região")
c_u_sel, c_u_btn = st.columns([3, 1], vertical_alignment="bottom")
regiao_urgencias = c_u_sel.selectbox("Região no mapa de calor", [TODAS, *REGIOES], key="regiao_urgencias")
c_u_btn.button(
    "Aplicar a tudo",
    key="aplicar_regiao_urgencias",
    on_click=aplicar_regiao_global,
    args=("regiao_urgencias",),
    type="secondary",
)
urgencias_vista = urgencias if regiao_urgencias == TODAS else urgencias[urgencias["regiao_norm"].eq(regiao_urgencias)]
modo_heatmap = st.radio(
    "Escala do mapa de calor",
    ["Volume absoluto", "Variação vs. média regional (%)"],
    horizontal=True,
    key="modo_heatmap",
)
st.plotly_chart(
    grafico_bimestres(
        urgencias_vista,
        {"urgencias_geral": "Geral"},
        relativo=(modo_heatmap != "Volume absoluto"),
    ),
    width="stretch",
)
st.caption("Cada coluna começa no primeiro mês do bimestre. Mantém-se apenas a Urgência Geral por ser a única "
           "com cobertura institucional completa (100%); Pediátrica, Obstétrica e Psiquiátrica foram omitidas "
           "devido à falta de dados em várias instituições/regiões, impossibilitando conclusões fiáveis. "
           "No modo relativo, cada célula mostra o desvio percentual face à média da própria região, "
           "evidenciando a sazonalidade em regiões de menor volume.")

st.header("1B · Envelhecimento e tempos de espera")
st.caption("Censos 2021 e espera de dezembro de 2025 a novembro de 2026. "
           "O Algarve ficou fora da comparação por cobertura insuficiente.")
metrica_demo = st.radio(
    "Estatística de síntese (demografia e espera)",
    ["Média", "Mediana"],
    horizontal=True,
    key="metrica_demo",
)
if metrica_demo == "Mediana":
    col_env, col_esp, rot_esp, modo_demo = "mediana_envelhecimento", "mediana_espera", "Espera mediana (min)", "mediana"
else:
    col_env, col_esp, rot_esp, modo_demo = "indice_envelhecimento_medio", "tempo_espera_min", "Espera média (min)", "media"

regioes_demo = [regiao for regiao in REGIOES if regiao in demografia["regiao_norm"].values]
regiao_demo = st.segmented_control(
    "Legenda · Região de saúde", [TODAS, *regioes_demo], default=TODAS, key="regiao_demo",
    format_func=lambda regiao: f":{CORES_LEGENDA[regiao]}[●] {regiao}" if regiao != TODAS else regiao,
)
esquerda, direita = st.columns(2)
with esquerda:
    if regiao_demo in regioes_demo:
        espera = carregar("tempos_espera_comparaveis")
        espera = espera[normalizar_regiao(espera["ars"]).eq(regiao_demo)].assign(
            mes=lambda dados: pd.to_datetime(dados["mes"])
        ).sort_values("mes")
        fig = px.line(
            espera, x="mes", y=col_esp, markers=True, template="plotly_white",
            color_discrete_sequence=[CORES[regiao_demo]], labels={"mes": "Mês", col_esp: rot_esp},
            hover_data={col_esp: ":.1f", "dias_disponiveis": True},
        ).update_xaxes(tickformat="%m/%Y", nticks=6).update_layout(
            height=370, margin=dict(t=14, b=24, l=8, r=8),
        )
        st.subheader(f"Espera nas urgências · {regiao_demo}", anchor=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("A monitorização histórica publica este indicador por região. O mapa localiza as instituições de urgência da zona.")
    else:
        st.subheader("Envelhecimento e espera por região", anchor=False)
        fig = grafico_demografia(demografia, metrica=modo_demo, cores=CORES).update_layout(
            showlegend=False, height=370, margin=dict(t=14, b=24, l=8, r=8),
        )
        st.plotly_chart(
            fig, key="scatter_demografia", width="stretch", selection_mode="points",
            on_select=lambda: selecionar_regiao_scatter("scatter_demografia", "regiao_demo", regioes_demo),
        )
        st.caption("Escolhe uma região na legenda para ver a evolução mensal da espera.")
with direita:
    st.subheader("Mapa das urgências", anchor=False)
    if regiao_demo not in regioes_demo:
        st.caption("Clica numa região do mapa para aproximar e localizar as instituições.")
    mostrar_mapa(
        demografia, juntar_coordenadas(
            urgencias[["instituicao", "regiao_norm"]].drop_duplicates(),
            "atendimentos-por-tipo-de-urgencia-hospitalar-link",
        ),
        col_esp, rot_esp, "regiao_demo", regioes_demo,
        hover_regional={col_env: ":.1f", "minimo_y": ":.1f", "maximo_y": ":.1f", "ars": False},
    )
medidas_demografia = demografia[[col_env, col_esp]]
pearson_demografia = medidas_demografia.corr().iloc[0, 1]
spearman_demografia = medidas_demografia.corr(method="spearman").iloc[0, 1]
st.caption(f"Estatística ativa: {metrica_demo}. No conjunto das quatro regiões, Pearson = {pearson_demografia:.2f} "
           f"e Spearman = {spearman_demografia:.2f}. As observações municipais e diárias têm pesos iguais.")

st.header("2 · Demora pré-operatória")
st.caption("A demora é o número total de dias de internamento antes da cirurgia dividido pelos episódios elegíveis. "
           "Os valores são acumulados desde janeiro.")
meses = sorted(cirurgia.loc[cirurgia["data_parsed"].dt.year.eq(2026), "data_parsed"].unique())
mes_cirurgia = st.selectbox(
    "Acumulado cirúrgico até", meses, index=len(meses) - 1,
    format_func=lambda data: pd.Timestamp(data).strftime("%Y-%m"), key="mes_cirurgia",
)
cirurgia_mes_nac = cirurgia[cirurgia["data_parsed"].eq(mes_cirurgia)]
ep_nac = cirurgia_mes_nac["n_episodios"].sum()
ref_nacional = cirurgia_mes_nac["n_dias"].sum() / ep_nac if ep_nac > 0 else float("nan")
demora_regional = demora_agregada(cirurgia_mes_nac, "regiao_norm").dropna(subset=["demora_media"])
hospitais_mes = demora_agregada(cirurgia_mes_nac, ["instituicao", "regiao_norm"])

esquerda, direita = st.columns(2)
with esquerda:
    st.subheader("Evolução da demora", anchor=False)
    c_e_sel, c_e_btn = st.columns([3, 1.2], vertical_alignment="bottom")
    regiao_evolucao = c_e_sel.multiselect(
        "Regiões na evolução (vazio = todas)", REGIOES, default=[], key="regiao_evolucao",
    )
    c_e_btn.button(
        "Aplicar a tudo",
        key="aplicar_regiao_evolucao",
        on_click=aplicar_regiao_global,
        args=("regiao_evolucao",),
        type="secondary",
    )
    cirurgia_vista = cirurgia
    if regiao_evolucao:
        cirurgia_vista = cirurgia[cirurgia["regiao_norm"].isin(regiao_evolucao)]
        if len(regiao_evolucao) == 1:
            instituicoes = sorted(cirurgia_vista["instituicao"].unique())
            foco_evolucao = st.selectbox(
                "Instituição da evolução", [TODAS, *instituicoes], key=f"evolucao_{regiao_evolucao[0]}",
            )
            if foco_evolucao != TODAS:
                cirurgia_vista = cirurgia_vista[cirurgia_vista["instituicao"].eq(foco_evolucao)]
    anos = st.segmented_control(
        "Anos em comparação", [2025, 2026], selection_mode="multi", default=[2025, 2026],
        format_func=str, key="anos_cirurgia",
    )
    if anos:
        fig = evolucao_cirurgia(cirurgia_vista, mes_cirurgia.month, anos=anos, cores=CORES)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Seleciona pelo menos um ano para ver a evolução.")
with direita:
    st.subheader(f"Mapa da demora · {mes_cirurgia:%Y-%m}", anchor=False)
    regioes_mapa = [regiao for regiao in REGIOES if regiao in demora_regional["regiao_norm"].values]
    if regioes_mapa:
        c_m_sel, c_m_btn = st.columns([3, 1.2], vertical_alignment="bottom")
        regiao_mapa = c_m_sel.selectbox("Região do mapa cirúrgico", [TODAS, *regioes_mapa], key="regiao_mapa_cirurgia")
        c_m_btn.button(
            "Aplicar a tudo",
            key="aplicar_regiao_mapa_cirurgia",
            on_click=aplicar_regiao_global,
            args=("regiao_mapa_cirurgia",),
            type="secondary",
        )
        if regiao_mapa == TODAS:
            st.caption("Clica numa região para ver a demora de cada instituição.")
        mostrar_mapa(
            demora_regional,
            juntar_coordenadas(hospitais_mes, "demora-media-antes-da-cirurgia"),
            "demora_media", "Demora (dias)", "regiao_mapa_cirurgia", regioes_mapa,
            valor_unidades="demora_media", hover_unidades={"n_episodios": ":,.0f", "n_dias": False},
        )
    else:
        st.info("Sem episódios elegíveis no período selecionado.")

st.subheader("Comparação por instituição")
c_regiao, c_btn_rank, c_nome = st.columns([1.4, 0.8, 2], vertical_alignment="bottom")
regiao_ranking = c_regiao.selectbox("Zona das instituições", [TODAS, *REGIOES], key="regiao_ranking")
c_btn_rank.button(
    "Aplicar a tudo",
    key="aplicar_regiao_ranking",
    on_click=aplicar_regiao_global,
    args=("regiao_ranking",),
    type="secondary",
)
hospitais_contexto = hospitais_mes.dropna(subset=["demora_media"])
if regiao_ranking != TODAS:
    hospitais_contexto = hospitais_contexto[hospitais_contexto["regiao_norm"].eq(regiao_ranking)]
opcoes_instituicao = [TODAS, *sorted(hospitais_contexto["instituicao"].unique())]
instituicao = c_nome.selectbox(
    "Instituição",
    opcoes_instituicao,
    key="instituicao_ranking",
)
ranking = hospitais_contexto if instituicao == TODAS else hospitais_contexto[hospitais_contexto["instituicao"].eq(instituicao)]

rotulos = {"regiao_norm": "Região de saúde", "demora_media": "Demora (dias)", "n_episodios": "Episódios"}

if not ranking.empty:
    c_ord, c_top = st.columns([2, 1])
    ordem = c_ord.radio("Ordenar instituições", ["Maiores demoras", "Menores demoras"], horizontal=True, key="ordem_cirurgia")
    if len(ranking) > 1:
        top_n = c_top.slider(
            "Número de instituições",
            min_value=1,
            max_value=min(15, len(ranking)),
            value=min(5, len(ranking)),
            key="top_n_cirurgia",
        )
    else:
        top_n = len(ranking)
    ranking_ordenado = ranking.sort_values(
        ["demora_media", "instituicao"], ascending=[ordem == "Menores demoras", True],
    ).head(top_n)
    st.caption(f"A mostrar {len(ranking_ordenado)} de {len(ranking)} instituições.")
    st.dataframe(
        ranking_ordenado.rename(columns={"instituicao": "Instituição", "n_dias": "Dias acumulados", **rotulos}),
        hide_index=True, width="stretch",
        column_config={"Demora (dias)": st.column_config.NumberColumn(format="%.2f")},
    )
else:
    st.info("Nenhuma instituição encontrada para a zona e pesquisa selecionadas.")

if not hospitais_contexto.empty:
    st.subheader("Distribuição da demora e relação com o volume")
    c_ref, c_ols, c_rot, c_ep = st.columns([1.2, 0.8, 0.9, 1.1])
    mostrar_ref = c_ref.checkbox(
        "Linha de referência (média nacional)", value=True, key="ref_cirurgia",
    )
    mostrar_ols = c_ols.checkbox("Linha de tendência (OLS)", value=False, key="ols_cirurgia")
    mostrar_rotulos = c_rot.checkbox("Rótulos nos extremos", value=False, key="rotulos_cirurgia")
    max_ep = int(hospitais_contexto["n_episodios"].max() // 2)
    if len(hospitais_contexto) > 1 and max_ep >= 100:
        min_ep = c_ep.slider(
            "Episódios mínimos (dispersão)", 0, max_ep, 0, step=100, key="min_episodios_cirurgia",
        )
    else:
        min_ep = 0
    hosp_scat = hospitais_contexto[hospitais_contexto["n_episodios"].ge(min_ep)]

    esquerda, direita = st.columns(2)
    fig_box = px.box(
        hospitais_contexto, x="regiao_norm", y="demora_media", points="outliers",
        hover_name="instituicao", template="plotly_white", labels=rotulos,
    )
    usar_ols = mostrar_ols and len(hosp_scat) >= 3 and hosp_scat[["n_episodios", "demora_media"]].nunique().min() > 1
    fig_scat = px.scatter(
        hosp_scat, x="n_episodios", y="demora_media", color="regiao_norm",
        hover_name="instituicao", template="plotly_white", labels=rotulos,
        color_discrete_map=CORES, trendline="ols" if usar_ols else None,
    )
    fig_scat.update_layout(legend=dict(orientation="h", x=0, y=-0.26, title_text=""))
    if mostrar_rotulos and not hosp_scat.empty:
        extremos = pd.concat([
            hosp_scat.nlargest(3, "demora_media"),
            hosp_scat.nsmallest(3, "demora_media"),
            hosp_scat.nlargest(1, "n_episodios"),
        ]).drop_duplicates(subset=["instituicao"])
        fig_scat.add_trace(go.Scatter(
            x=extremos["n_episodios"], y=extremos["demora_media"],
            mode="text", text=extremos["instituicao"].str.replace("Unidade Local de Saúde ", "ULS ").str.replace(", EPE", ""),
            textposition="top center", textfont=dict(size=10, color="#334155"),
            showlegend=False, hoverinfo="skip",
        ))
    if instituicao != TODAS:
        foco = ranking.iloc[0]
        marcador = dict(color="#DC2626", size=14, symbol="diamond", line=dict(color="white", width=1.5))
        fig_box.add_trace(go.Scatter(
            x=[foco["regiao_norm"]], y=[foco["demora_media"]], mode="markers",
            marker=marcador, showlegend=False, text=[instituicao],
            hovertemplate="%{text}<br>Demora: %{y:.2f} dias<extra></extra>",
        ))
        if foco["n_episodios"] >= min_ep:
            fig_scat.add_trace(go.Scatter(
                x=[foco["n_episodios"]], y=[foco["demora_media"]], mode="markers",
                marker=marcador, showlegend=False, text=[instituicao],
                hovertemplate="%{text}<br>Demora: %{y:.2f} dias<extra></extra>",
            ))

    for fig in (fig_box, fig_scat):
        fig.update_layout(height=390, margin=dict(t=24, b=62, l=12, r=12))
        if mostrar_ref and pd.notna(ref_nacional):
            fig.add_hline(
                y=ref_nacional, line_dash="dot", line_color="#A26AE9",
                annotation_text=f"Média nacional: {ref_nacional:.2f} d", annotation_position="top right",
            )
    esquerda.plotly_chart(fig_box, width="stretch")
    direita.plotly_chart(
        fig_scat, key="scatter_cirurgia", width="stretch", selection_mode="points",
        on_select=lambda: selecionar_instituicao_scatter("scatter_cirurgia", opcoes_instituicao),
    )
    st.caption("Cada instituição tem o mesmo peso no boxplot. Uma pesquisa com um único resultado destaca essa instituição com um diamante.")
    if len(hosp_scat) >= 3 and hosp_scat[["n_episodios", "demora_media"]].nunique().min() > 1:
        associacao = hosp_scat["n_episodios"].corr(hosp_scat["demora_media"])
        st.caption(f"Pearson = {associacao:.2f} entre volume e demora, em {len(hosp_scat)} instituições.")

with st.expander("Fontes, cobertura e limites da interpretação"):
    st.markdown("""
    - [Transferências CODU → SNS 24](https://transparencia.sns.gov.pt/explore/dataset/sns24/)
    - [Urgências por instituição](https://transparencia.sns.gov.pt/explore/dataset/atendimentos-por-tipo-de-urgencia-hospitalar-link/)
    - [Monitorização sazonal](https://transparencia.sns.gov.pt/explore/dataset/monitorizacao-sazonal-csh/)
    - [Demora antes da cirurgia](https://transparencia.sns.gov.pt/explore/dataset/demora-media-antes-da-cirurgia/)
    - INE, Censos 2021: índice de envelhecimento = pessoas de 65+ anos por 100 pessoas de 0–14 anos.

    As contagens de urgências não estão ajustadas à população. As comparações cirúrgicas
    não ajustam a complexidade clínica. As correspondências municipais complementares
    com as regiões de saúde têm validação estrutural, não validação individual integral.
    O notebook documenta a preparação e as limitações. Os CSV guardados permitem usar
    o dashboard sem ligação ao portal; as bases dos mapas requerem Internet.
    """)
