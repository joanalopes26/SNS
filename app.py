"""Dashboard do projeto de Visualização de Dados sobre o SNS."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sns_analise import (
    MES_CIRURGIA, REGIOES, demora_agregada, evolucao_cirurgia,
    fluxos_mensais, grafico_bimestres, grafico_demografia, grafico_fluxos,
    mapa_regional, normalizar_regiao,
)

st.set_page_config(page_title="SNS — Assimetrias Regionais", layout="wide")

st.markdown("""
<style>
    /* Header */
    .main-header {
        font-size: 0.75rem;
        color: #6B21A8;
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

    /* Hide default streamlit padding */
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] { background: #F5F3FF; color: #1E1B4B; border: 1px solid #A78BFA; border-radius: 12px; padding: 12px; }
    div[data-testid="stMetric"] * { color: #1E1B4B !important; }
    div[data-testid="stMetricLabel"] { white-space: normal; }
</style>
""", unsafe_allow_html=True)



PASTA = Path(__file__).resolve().parent / "data" / "prepared"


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


sns24 = carregar("sns24_12m")
urgencias = carregar("urgencias_12m")
cirurgia = carregar("cirurgia_periodo")
demografia = carregar("demografia_tempos_espera")
demografia["regiao_norm"] = normalizar_regiao(demografia["ars"])

with st.sidebar:
    st.header("Filtros")
    regiao = st.selectbox("Região de saúde", ["Todas", *REGIOES])
    disponiveis = cirurgia if regiao == "Todas" else cirurgia[cirurgia["regiao_norm"].eq(regiao)]
    instituicao = st.selectbox("Instituição (cirurgia)", ["Todas", *sorted(disponiveis["instituicao"].unique())])
    meses = sorted(cirurgia.loc[cirurgia["data_parsed"].dt.year.eq(2026), "data_parsed"].unique())
    mes_cirurgia = st.selectbox("Acumulado cirúrgico até", meses, index=len(meses) - 1,
                               format_func=lambda data: pd.Timestamp(data).strftime("%Y-%m"))
    mes_cirurgia = pd.Timestamp(mes_cirurgia)
    st.caption("Fontes: Portal da Transparência do SNS e INE, Censos 2021.")
    st.caption("Região: painéis regionais. Instituição e mês: cirurgia. "
               "Os indicadores do topo e a comparação de fluxos são nacionais e fixos.")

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
k3.metric("Regiões com cobertura diária completa", len(demografia))

st.header("1A · Transferências e atendimentos nas urgências")
st.caption("Setembro de 2025 a agosto de 2026. A comparação usa os totais nacionais. "
           "Os atendimentos mensais são obtidos por diferença entre acumulados consecutivos.")
meses_fluxos = list(fluxos.index)
inicio_fluxo, fim_fluxo = st.select_slider(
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
urgencias_vista = urgencias if regiao == "Todas" else urgencias[urgencias["regiao_norm"].eq(regiao)]
c_modo, c_parc = st.columns([2, 2])
modo_heatmap = c_modo.radio(
    "Escala do mapa de calor",
    ["Volume absoluto", "Variação vs. média regional (%)"],
    horizontal=True,
    key="modo_heatmap",
)
parciais = c_parc.checkbox("Mostrar totais parciais (consultar cobertura no cursor)", value=False, key="parciais_urg")
st.plotly_chart(
    grafico_bimestres(
        urgencias_vista,
        {"urgencias_geral": "Geral"},
        permitir_parciais=parciais,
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
st.caption("Censos 2021 e espera de dezembro de 2025 a novembro de 2026. Cada ponto representa "
           "uma região de saúde. O Algarve ficou fora da comparação por cobertura insuficiente.")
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

demografia_vista = demografia if regiao == "Todas" else demografia[demografia["regiao_norm"].eq(regiao)]
if demografia_vista.empty:
    st.info("A região selecionada não dispõe de cobertura diária completa para esta comparação.")
else:
    esquerda, direita = st.columns(2)
    esquerda.plotly_chart(grafico_demografia(demografia_vista, metrica=modo_demo), width="stretch")
    direita.plotly_chart(mapa_regional(
        demografia_vista, col_esp, rot_esp,
        hover={col_env: ":.1f", "minimo_y": ":.1f", "maximo_y": ":.1f", "ars": False},
    ), width="stretch")
medidas_demografia = demografia[[col_env, col_esp]]
pearson_demografia = medidas_demografia.corr().iloc[0, 1]
spearman_demografia = medidas_demografia.corr(method="spearman").iloc[0, 1]
st.caption(f"Estatística ativa: {metrica_demo}. No conjunto das quatro regiões, Pearson = {pearson_demografia:.2f} "
           f"e Spearman = {spearman_demografia:.2f}. As observações municipais e diárias têm pesos iguais.")

st.header("2 · Demora pré-operatória")
st.caption(f"A linha compara acumulados de janeiro até ao mês {mes_cirurgia.month} em 2025 e 2026. "
           f"O mapa e os gráficos por instituição usam janeiro a {mes_cirurgia:%Y-%m}. "
           "A demora é o total de dias antes "
           "da cirurgia em internamento dividido pelos episódios elegíveis.")
cirurgia_vista = disponiveis if instituicao == "Todas" else disponiveis[disponiveis["instituicao"].eq(instituicao)]
agosto = cirurgia_vista[cirurgia_vista["data_parsed"].eq(mes_cirurgia)]
agosto_contexto = disponiveis[disponiveis["data_parsed"].eq(mes_cirurgia)]
hospitais_contexto = demora_agregada(agosto_contexto, ["instituicao", "regiao_norm"]).dropna(subset=["demora_media"])
cirurgia_mes_nac = cirurgia[cirurgia["data_parsed"].eq(mes_cirurgia)]
ep_nac = cirurgia_mes_nac["n_episodios"].sum()
ref_nacional = cirurgia_mes_nac["n_dias"].sum() / ep_nac if ep_nac > 0 else float("nan")

esquerda, direita = st.columns(2)
esquerda.plotly_chart(evolucao_cirurgia(cirurgia_vista, mes_cirurgia.month), width="stretch")
demora_regional = demora_agregada(agosto, "regiao_norm").dropna(subset=["demora_media"])
if demora_regional.empty:
    direita.info("Sem episódios elegíveis no período selecionado.")
else:
    direita.plotly_chart(mapa_regional(demora_regional, "demora_media", "Demora (dias)"), width="stretch")

if not hospitais_contexto.empty:
    mostrar_ref = st.checkbox(
        "Mostrar linha de referência (média nacional do período)",
        value=True,
        key="ref_cirurgia",
    )
    esquerda, direita = st.columns(2)
    rotulos = {"regiao_norm": "Região de saúde", "demora_media": "Demora (dias)", "n_episodios": "Episódios"}

    if instituicao == "Todas":
        fig_box = px.box(
            hospitais_contexto, x="regiao_norm", y="demora_media", points="outliers",
            hover_name="instituicao", template="plotly_white", labels=rotulos,
        )
        fig_scat = px.scatter(
            hospitais_contexto, x="n_episodios", y="demora_media", color="regiao_norm",
            hover_name="instituicao", template="plotly_white", labels=rotulos,
        )
    else:
        fig_box = px.box(
            hospitais_contexto, x="regiao_norm", y="demora_media", points="outliers",
            hover_name="instituicao", template="plotly_white", labels=rotulos,
            color_discrete_sequence=["#CBD5E1"],
        )
        foco = hospitais_contexto[hospitais_contexto["instituicao"].eq(instituicao)]
        if not foco.empty:
            fig_box.add_trace(go.Scatter(
                x=foco["regiao_norm"], y=foco["demora_media"], mode="markers+text",
                text=[f"{v:.2f} d" for v in foco["demora_media"]], textposition="top center",
                marker=dict(color="#DC2626", size=14, symbol="diamond", line=dict(color="white", width=1.5)),
                name=instituicao, customdata=foco["instituicao"],
                hovertemplate="%{customdata}<br>Região: %{x}<br>Demora: %{y:.2f} dias<extra></extra>",
            ))

        outros = hospitais_contexto[~hospitais_contexto["instituicao"].eq(instituicao)]
        fig_scat = go.Figure()
        if not outros.empty:
            fig_scat.add_trace(go.Scatter(
                x=outros["n_episodios"], y=outros["demora_media"], mode="markers",
                marker=dict(color="#CBD5E1", size=8, opacity=0.7),
                name="Restantes instituições",
                customdata=outros[["instituicao", "regiao_norm"]].to_numpy(),
                hovertemplate="%{customdata[0]} (%{customdata[1]})<br>Episódios: %{x:,.0f}"
                              "<br>Demora: %{y:.2f} dias<extra></extra>",
            ))
        if not foco.empty:
            fig_scat.add_trace(go.Scatter(
                x=foco["n_episodios"], y=foco["demora_media"], mode="markers+text",
                text=foco["instituicao"], textposition="top center",
                marker=dict(color="#DC2626", size=14, symbol="diamond", line=dict(color="white", width=1.5)),
                name=instituicao,
                customdata=foco[["instituicao", "regiao_norm"]].to_numpy(),
                hovertemplate="%{customdata[0]} (%{customdata[1]})<br>Episódios: %{x:,.0f}"
                              "<br>Demora: %{y:.2f} dias<extra></extra>",
            ))
        fig_scat.update_layout(
            template="plotly_white",
            xaxis_title="Episódios",
            yaxis_title="Demora (dias)",
            legend=dict(orientation="h", y=-0.22),
        )

    if mostrar_ref and pd.notna(ref_nacional):
        fig_box.add_hline(
            y=ref_nacional, line_dash="dot", line_color="#6B21A8",
            annotation_text=f"Média nacional: {ref_nacional:.2f} d", annotation_position="top right",
        )
        fig_scat.add_hline(
            y=ref_nacional, line_dash="dot", line_color="#6B21A8",
            annotation_text=f"Média nacional: {ref_nacional:.2f} d", annotation_position="top right",
        )

    esquerda.plotly_chart(fig_box, width="stretch")
    direita.plotly_chart(fig_scat, width="stretch")
    if len(hospitais_contexto) >= 3 and hospitais_contexto[["n_episodios", "demora_media"]].nunique().min() > 1:
        associacao = hospitais_contexto["n_episodios"].corr(hospitais_contexto["demora_media"])
        st.caption(f"Cada ponto representa uma instituição. Pearson = {associacao:.2f} "
                   f"entre volume e demora, em {len(hospitais_contexto)} instituições.")
    st.subheader("Instituições com maiores e menores demoras")
    c_ord, c_top = st.columns([2, 1])
    ordem = c_ord.radio("Ordenar instituições", ["Maiores demoras", "Menores demoras"], horizontal=True, key="ordem_cirurgia")
    if len(hospitais_contexto) > 1:
        top_n = c_top.slider(
            "Número de instituições",
            min_value=1,
            max_value=min(15, len(hospitais_contexto)),
            value=min(5, len(hospitais_contexto)),
            key="top_n_cirurgia",
        )
    else:
        top_n = len(hospitais_contexto)
    ranking = hospitais_contexto.sort_values(["demora_media", "instituicao"],
                                             ascending=[ordem == "Menores demoras", True]).head(top_n)
    st.dataframe(ranking.rename(columns={"instituicao": "Instituição", **rotulos}),
                 hide_index=True, width="stretch")
    st.caption("Cada instituição tem o mesmo peso no boxplot. Os valores regionais do mapa "
               "usam o total de dias dividido pelo total de episódios, ponderando pelo volume. "
               "Ao selecionar uma instituição, o destaque em diamante vermelho mostra a sua posição face ao contexto.")

st.header("Principais conclusões")
st.caption("Fluxos e demografia: âmbito completo das respetivas análises. Cirurgia: filtros selecionados.")
if len(comparacao_nacional) >= 3 and pd.notna(pearson_nacional):
    st.markdown(f"- **Fluxos:** Pearson = {pearson_nacional:.3f}, em {len(comparacao_nacional)} meses. "
                "A associação entre transferências e atendimentos não permite seguir os mesmos doentes "
                "nem demonstrar causalidade; um ciclo anual não confirma sazonalidade.")
st.markdown(f"- **Demografia ({metrica_demo.lower()}):** Pearson = {pearson_demografia:.3f}, em {len(demografia)} regiões. "
            "Esta comparação não sustenta uma associação positiva entre envelhecimento e espera. "
            "O Algarve fica excluído por cobertura insuficiente; as observações municipais e diárias "
            "não são ponderadas pela população ou pelo número de doentes.")
if not demora_regional.empty:
    maior = demora_regional.loc[demora_regional["demora_media"].idxmax()]
    menor = demora_regional.loc[demora_regional["demora_media"].idxmin()]
    st.markdown(f"- **Cirurgia até {mes_cirurgia:%Y-%m}:** maior demora em {maior['regiao_norm']} "
                f"({maior['demora_media']:.2f} dias); menor em {menor['regiao_norm']} "
                f"({menor['demora_media']:.2f} dias), no âmbito selecionado. "
                "O indicador mede dias de internamento antes da cirurgia, não o tempo em lista de espera.")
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
