"""Dashboard do projeto de Visualização de Dados sobre o SNS."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from sns_analise import (
    MES_CIRURGIA, REGIOES, TIPOS_URGENCIA, demora_agregada, evolucao_cirurgia,
    fluxos_mensais, grafico_bimestres, grafico_demografia, grafico_fluxos,
    mapa_regional, normalizar_regiao,
)

st.set_page_config(page_title="SNS — Assimetrias Regionais", page_icon="🏥", layout="wide")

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
    tipo = st.selectbox("Tipo de urgência", ["Todos", *TIPOS_URGENCIA.values()])
    disponiveis = cirurgia if regiao == "Todas" else cirurgia[cirurgia["regiao_norm"].eq(regiao)]
    instituicao = st.selectbox("Instituição (cirurgia)", ["Todas", *sorted(disponiveis["instituicao"].unique())])
    meses = sorted(cirurgia.loc[cirurgia["data_parsed"].dt.year.eq(2026), "data_parsed"].unique())
    mes_cirurgia = st.selectbox("Acumulado cirúrgico até", meses, index=len(meses) - 1,
                               format_func=lambda data: pd.Timestamp(data).strftime("%Y-%m"))
    mes_cirurgia = pd.Timestamp(mes_cirurgia)
    st.caption("Fontes: Portal da Transparência do SNS e INE, Censos 2021.")
    st.caption("Região: painéis regionais. Tipo: heatmap. Instituição e mês: cirurgia. "
               "Os indicadores do topo e a comparação de fluxos são nacionais e fixos.")

st.markdown('<p class="main-header">Visualização de Dados 2026/2027 · SNS</p>', unsafe_allow_html=True)
st.title("Assimetrias regionais na capacidade de resposta do SNS")

fluxos = fluxos_mensais(sns24, urgencias)
comparacao = fluxos.dropna().reset_index()
cirurgia_agosto = cirurgia[cirurgia["data_parsed"].eq(MES_CIRURGIA)]
demora_global = cirurgia_agosto["n_dias"].sum() / cirurgia_agosto["n_episodios"].sum()
k1, k2, k3 = st.columns(3)
k1.metric("Atendimentos nas urgências", f"{fluxos['total_urgencias'].sum(min_count=1):,.0f}".replace(",", " "))
k2.metric("Demora pré-operatória global", f"{demora_global:.2f} dias".replace(".", ","))
k3.metric("Regiões com cobertura diária completa", len(demografia))

st.header("1A · Transferências e atendimentos nas urgências")
st.caption("Setembro de 2025 a agosto de 2026. A comparação usa os totais nacionais. "
           "Os atendimentos mensais são obtidos por diferença entre acumulados consecutivos.")
esquerda, direita = st.columns(2)
with esquerda:
    st.plotly_chart(grafico_fluxos(fluxos), width="stretch")
with direita:
    medidas = comparacao[["chamadas_transferidas", "total_urgencias"]]
    if len(comparacao) >= 3 and medidas.nunique().min() > 1:
        fig = px.scatter(comparacao, x="chamadas_transferidas", y="total_urgencias",
                         trendline="ols", hover_data={"Mês": "|%Y-%m"}, template="plotly_white",
                         labels={"chamadas_transferidas": "Transferências CODU → SNS 24",
                                 "total_urgencias": "Atendimentos nas urgências"})
        st.plotly_chart(fig, width="stretch")
        pearson = medidas.corr().iloc[0, 1]
        spearman = medidas.corr(method="spearman").iloc[0, 1]
        st.caption(f"Cada ponto é um mês. Pearson {pearson:.2f} e Spearman {spearman:.2f} "
                   f"em {len(comparacao)} meses. São medidas de associação.")
    else:
        st.info("A série não tem variação ou meses suficientes para calcular a correlação.")

st.subheader("Atendimentos por tipo de urgência e região")
urgencias_vista = urgencias if regiao == "Todas" else urgencias[urgencias["regiao_norm"].eq(regiao)]
tipos = {coluna: nome for coluna, nome in TIPOS_URGENCIA.items() if tipo in ("Todos", nome)}
parciais = st.checkbox("Mostrar totais parciais (consultar cobertura no cursor)", value=False)
st.plotly_chart(grafico_bimestres(urgencias_vista, tipos, permitir_parciais=parciais), width="stretch")
st.caption("Cada coluna começa no primeiro mês do bimestre. Uma célula fica vazia se faltar "
           "alguma instituição da região em qualquer dos dois meses para esse tipo. "
           "Com totais parciais ativos, somam-se apenas os valores disponíveis dos dois meses, "
           "indicando a cobertura no cursor. S/d significa sem dados suficientes; não significa zero. "
           "A fonte não distingue sempre falta de reporte de serviço não prestado.")

st.header("1B · Envelhecimento e tempos de espera")
st.caption("Censos 2021 e espera de dezembro de 2025 a novembro de 2026. Cada ponto representa "
           "uma região de saúde. O Algarve ficou fora da comparação por cobertura insuficiente.")
demografia_vista = demografia if regiao == "Todas" else demografia[demografia["regiao_norm"].eq(regiao)]
if demografia_vista.empty:
    st.info("A região selecionada não dispõe de cobertura diária completa para esta comparação.")
else:
    esquerda, direita = st.columns(2)
    esquerda.plotly_chart(grafico_demografia(demografia_vista), width="stretch")
    direita.plotly_chart(mapa_regional(
        demografia_vista, "tempo_espera_min", "Espera média (min)",
        hover={"indice_envelhecimento_medio": ":.1f", "ars": False},
    ), width="stretch")
medidas_demografia = demografia[["indice_envelhecimento_medio", "tempo_espera_min"]]
pearson_demografia = medidas_demografia.corr().iloc[0, 1]
spearman_demografia = medidas_demografia.corr(method="spearman").iloc[0, 1]
st.caption(f"No conjunto das quatro regiões, Pearson = {pearson_demografia:.2f} e Spearman = "
           f"{spearman_demografia:.2f}. As médias municipais e diárias têm pesos iguais.")

st.header("2 · Demora pré-operatória")
st.caption(f"A linha compara acumulados de janeiro até ao mês {mes_cirurgia.month} em 2025 e 2026. "
           f"O mapa e os gráficos por instituição usam janeiro a {mes_cirurgia:%Y-%m}. "
           "A demora é o total de dias antes "
           "da cirurgia em internamento dividido pelos episódios elegíveis.")
cirurgia_vista = disponiveis if instituicao == "Todas" else disponiveis[disponiveis["instituicao"].eq(instituicao)]
agosto = cirurgia_vista[cirurgia_vista["data_parsed"].eq(mes_cirurgia)]
esquerda, direita = st.columns(2)
esquerda.plotly_chart(evolucao_cirurgia(cirurgia_vista, mes_cirurgia.month), width="stretch")
demora_regional = demora_agregada(agosto, "regiao_norm").dropna(subset=["demora_media"])
if demora_regional.empty:
    direita.info("Sem episódios elegíveis no período selecionado.")
else:
    direita.plotly_chart(mapa_regional(demora_regional, "demora_media", "Demora (dias)"), width="stretch")
    hospitais = demora_agregada(agosto, ["instituicao", "regiao_norm"]).dropna(subset=["demora_media"])
    esquerda, direita = st.columns(2)
    rotulos = {"regiao_norm": "Região de saúde", "demora_media": "Demora (dias)", "n_episodios": "Episódios"}
    esquerda.plotly_chart(px.box(hospitais, x="regiao_norm", y="demora_media", points="outliers",
                                hover_name="instituicao", template="plotly_white", labels=rotulos), width="stretch")
    direita.plotly_chart(px.scatter(hospitais, x="n_episodios", y="demora_media", color="regiao_norm",
                                   hover_name="instituicao", template="plotly_white", labels=rotulos), width="stretch")
    if len(hospitais) >= 3 and hospitais[["n_episodios", "demora_media"]].nunique().min() > 1:
        associacao = hospitais["n_episodios"].corr(hospitais["demora_media"])
        st.caption(f"Cada ponto representa uma instituição. Pearson = {associacao:.2f} "
                   f"entre volume e demora, em {len(hospitais)} instituições.")
    st.subheader("Instituições com maiores e menores demoras")
    ordem = st.radio("Ordenar instituições", ["Maiores demoras", "Menores demoras"], horizontal=True)
    ranking = hospitais.sort_values(["demora_media", "instituicao"],
                                    ascending=[ordem == "Menores demoras", True]).head(5)
    st.dataframe(ranking.rename(columns={"instituicao": "Instituição", **rotulos}),
                 hide_index=True, width="stretch")
    st.caption("Cada instituição tem o mesmo peso no boxplot. Os valores regionais do mapa "
               "usam o total de dias dividido pelo total de episódios, ponderando pelo volume.")

st.header("Principais conclusões")
st.caption("Fluxos e demografia: âmbito completo das respetivas análises. Cirurgia: filtros selecionados.")
if len(comparacao) >= 3 and medidas.nunique().min() > 1:
    st.markdown(f"- **Fluxos:** Pearson = {pearson:.3f}, em {len(comparacao)} meses. "
                "A associação entre transferências e atendimentos não permite seguir os mesmos doentes "
                "nem demonstrar causalidade; um ciclo anual não confirma sazonalidade.")
st.markdown(f"- **Demografia:** Pearson = {pearson_demografia:.3f}, em {len(demografia)} regiões. "
            "Esta comparação não sustenta uma associação positiva entre envelhecimento e espera. "
            "O Algarve fica excluído por cobertura insuficiente; as médias não são ponderadas "
            "pela população ou pelo número de doentes.")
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
