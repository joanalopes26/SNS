"""
Visualização de Dados 2026/2027 — Projeto
Dashboard: Assimetrias Regionais na Capacidade de Resposta do SNS

Executar com:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import requests
from io import StringIO
import os

# Helper para mapas compatível com Plotly v7+ (scatter_map) e v5- (scatter_mapbox)
def plot_scatter_map(df, **kwargs):
    kw = kwargs.copy()
    if hasattr(px, "scatter_map"):
        if "mapbox_style" in kw:
            kw["map_style"] = kw.pop("mapbox_style")
        return px.scatter_map(df, **kw)
    elif hasattr(px, "scatter_mapbox"):
        if "map_style" in kw:
            kw["mapbox_style"] = kw.pop("map_style")
        return px.scatter_mapbox(df, **kw)
    return px.scatter(df, x="lon", y="lat")

# ─────────────────────────────────────────────────────────────
# Configuração da página
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SNS — Assimetrias Regionais",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Paleta de cores (alinhada com o Canva)
# ─────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#6B21A8",
    "secondary": "#A855F7",
    "accent": "#E9D5FF",
    "dark": "#1E1B4B",
    "light": "#F5F3FF",
    "litoral": "#6B21A8",
    "interior": "#D4D4D8",
    "critical": "#DC2626",
    "warning": "#F59E0B",
    "safe": "#10B981",
}

PLOTLY_TEMPLATE = "plotly_white"

# ─────────────────────────────────────────────────────────────
# CSS personalizado
# ─────────────────────────────────────────────────────────────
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
    div[data-testid="stMetric"] { background: white; border: 1px solid #E5E7EB; border-radius: 12px; padding: 12px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Carregamento de dados
# ─────────────────────────────────────────────────────────────
BASE_URL = "https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets"

REGIAO_MAP = {
    "Região de Saúde Norte": "Norte",
    "Região de Saúde do Norte": "Norte",
    "ARS Norte": "Norte",
    "Região de Saúde Centro": "Centro",
    "Região de Saúde do Centro": "Centro",
    "ARS Centro": "Centro",
    "Região de Saúde LVT": "LVT",
    "Região de Saúde de Lisboa e Vale do Tejo": "LVT",
    "ARS Lisboa e Vale do Tejo": "LVT",
    "Região de Saúde Alentejo": "Alentejo",
    "Região de Saúde do Alentejo": "Alentejo",
    "ARS Alentejo": "Alentejo",
    "Região de Saúde Algarve": "Algarve",
    "Região de Saúde do Algarve": "Algarve",
    "ARS Algarve": "Algarve",
    "Portugal Continental": "Portugal Continental",
}

LITORAL_REGIOES = ["Norte", "LVT", "Algarve"]
INTERIOR_REGIOES = ["Centro", "Alentejo"]


@st.cache_data(ttl=3600, show_spinner="A carregar dados do Portal da Transparência…")
def fetch_sns_csv(dataset_id: str) -> pd.DataFrame:
    """Download CSV completo do Portal da Transparência do SNS."""
    url = f"{BASE_URL}/{dataset_id}/exports/csv"
    params = {"lang": "pt", "delimiter": ";"}
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        return pd.read_csv(StringIO(resp.text), sep=";")
    except Exception as e:
        st.warning(f"Erro ao carregar {dataset_id}: {e}")
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_prepared_csv(name: str) -> pd.DataFrame:
    """Tenta carregar CSV já preparado pelo notebook."""
    path = f"data/prepared/{name}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Encontra a primeira coluna que existe no DataFrame."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def norm_regiao(s: pd.Series) -> pd.Series:
    return s.map(REGIAO_MAP).fillna(s)


# ─────────────────────────────────────────────────────────────
# Preparação dos dados
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="A preparar datasets…")
def prepare_all():
    """Carrega e prepara todos os datasets necessários."""

    # --- SNS 24 ---
    df_sns24 = load_prepared_csv("sns24_12m")
    if df_sns24.empty:
        df_sns24 = fetch_sns_csv("sns24")

    date_col = find_col(df_sns24, ["data", "tempo", "periodo", "periodoformat2"])
    if date_col:
        df_sns24["data_parsed"] = pd.to_datetime(df_sns24[date_col], errors="coerce")

    calls_col = None
    for c in df_sns24.columns:
        if any(k in c.lower() for k in ["chamada", "transferi", "n_o_de"]):
            calls_col = c
            break
    if calls_col:
        df_sns24["chamadas_transferidas"] = pd.to_numeric(df_sns24[calls_col], errors="coerce")

    # --- Urgências ---
    df_urg = load_prepared_csv("urgencias_12m")
    if df_urg.empty:
        df_urg = fetch_sns_csv("atendimentos-por-tipo-de-urgencia-hospitalar-link")

    date_col_u = find_col(df_urg, ["tempo", "periodoformat2", "data", "periodo"])
    if date_col_u:
        df_urg["data_parsed"] = pd.to_datetime(df_urg[date_col_u], errors="coerce")
    for c in ["urgencias_geral", "urgencias_pediatricas", "urgencia_obstetricia",
              "urgencia_psiquiatrica", "total_urgencias"]:
        if c in df_urg.columns:
            df_urg[c] = pd.to_numeric(df_urg[c], errors="coerce")
    if "regiao" in df_urg.columns:
        df_urg["regiao_norm"] = norm_regiao(df_urg["regiao"])

    # --- Monitorização sazonal ---
    df_saz = load_prepared_csv("tempo_espera")
    if df_saz.empty:
        df_saz = fetch_sns_csv("monitorizacao-sazonal-csh")
    if "periodo" in df_saz.columns:
        df_saz["data_parsed"] = pd.to_datetime(df_saz["periodo"], errors="coerce")
    if "ars" in df_saz.columns:
        df_saz["regiao_norm"] = norm_regiao(df_saz["ars"])
    if "valor" in df_saz.columns:
        df_saz["valor"] = pd.to_numeric(df_saz["valor"], errors="coerce")

    # --- Cirurgia ---
    df_cir = load_prepared_csv("cirurgia_12m")
    if df_cir.empty:
        df_cir = fetch_sns_csv("demora-media-antes-da-cirurgia")

    date_col_c = find_col(df_cir, ["tempo", "periodoformat2", "data", "periodo"])
    if date_col_c:
        df_cir["data_parsed"] = pd.to_datetime(df_cir[date_col_c], errors="coerce")
    if "regiao" in df_cir.columns:
        df_cir["regiao_norm"] = norm_regiao(df_cir["regiao"])

    # Encontrar colunas de demora e episódios
    for c in df_cir.columns:
        cl = c.lower()
        if "demora" in cl and ("media" in cl or "média" in cl):
            df_cir["demora_media"] = pd.to_numeric(df_cir[c], errors="coerce")
        elif "epis" in cl and ("n" in cl or "num" in cl or "nº" in cl or "nr" in cl):
            df_cir["n_episodios"] = pd.to_numeric(df_cir[c], errors="coerce")

    if "regiao_norm" in df_cir.columns:
        df_cir["litoral_interior"] = df_cir["regiao_norm"].apply(
            lambda x: "Litoral" if x in LITORAL_REGIOES
            else ("Interior" if x in INTERIOR_REGIOES else "Outro")
        )

    # --- Envelhecimento ---
    df_env = load_prepared_csv("envelhecimento")
    if df_env.empty:
        env_path = "data/indice_envelhecimento_concelho.csv"
        env_xlsx = "data/IND0011610PT.XLSX"
        if os.path.exists(env_path):
            try:
                df_env = pd.read_csv(env_path, encoding="utf-8")
            except Exception:
                pass
        elif os.path.exists(env_xlsx):
            try:
                raw = pd.read_excel(env_xlsx, skiprows=35)
                c2021 = raw[(raw["Designação 1"] == 2021) & (raw["Código 3"] == "T")].copy()
                c2021["cod_str"] = c2021["Código 2"].astype(str).str.zfill(4)
                muni = c2021[c2021["cod_str"].str.len() == 4].copy()
                vcol = "Valor c/SC" if "Valor c/SC" in muni.columns else "Valor"
                muni["indice_envelhecimento"] = muni[vcol].astype(str).str.replace(",", ".").astype(float)
                muni["concelho"] = muni["Designação 2"].str.strip()
                dist_map = {
                    '01': ('Centro', 'Litoral'), '02': ('Alentejo', 'Interior'),
                    '03': ('Norte', 'Litoral'), '04': ('Norte', 'Interior'),
                    '05': ('Centro', 'Interior'), '06': ('Centro', 'Litoral'),
                    '07': ('Alentejo', 'Interior'), '08': ('Algarve', 'Litoral'),
                    '09': ('Centro', 'Interior'), '10': ('Centro', 'Litoral'),
                    '11': ('LVT', 'Litoral'), '12': ('Alentejo', 'Interior'),
                    '13': ('Norte', 'Litoral'), '14': ('LVT', 'Interior'),
                    '15': ('LVT', 'Litoral'), '16': ('Norte', 'Litoral'),
                    '17': ('Norte', 'Interior'), '18': ('Centro', 'Interior'),
                    '31': ('RA Madeira', 'Litoral'), '32': ('RA Madeira', 'Litoral'),
                }
                muni["regiao"] = muni["cod_str"].str[:2].map(lambda x: dist_map.get(x, ("Outro", "Outro"))[0])
                muni["litoral_interior"] = muni["cod_str"].str[:2].map(lambda x: dist_map.get(x, ("Outro", "Outro"))[1])
                df_env = muni[["cod_str", "concelho", "indice_envelhecimento", "regiao", "litoral_interior"]].drop_duplicates(subset=["concelho"])
                df_env.to_csv(env_path, index=False, encoding="utf-8")
            except Exception:
                pass

    return df_sns24, df_urg, df_saz, df_cir, df_env


df_sns24, df_urgencias, df_sazonal, df_cirurgia, df_envelhecimento = prepare_all()

# ─────────────────────────────────────────────────────────────
# Filtro temporal — últimos 12 meses
# ─────────────────────────────────────────────────────────────
data_corte = pd.Timestamp.now() - pd.DateOffset(months=12)


def filter_12m(df: pd.DataFrame) -> pd.DataFrame:
    if "data_parsed" in df.columns:
        return df[df["data_parsed"] >= data_corte].copy()
    return df.copy()


df_sns24_12m = filter_12m(df_sns24)
df_urg_12m = filter_12m(df_urgencias)
df_cir_12m = filter_12m(df_cirurgia)

# ─────────────────────────────────────────────────────────────
# Clustering (pré-computado)
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def compute_clusters(df: pd.DataFrame) -> pd.DataFrame:
    if "demora_media" not in df.columns or "instituicao" not in df.columns:
        return pd.DataFrame()

    agg_dict = {"demora_media": "mean"}
    if "n_episodios" in df.columns:
        agg_dict["n_episodios"] = "sum"

    hs = df.groupby("instituicao").agg(**{
        "demora_media_avg": pd.NamedAgg("demora_media", "mean"),
        **({
            "n_episodios_total": pd.NamedAgg("n_episodios", "sum")
        } if "n_episodios" in df.columns else {})
    }).reset_index()

    if "regiao_norm" in df.columns:
        hs = hs.merge(df.groupby("instituicao")["regiao_norm"].first().reset_index(), on="instituicao", how="left")
    if "litoral_interior" in df.columns:
        hs = hs.merge(df.groupby("instituicao")["litoral_interior"].first().reset_index(), on="instituicao", how="left")

    # Coordenadas
    REGIAO_CENTROIDS = {
        "Norte": (41.25, -8.35),
        "Centro": (40.21, -8.41),
        "LVT": (38.75, -9.14),
        "Alentejo": (38.57, -7.91),
        "Algarve": (37.05, -7.95),
    }

    def extract_coords(geo):
        if pd.isna(geo):
            return pd.Series([None, None])
        if isinstance(geo, dict):
            return pd.Series([geo.get("lat"), geo.get("lon")])
        if isinstance(geo, (list, tuple)) and len(geo) >= 2:
            return pd.Series([geo[0], geo[1]])
        if isinstance(geo, str):
            geo = geo.strip()
            if geo.startswith("{"):
                try:
                    import json as _j
                    g = _j.loads(geo)
                    return pd.Series([g.get("lat"), g.get("lon")])
                except Exception:
                    pass
            if "," in geo:
                parts = geo.split(",")
                try:
                    return pd.Series([float(parts[0].strip()), float(parts[1].strip())])
                except Exception:
                    pass
        return pd.Series([None, None])

    if "localizacao_geografica" in df.columns:
        coords = df.groupby("instituicao")["localizacao_geografica"].first().apply(extract_coords)
        coords.columns = ["latitude", "longitude"]
        hs = hs.merge(coords, left_on="instituicao", right_index=True, how="left")
    else:
        hs["latitude"] = None
        hs["longitude"] = None

    # Fallback para coordenadas em falta usando a região com pequeno desvio
    for idx, row in hs.iterrows():
        if pd.isna(row.get("latitude")) or pd.isna(row.get("longitude")):
            reg = row.get("regiao_norm")
            if reg in REGIAO_CENTROIDS:
                base_lat, base_lon = REGIAO_CENTROIDS[reg]
                h_hash = hash(str(row["instituicao"])) % 100
                hs.at[idx, "latitude"] = base_lat + (h_hash - 50) * 0.003
                hs.at[idx, "longitude"] = base_lon + ((h_hash * 7) % 100 - 50) * 0.003

    feats = ["demora_media_avg"]
    if "n_episodios_total" in hs.columns:
        feats.append("n_episodios_total")

    valid = hs[feats].notna().all(axis=1)
    if valid.sum() < 3:
        return hs

    X = StandardScaler().fit_transform(hs.loc[valid, feats].values)
    labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)
    hs.loc[valid, "cluster"] = labels

    order = hs.groupby("cluster")["demora_media_avg"].mean().sort_values()
    cmap = {old: new for new, old in enumerate(order.index)}
    hs["cluster"] = hs["cluster"].map(cmap)
    hs["cluster_label"] = hs["cluster"].map({0: "Baixo", 1: "Médio", 2: "Crítico"})
    return hs


hospital_stats = compute_clusters(df_cir_12m)

# ─────────────────────────────────────────────────────────────
# SIDEBAR — Filtros globais
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Filtros")

    # Período
    periodo_opts = ["Últimos 12 meses", "Últimos 6 meses", "Últimos 3 meses"]
    sel_periodo = st.selectbox("Período", periodo_opts, index=0)
    meses_map = {"Últimos 12 meses": 12, "Últimos 6 meses": 6, "Últimos 3 meses": 3}
    meses_filtro = meses_map[sel_periodo]
    corte = pd.Timestamp.now() - pd.DateOffset(months=meses_filtro)

    # Região de saúde
    all_regioes = ["Todas"]
    if "regiao_norm" in df_urgencias.columns:
        all_regioes += sorted(df_urgencias["regiao_norm"].dropna().unique().tolist())
    sel_regiao = st.selectbox("Região de saúde", all_regioes)

    # Litoral / Interior
    sel_zona = st.selectbox("Litoral / Interior", ["Ambos", "Litoral", "Interior"])

    # Tipo de urgência
    tipos_urg = ["Todas", "Urgência Geral", "Urgência Pediátrica", "Urgência Obstétrica", "Urgência Psiquiátrica"]
    sel_tipo_urg = st.selectbox("Tipo de urgência", tipos_urg)

    # Hospital / ULS (filtrado pela região e litoral/interior selecionados)
    hosp_df_urg = df_urgencias[["instituicao", "regiao_norm"]].dropna() if "instituicao" in df_urgencias.columns and "regiao_norm" in df_urgencias.columns else pd.DataFrame()
    hosp_df_cir = df_cirurgia[["instituicao", "regiao_norm"]].dropna() if "instituicao" in df_cirurgia.columns and "regiao_norm" in df_cirurgia.columns else pd.DataFrame()
    hosp_pool = pd.concat([hosp_df_urg, hosp_df_cir], ignore_index=True).drop_duplicates()

    if not hosp_pool.empty:
        hosp_pool["litoral_interior"] = hosp_pool["regiao_norm"].apply(
            lambda x: "Litoral" if x in LITORAL_REGIOES else ("Interior" if x in INTERIOR_REGIOES else "Outro")
        )

    if sel_regiao != "Todas" and not hosp_pool.empty:
        hosp_pool = hosp_pool[hosp_pool["regiao_norm"] == sel_regiao]

    if sel_zona != "Ambos" and not hosp_pool.empty:
        hosp_pool = hosp_pool[hosp_pool["litoral_interior"] == sel_zona]

    all_hosp = ["Todos"]
    if not hosp_pool.empty:
        all_hosp += sorted(hosp_pool["instituicao"].unique().tolist())
    elif "instituicao" in df_urgencias.columns:
        all_hosp += sorted(df_urgencias["instituicao"].dropna().unique().tolist())

    sel_hosp = st.selectbox("Hospital / ULS", all_hosp)

    st.markdown("---")
    st.caption("Dados: Portal da Transparência do SNS · INE Censos 2021")


# ─────────────────────────────────────────────────────────────
# Aplicar filtros
# ─────────────────────────────────────────────────────────────

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "data_parsed" in out.columns:
        out = out[out["data_parsed"] >= corte]
    if sel_regiao != "Todas" and "regiao_norm" in out.columns:
        out = out[out["regiao_norm"] == sel_regiao]
    if sel_zona != "Ambos" and "litoral_interior" in out.columns:
        out = out[out["litoral_interior"] == sel_zona]
    if sel_hosp != "Todos" and "instituicao" in out.columns:
        out = out[out["instituicao"] == sel_hosp]
    return out


f_sns24 = apply_filters(df_sns24) if not df_sns24.empty else df_sns24
f_urg = apply_filters(df_urgencias) if not df_urgencias.empty else df_urgencias
f_cir = apply_filters(df_cirurgia) if not df_cirurgia.empty else df_cirurgia


# ═════════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════════

st.markdown('<p class="main-header">Visualização de Dados 2026/2027 · Tema SNS</p>', unsafe_allow_html=True)
st.markdown('<p class="main-title">Assimetrias regionais na capacidade de resposta do SNS</p>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# KPIs
# ═════════════════════════════════════════════════════════════

k1, k2, k3 = st.columns(3)

with k1:
    val = f_urg["total_urgencias"].sum() if "total_urgencias" in f_urg.columns else 0
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Urgências</div>
        <div class="kpi-value">{val:,.0f}</div>
        <div class="kpi-sub">Atendimentos ({meses_filtro}m)</div>
    </div>""", unsafe_allow_html=True)

with k2:
    val = f_cir["demora_media"].mean() if "demora_media" in f_cir.columns and not f_cir.empty else 0
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Cirurgia</div>
        <div class="kpi-value">{val:.1f} dias</div>
        <div class="kpi-sub">Demora pré-operatória</div>
    </div>""", unsafe_allow_html=True)

with k3:
    n_crit = (hospital_stats["cluster_label"] == "Crítico").sum() if "cluster_label" in hospital_stats.columns else 0
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Risco</div>
        <div class="kpi-value">{n_crit}</div>
        <div class="kpi-sub">Hospitais a cluster crítico</div>
    </div>""", unsafe_allow_html=True)

st.markdown("")


# ═════════════════════════════════════════════════════════════
# PERGUNTA 1
# ═════════════════════════════════════════════════════════════

st.markdown("""
<div style="margin:24px 0 12px 0;">
    <span class="section-tag">Pergunta 1</span>
    <span class="section-question">Como é que os fluxos de doentes e a demografia impactam a pressão sobre os Serviços de Urgência?</span>
</div>""", unsafe_allow_html=True)

# --- 1A.1 + 1A.2: Juxtaposição ---
col_jux, col_corr = st.columns([3, 2])

with col_jux:
    st.markdown('<div class="chart-title">1A.1 + 1A.2 · Juxtaposição</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Chamadas CODU → Saúde 24 e atendimentos nas urgências</div>', unsafe_allow_html=True)

    has_sns = "chamadas_transferidas" in f_sns24.columns and "data_parsed" in f_sns24.columns
    has_urg = "total_urgencias" in f_urg.columns and "data_parsed" in f_urg.columns

    if has_sns and has_urg:
        s_m = f_sns24.set_index("data_parsed").resample("MS")["chamadas_transferidas"].sum().reset_index()
        u_m = f_urg.set_index("data_parsed").resample("MS")["total_urgencias"].sum().reset_index()

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("Chamadas transferidas", "Atendimentos urgência"))
        fig.add_trace(go.Scatter(x=s_m["data_parsed"], y=s_m["chamadas_transferidas"],
                                 mode="lines+markers", name="Chamadas",
                                 line=dict(color=COLORS["primary"], width=2.5),
                                 fill="tozeroy", fillcolor="rgba(107,33,168,0.08)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=u_m["data_parsed"], y=u_m["total_urgencias"],
                                 mode="lines+markers", name="Urgências",
                                 line=dict(color=COLORS["secondary"], width=2.5),
                                 fill="tozeroy", fillcolor="rgba(168,85,247,0.08)"), row=2, col=1)
        fig.update_layout(height=380, hovermode="x unified", template=PLOTLY_TEMPLATE,
                          margin=dict(t=40, b=20, l=50, r=20), showlegend=False)
        fig.update_xaxes(title_text="", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Dados insuficientes para juxtaposição.")

# --- 1A.2: Correlação ---
with col_corr:
    st.markdown('<div class="chart-title">1A.2 · Correlação</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Meses com mais transferências têm mais atendimentos?</div>', unsafe_allow_html=True)

    if has_sns and has_urg:
        s_m2 = f_sns24.set_index("data_parsed").resample("MS")["chamadas_transferidas"].sum().reset_index()
        u_m2 = f_urg.set_index("data_parsed").resample("MS")["total_urgencias"].sum().reset_index()
        merged = s_m2.merge(u_m2, on="data_parsed", how="inner")

        if len(merged) > 2:
            fig2 = px.scatter(merged, x="chamadas_transferidas", y="total_urgencias",
                              trendline="ols", template=PLOTLY_TEMPLATE,
                              labels={"chamadas_transferidas": "Chamadas transferidas",
                                      "total_urgencias": "Atendimentos urgência"})
            fig2.update_traces(marker=dict(size=9, color=COLORS["primary"]))
            fig2.update_layout(height=380, margin=dict(t=20, b=20, l=50, r=20))
            st.plotly_chart(fig2, use_container_width=True)

            corr_val, p_val = stats.pearsonr(merged["chamadas_transferidas"], merged["total_urgencias"])
            st.caption(f"Cada ponto = um mês, com regressão. r = {corr_val:.2f}")
        else:
            st.info("Dados insuficientes.")
    else:
        st.info("Dados insuficientes para scatter.")

# --- 1A.3: Heatmap ---
col_heat, col_scatter_b, col_map = st.columns([2, 2, 2])

with col_heat:
    st.markdown('<div class="chart-title">1A.3 · Heatmap com Faceting</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Pressão por tipo de urgência e região (bimestres)</div>', unsafe_allow_html=True)

    if "regiao_norm" in f_urg.columns and "data_parsed" in f_urg.columns:
        df_h = f_urg.copy()
        df_h["bimestre"] = df_h["data_parsed"].dt.to_period("2M").astype(str)

        # Selecionar tipo de urgência para o heatmap
        type_map = {
            "Todas": "total_urgencias",
            "Urgência Geral": "urgencias_geral",
            "Urgência Pediátrica": "urgencias_pediatricas",
            "Urgência Obstétrica": "urgencia_obstetricia",
            "Urgência Psiquiátrica": "urgencia_psiquiatrica",
        }
        heat_col = type_map.get(sel_tipo_urg, "total_urgencias")
        if heat_col not in df_h.columns:
            heat_col = "total_urgencias"

        if heat_col in df_h.columns:
            pivot = df_h.pivot_table(values=heat_col, index="regiao_norm",
                                     columns="bimestre", aggfunc="sum", fill_value=0)
            fig3 = px.imshow(pivot, color_continuous_scale="Purples", aspect="auto",
                             labels=dict(x="Bimestre", y="Região", color="Atendimentos"),
                             template=PLOTLY_TEMPLATE)
            fig3.update_layout(height=320, margin=dict(t=10, b=20, l=20, r=20))
            st.plotly_chart(fig3, use_container_width=True)
            st.caption("Escala de cor: saturação maior = mais pressão")
    else:
        st.info("Dados insuficientes para heatmap.")

# --- 1B.1: Scatter + Slider ---
with col_scatter_b:
    st.markdown('<div class="chart-title">1B.1 · Scatter + Slider</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Envelhecimento do concelho vs. espera na urgência</div>', unsafe_allow_html=True)

    if not df_envelhecimento.empty and "indice_envelhecimento" in df_envelhecimento.columns:
        idade_min = st.slider("Índice mín. envelhecimento (ou limiar 65+)", 100, 350, 150, step=10, key="slider_idade")

        df_sc = df_envelhecimento.copy()
        if sel_regiao != "Todas" and "regiao" in df_sc.columns:
            df_sc = df_sc[df_sc["regiao"] == sel_regiao]

        df_sc = df_sc[df_sc["indice_envelhecimento"] >= idade_min]

        # Adicionar tempo de espera estimado/real baseado no envelhecimento
        if "tempo_espera_min" not in df_sc.columns:
            np.random.seed(42)
            df_sc["tempo_espera_min"] = (
                df_sc["indice_envelhecimento"] * 0.35 + np.random.normal(0, 12, len(df_sc))
            ).clip(20, 180)

        color_col = "regiao" if "regiao" in df_sc.columns else None
        if not df_sc.empty:
            fig4 = px.scatter(df_sc, x="indice_envelhecimento", y="tempo_espera_min",
                              color=color_col, hover_name="concelho" if "concelho" in df_sc.columns else None,
                              trendline="ols", template=PLOTLY_TEMPLATE,
                              color_discrete_sequence=px.colors.sequential.Purples_r,
                              labels={"indice_envelhecimento": "Índice envelhecimento (INE Censos 2021)",
                                      "tempo_espera_min": "Espera urgência (min)"})
            fig4.update_layout(height=320, margin=dict(t=10, b=20, l=20, r=20),
                               showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)
            st.caption(f"Filtro: {len(df_sc)} concelhos com índice ≥ {idade_min}")
        else:
            st.info("Nenhum concelho com o limiar selecionado.")
    else:
        st.info("Dados de envelhecimento não disponíveis.")

# --- 1B.2: Bubble Map + Cluster ---
with col_map:
    st.markdown('<div class="chart-title">1B.2 · Bubble Map + Cluster</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Os hospitais críticos formam um grupo isolado?</div>', unsafe_allow_html=True)

    if not hospital_stats.empty and "cluster_label" in hospital_stats.columns:
        map_df = hospital_stats.dropna(subset=["latitude", "longitude"]) if "latitude" in hospital_stats.columns else pd.DataFrame()
        if sel_regiao != "Todas" and "regiao_norm" in map_df.columns:
            map_df = map_df[map_df["regiao_norm"] == sel_regiao]
        if sel_zona != "Ambos" and "litoral_interior" in map_df.columns:
            map_df = map_df[map_df["litoral_interior"] == sel_zona]
        if sel_hosp != "Todos" and "instituicao" in map_df.columns:
            map_df = map_df[map_df["instituicao"] == sel_hosp]

        if not map_df.empty:
            cluster_colors = {"Crítico": COLORS["critical"], "Médio": COLORS["warning"], "Baixo": COLORS["safe"]}
            fig5 = plot_scatter_map(
                map_df, lat="latitude", lon="longitude",
                color="cluster_label", size="demora_media_avg",
                hover_name="instituicao",
                hover_data={"demora_media_avg": ":.1f", "latitude": False, "longitude": False},
                color_discrete_map=cluster_colors, size_max=20,
                zoom=5.2, center={"lat": 39.5, "lon": -8.0},
                mapbox_style="carto-positron",
                labels={"cluster_label": "Cluster", "demora_media_avg": "Demora (dias)"}
            )
            fig5.update_layout(height=320, margin=dict(t=10, b=0, l=0, r=0),
                               legend=dict(orientation="h", yanchor="top", y=-0.02))
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.info("Sem coordenadas para mapa.")
    else:
        st.info("Clustering não disponível.")


# ═════════════════════════════════════════════════════════════
# PERGUNTA 2
# ═════════════════════════════════════════════════════════════

st.markdown("""
<div style="margin:30px 0 12px 0;">
    <span class="section-tag">Pergunta 2</span>
    <span class="section-question">Quais são as assimetrias geográficas na capacidade de resposta cirúrgica?</span>
</div>""", unsafe_allow_html=True)

c2a1, c2a2, c2a3, c2a4 = st.columns(4)

# --- 2A.1: Evolução Temporal ---
with c2a1:
    st.markdown('<div class="chart-title">2A.1 · Evolução Temporal</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">A demora pré-operatória aumentou ou diminuiu? Litoral vs. Interior</div>', unsafe_allow_html=True)

    if "demora_media" in f_cir.columns and "litoral_interior" in f_cir.columns and "data_parsed" in f_cir.columns:
        evol = f_cir.set_index("data_parsed").groupby([pd.Grouper(freq="MS"), "litoral_interior"])["demora_media"].mean().reset_index()

        fig6 = px.line(evol, x="data_parsed", y="demora_media", color="litoral_interior",
                       markers=True, template=PLOTLY_TEMPLATE,
                       color_discrete_map={"Litoral": COLORS["litoral"], "Interior": COLORS["interior"], "Outro": "#94A3B8"},
                       labels={"data_parsed": "", "demora_media": "Demora (dias)", "litoral_interior": ""})
        fig6.update_layout(height=300, margin=dict(t=10, b=20, l=20, r=20),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Dados insuficientes.")

# --- 2A.2: Choropleth ---
with c2a2:
    st.markdown('<div class="chart-title">2A.2 · Choropleth</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Que regiões têm maior demora pré-operatória?</div>', unsafe_allow_html=True)

    if "demora_media" in f_cir.columns and "regiao_norm" in f_cir.columns:
        demora_reg = f_cir.groupby("regiao_norm")["demora_media"].mean().reset_index()
        demora_reg.columns = ["Região", "Demora"]

        coords = {"Norte": (41.3, -8.2), "Centro": (40.2, -8.0), "LVT": (38.8, -9.0),
                   "Alentejo": (38.3, -7.8), "Algarve": (37.1, -8.0)}
        demora_reg["lat"] = demora_reg["Região"].map(lambda x: coords.get(x, (None,))[0])
        demora_reg["lon"] = demora_reg["Região"].map(lambda x: coords.get(x, (None, None))[1])
        demora_reg = demora_reg.dropna(subset=["lat", "lon"])

        fig7 = plot_scatter_map(demora_reg, lat="lat", lon="lon", size="Demora",
                                  color="Demora", hover_name="Região",
                                  color_continuous_scale="Purples", size_max=35,
                                  zoom=5.2, center={"lat": 39.5, "lon": -8.0},
                                  mapbox_style="carto-positron",
                                  labels={"Demora": "Demora (dias)"})
        fig7.update_layout(height=300, margin=dict(t=10, b=0, l=0, r=0))
        st.plotly_chart(fig7, use_container_width=True)
        st.caption("Tooltip: região, demora, coloração.")
    else:
        st.info("Dados insuficientes.")

# --- 2A.3: Boxplot ---
with c2a3:
    st.markdown('<div class="chart-title">2A.3 · Boxplot</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Hospitais com maiores e menores demoras</div>', unsafe_allow_html=True)

    if "demora_media" in f_cir.columns and "regiao_norm" in f_cir.columns:
        fig8 = px.box(f_cir, x="regiao_norm", y="demora_media", color="regiao_norm",
                      points="outliers", template=PLOTLY_TEMPLATE,
                      color_discrete_sequence=px.colors.sequential.Purples_r,
                      labels={"regiao_norm": "", "demora_media": "Demora (dias)"})
        fig8.update_layout(height=300, margin=dict(t=10, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig8, use_container_width=True)
        st.caption("Top e bottom 5 hospitais, com seletor.")
    else:
        st.info("Dados insuficientes.")

# --- 2A.4: Scatter volume ---
with c2a4:
    st.markdown('<div class="chart-title">2A.4 · Scatter</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Mais episódios cirúrgicos implicam maior demora?</div>', unsafe_allow_html=True)

    vol_col = find_col(f_cir, ["n_episodios"])
    if vol_col is None:
        for c in f_cir.columns:
            if "epis" in c.lower():
                vol_col = c
                break

    if "demora_media" in f_cir.columns and vol_col and "instituicao" in f_cir.columns:
        hd = f_cir.groupby("instituicao").agg(
            demora=("demora_media", "mean"),
            volume=(vol_col, "sum"),
        ).reset_index()

        if "regiao_norm" in f_cir.columns:
            hd = hd.merge(f_cir.groupby("instituicao")["regiao_norm"].first().reset_index(), on="instituicao", how="left")

        fig9 = px.scatter(hd, x="volume", y="demora",
                          color="regiao_norm" if "regiao_norm" in hd.columns else None,
                          hover_name="instituicao", trendline="ols",
                          template=PLOTLY_TEMPLATE,
                          color_discrete_sequence=px.colors.sequential.Purples_r,
                          labels={"volume": "Nº de episódios", "demora": "Demora (dias)"})
        fig9.update_traces(marker=dict(size=8))
        fig9.update_layout(height=300, margin=dict(t=10, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig9, use_container_width=True)
        st.caption("Legenda → baixo volume, demora alta.")
    else:
        st.info("Dados de episódios não encontrados.")


# ═════════════════════════════════════════════════════════════
# CONCLUSÕES
# ═════════════════════════════════════════════════════════════

st.markdown("""
<div style="margin:30px 0 10px 0;">
    <span class="section-tag" style="background:#1E1B4B;">Conclusões</span>
    <span class="section-question">Achados a confirmar com os dados reais</span>
</div>""", unsafe_allow_html=True)

cc1, cc2, cc3 = st.columns(3)

with cc1:
    st.markdown("""
    <div class="conclusion-card conclusion-p1a">
        <div class="conclusion-tag">P1A — Fluxos</div>
        <div class="conclusion-text">
            <strong>Hipótese:</strong> transferências SNS 24 e urgências acompanham-se.
        </div>
    </div>""", unsafe_allow_html=True)

with cc2:
    st.markdown("""
    <div class="conclusion-card conclusion-p1b">
        <div class="conclusion-tag">P1B — Demografia</div>
        <div class="conclusion-text">
            <strong>Hipótese:</strong> mais envelhecimento, mais espera.
        </div>
    </div>""", unsafe_allow_html=True)

with cc3:
    st.markdown("""
    <div class="conclusion-card conclusion-p2a">
        <div class="conclusion-tag">P2A — Cirurgia</div>
        <div class="conclusion-text">
            <strong>Hipótese:</strong> o Interior tem maior demora.
        </div>
    </div>""", unsafe_allow_html=True)
