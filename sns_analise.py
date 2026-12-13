"""Preparação e visualizações partilhadas pelo notebook e pelo dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

MESES_FLUXOS = pd.date_range("2025-09-01", "2026-08-01", freq="MS")
INICIO_ESPERA = pd.Timestamp("2025-12-01")
FIM_ESPERA = pd.Timestamp("2026-12-01")  # Limite exclusivo.
MES_CIRURGIA = pd.Timestamp("2026-08-01")
TIPOS_URGENCIA = {
    "urgencias_geral": "Geral",
    "urgencias_pediatricas": "Pediátrica",
    "urgencia_obstetricia": "Obstétrica",
    "urgencia_psiquiatrica": "Psiquiátrica",
}
REGIOES = ["Norte", "Centro", "Lisboa e Vale do Tejo", "Alentejo", "Algarve"]
COORDENADAS = dict(zip(REGIOES, [(41.3, -8.2), (40.2, -8.0), (38.8, -9.0),
                                 (38.3, -7.8), (37.1, -8.0)]))


def normalizar_regiao(regiao):
    return (regiao.str.replace(r"^(ARS |Região de Saúde (?:do |de )?)", "", regex=True)
            .replace("LVT", "Lisboa e Vale do Tejo"))


def preparar_registos(df, data, indicadores, *, institucional=False):
    df = df.rename(columns=indicadores).copy()
    df["data_parsed"] = pd.to_datetime(df[data], errors="raise").dt.to_period("M").dt.to_timestamp()
    colunas = ["data_parsed", *indicadores.values()]
    if institucional:
        df["regiao_norm"] = normalizar_regiao(df["regiao"])
        df = df[df["regiao_norm"].isin(REGIOES)]
        colunas += ["instituicao", "regiao_norm"]
    df = df[colunas].drop_duplicates()
    chave = ["data_parsed", "instituicao"] if institucional else ["data_parsed"]
    if df[chave].isna().any().any() or df.duplicated(chave).any():
        raise ValueError(f"Chaves mensais em falta ou em conflito: {chave}")
    for coluna in indicadores.values():
        df[coluna] = pd.to_numeric(df[coluna], errors="raise")
        if df[coluna].lt(0).any() or np.isinf(df[coluna]).any():
            raise ValueError(f"Valores negativos ou infinitos em {coluna}")
    return df.sort_values(chave).reset_index(drop=True)


def fluxos_mensais(sns24, urgencias):
    chamadas = sns24.set_index("data_parsed")["chamadas_transferidas"]
    por_mes = urgencias.groupby("data_parsed")["total_urgencias"]
    cobertura_completa = por_mes.count().eq(urgencias["instituicao"].nunique())
    atendimentos = por_mes.sum(min_count=1).where(cobertura_completa)
    return pd.concat([chamadas, atendimentos], axis=1).reindex(MESES_FLUXOS).rename_axis("Mês")


def mensalizar_urgencias(acumulados):
    """Em janeiro usar o valor publicado. Nos outros meses subtrair o mês anterior."""
    primeiro = MESES_FLUXOS[0] - pd.offsets.MonthBegin()
    dados = acumulados[acumulados["data_parsed"].between(primeiro, MESES_FLUXOS[-1])]
    colunas = [*TIPOS_URGENCIA, "total_urgencias"]
    anterior = dados[["instituicao", "data_parsed", *colunas]].copy()
    anterior["data_parsed"] += pd.offsets.MonthBegin()
    mensal = dados[dados["data_parsed"].isin(MESES_FLUXOS)].merge(
        anterior, on=["instituicao", "data_parsed"], how="left", suffixes=("", "_anterior"),
        validate="one_to_one")
    janeiro = mensal["data_parsed"].dt.month.eq(1)
    for coluna in colunas:
        diferenca = mensal[coluna].sub(mensal.pop(f"{coluna}_anterior"))
        mensal[coluna] = mensal[coluna].where(janeiro, diferenca).where(
            janeiro | diferenca.ge(0))
    return mensal


def grafico_fluxos(fluxos):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Transferências CODU → SNS 24", "Atendimentos nas urgências"))
    rotulos = ("Transferências", "Atendimentos")
    for linha, (nome, rotulo, cor) in enumerate(zip(fluxos, rotulos, ["#6B21A8", "#A855F7"]), 1):
        fig.add_trace(go.Scatter(
            x=fluxos.index, y=fluxos[nome], mode="lines+markers",
            name=rotulo, line_color=cor,
            hovertemplate=f"%{{x|%Y-%m}}<br>{rotulo}: %{{y:,.0f}}<extra></extra>",
        ), row=linha, col=1)
        fig.update_yaxes(title_text="Número", row=linha, col=1)
    return fig.update_layout(template="plotly_white", showlegend=False, hovermode="x unified",
                             height=440)


def grafico_bimestres(urgencias, tipos, *, permitir_parciais=False, relativo=False):
    meses = MESES_FLUXOS[::2]
    regioes = [regiao for regiao in REGIOES if regiao in urgencias["regiao_norm"].unique()]
    dados = urgencias.assign(bimestre=urgencias["data_parsed"].dt.month.map(
        lambda mes: mes if mes % 2 else mes - 1))
    dados["bimestre"] = pd.to_datetime({"year": dados["data_parsed"].dt.year,
                                       "month": dados["bimestre"], "day": 1})
    agrupados = dados.groupby(["regiao_norm", "bimestre", "data_parsed"])
    esperadas = dados.groupby("regiao_norm")["instituicao"].nunique()
    contagens = agrupados[list(tipos)].count()
    completas = contagens.eq(contagens.index.get_level_values("regiao_norm").map(esperadas), axis=0)
    mensais = agrupados[list(tipos)].sum(min_count=1)
    if not permitir_parciais:
        mensais = mensais.where(completas)
    cobertura = contagens.groupby(level=["regiao_norm", "bimestre"]).sum()
    denominador = cobertura.index.get_level_values("regiao_norm").map(esperadas) * 2
    cobertura = cobertura.div(denominador, axis=0).mul(100)
    grupos = mensais.groupby(level=["regiao_norm", "bimestre"])
    totais = grupos.sum(min_count=2)

    matrizes = {}
    matrizes_plot = {}
    for tipo in tipos:
        matriz = totais[tipo].unstack().reindex(index=regioes, columns=meses)
        matrizes[tipo] = matriz
        if relativo:
            media_regiao = matriz.mean(axis=1)
            matrizes_plot[tipo] = (
                matriz.sub(media_regiao, axis=0)
                .div(media_regiao.where(media_regiao.gt(0)), axis=0)
                .mul(100)
            )
        else:
            matrizes_plot[tipo] = matriz

    if relativo:
        valores_validos = [m.to_numpy(dtype=float) for m in matrizes_plot.values()]
        todos = np.concatenate([v.ravel() for v in valores_validos]) if valores_validos else np.array([])
        todos = todos[~np.isnan(todos)]
        limite = float(np.max(np.abs(todos))) if todos.size else 1.0
        if limite <= 0:
            limite = 1.0
        coloraxis = dict(
            colorscale="RdBu_r", cmid=0, cmin=-limite, cmax=limite,
            colorbar=dict(title="Var. vs. média (%)"),
        )
    else:
        maximo = totais.max().max()
        coloraxis = dict(
            colorscale="Purples", cmin=0,
            cmax=maximo if pd.notna(maximo) and maximo > 0 else 1,
            colorbar=dict(title="Atendimentos"),
        )

    colunas = min(2, len(tipos))
    fig = make_subplots(rows=(len(tipos) + 1) // 2, cols=colunas,
                        subplot_titles=list(tipos.values()), horizontal_spacing=0.07,
                        vertical_spacing=0.25 if len(tipos) > 2 else 0.1)
    for i, tipo in enumerate(tipos):
        matriz = matrizes[tipo]
        matriz_plot = matrizes_plot[tipo]
        cobertura_matriz = cobertura[tipo].unstack().reindex(index=regioes, columns=meses)
        arr_plot = matriz_plot.to_numpy(dtype=float)
        if relativo:
            customdata = np.stack([cobertura_matriz.to_numpy(dtype=float), matriz.to_numpy(dtype=float)], axis=-1)
            texto = [["s/d" if np.isnan(v) else f"{v:+.1f}%" for v in linha] for linha in arr_plot]
            hover = ("%{y} · %{x}<br>Variação vs. média regional: %{z:+.1f}%"
                     "<br>Atendimentos: %{customdata[1]:,.0f}"
                     "<br>Cobertura instituição–mês: %{customdata[0]:.1f}%<extra></extra>")
        else:
            customdata = cobertura_matriz.to_numpy(dtype=float)
            texto = np.where(np.isnan(arr_plot), "s/d", "")
            hover = ("%{y} · %{x}<br>Atendimentos: %{z:,.0f}"
                     "<br>Cobertura instituição–mês: %{customdata:.1f}%<extra></extra>")

        fig.add_trace(go.Heatmap(z=arr_plot, y=matriz_plot.index,
                                 x=meses.strftime("%Y-%m"), coloraxis="coloraxis",
                                 customdata=customdata,
                                 text=texto, texttemplate="%{text}",
                                 textfont=dict(color="#64748B", size=12),
                                 hovertemplate=hover,
                                 hoverongaps=False), row=i // colunas + 1, col=i % colunas + 1)
        fig.update_xaxes(type="category", tickmode="array", tickvals=meses.strftime("%Y-%m"),
                         ticktext=[f"{m:%m/%y}–{m + pd.offsets.MonthBegin():%m/%y}" for m in meses],
                         tickangle=-35, row=i // colunas + 1, col=i % colunas + 1)
        if i % colunas:
            fig.update_yaxes(showticklabels=False, row=i // colunas + 1, col=i % colunas + 1)
    return fig.update_layout(template="plotly_white", height=310 if len(tipos) <= 2 else 540,
                             coloraxis=coloraxis)


def grafico_demografia(dados, *, metrica="media", cores=None):
    dados = dados.assign(regiao=normalizar_regiao(dados["ars"]))
    if metrica == "mediana":
        x_col, y_col = "mediana_envelhecimento", "mediana_espera"
        x_rot, y_rot = "Índice mediano municipal (Censos 2021)", "Espera mediana (min)"
    else:
        x_col, y_col = "indice_envelhecimento_medio", "tempo_espera_min"
        x_rot, y_rot = "Índice médio municipal (Censos 2021)", "Espera média (min)"
    hover_data = {"n_municipios": True, "dias_disponiveis": True, "regiao": False}
    labels = {
        x_col: x_rot, y_col: y_rot, "regiao": "Região de saúde",
        "n_municipios": "Municípios", "dias_disponiveis": "Dias observados",
    }
    if "minimo_y" in dados.columns:
        hover_data["minimo_y"] = ":.1f"
        labels["minimo_y"] = "Espera mín. (min)"
    if "maximo_y" in dados.columns:
        hover_data["maximo_y"] = ":.1f"
        labels["maximo_y"] = "Espera máx. (min)"
    fig = px.scatter(dados, x=x_col, y=y_col,
                     color="regiao", hover_name="regiao", template="plotly_white",
                     hover_data=hover_data, labels=labels, color_discrete_map=cores)
    return fig.update_traces(marker_size=13).update_layout(
        legend=dict(orientation="h", y=-0.26), margin=dict(b=115), height=440)


def mapa_regional(dados, valor, rotulo, *, hover=None, tamanho=None):
    dados = dados.assign(lat=dados["regiao_norm"].map({r: p[0] for r, p in COORDENADAS.items()}),
                         lon=dados["regiao_norm"].map({r: p[1] for r, p in COORDENADAS.items()}))
    return mapa_pontos(dados, valor, rotulo, nome="regiao_norm", hover=hover, tamanho=tamanho)


def coordenadas_instituicoes(dados):
    """Usa a posição publicada mais recente por instituição e região."""
    coordenadas = dados["localizacao_geografica"].str.extract(
        r"^\s*(?P<lat>-?\d+(?:\.\d+)?)\s*,\s*(?P<lon>-?\d+(?:\.\d+)?)\s*$"
    ).astype(float)
    dados = dados.assign(regiao_norm=normalizar_regiao(dados["regiao"]), **coordenadas)
    chave = ["regiao_norm", "instituicao"]
    validos = dados["lat"].between(-90, 90) & dados["lon"].between(-180, 180)
    return (dados.loc[validos].sort_values("tempo").drop_duplicates(chave, keep="last")
            [chave + ["lat", "lon"]])


def mapa_pontos(dados, valor, rotulo, *, nome, hover=None, aproximar=False, tamanho=None):
    dados = dados.dropna(subset=["lat", "lon"])
    centro, zoom = {"lat": 39.55, "lon": -8.1}, 5.3
    if aproximar and not dados.empty:
        centro = {"lat": (dados["lat"].min() + dados["lat"].max()) / 2,
                  "lon": (dados["lon"].min() + dados["lon"].max()) / 2}
        amplitude = max(dados["lon"].max() - dados["lon"].min(),
                        (dados["lat"].max() - dados["lat"].min()) / np.cos(np.radians(centro["lat"])),
                        0.075)
        zoom = min(11, np.log2(360 * 212 / (512 * amplitude)))
    kwargs = dict(lat="lat", lon="lon", color=valor, hover_name=nome,
                  custom_data=["regiao_norm"],
                  hover_data={"lat": False, "lon": False, "regiao_norm": False, **(hover or {})},
                  color_continuous_scale=["#DDD6FE", "#A855F7", "#6B21A8", "#2E1065"],
                  color_discrete_sequence=["#6B21A8"],
                  zoom=zoom, center=centro,
                  labels={valor: rotulo, "indice_envelhecimento_medio": "Índice médio",
                          "mediana_envelhecimento": "Índice mediano",
                          "minimo_y": "Espera mín. (min)", "maximo_y": "Espera máx. (min)",
                          "n_episodios": "Episódios", "total_urgencias": "Atendimentos (12m)"})
    if tamanho:
        kwargs["size"] = tamanho
        kwargs["size_max"] = 22
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(dados, map_style="carto-voyager", **kwargs)
        fig.update_layout(map_domain_y=[0.23, 1] if valor else [0, 1])
    else:
        fig = px.scatter_mapbox(dados, mapbox_style="carto-voyager", **kwargs)
        fig.update_layout(mapbox_domain_y=[0.23, 1] if valor else [0, 1])
    if tamanho is None:
        fig.update_traces(marker_size=13 if aproximar else 19)
    return fig.update_traces(marker_opacity=0.85 if tamanho else 1).update_layout(
        height=370, margin=dict(t=0, b=12, l=0, r=0), uirevision=nome,
        coloraxis_colorbar=dict(orientation="h", x=0.5, xanchor="center", y=0.02,
                               yanchor="bottom", title_side="top", len=0.86, thickness=9))


def demora_agregada(dados, grupos):
    """Total de dias dividido pelo total de episódios do mesmo período."""
    # Numerador e denominador devem pertencer aos mesmos registos válidos.
    validos = dados[["n_dias", "n_episodios"]].notna().all(axis=1)
    totais = dados.loc[validos].groupby(grupos, as_index=False)[["n_dias", "n_episodios"]].sum(min_count=1)
    totais["demora_media"] = totais["n_dias"].div(totais["n_episodios"].where(
        totais["n_episodios"].gt(0)))
    return totais


def evolucao_cirurgia(dados, mes_limite=MES_CIRURGIA.month, *, anos=None, cores=None):
    comparaveis = dados[dados["data_parsed"].dt.month.le(mes_limite)]
    if anos is not None:
        comparaveis = comparaveis[comparaveis["data_parsed"].dt.year.isin(anos)]
    evolucao = demora_agregada(comparaveis, ["data_parsed", "regiao_norm"])
    evolucao["Ano"] = evolucao["data_parsed"].dt.year.astype(str)
    evolucao["Mês"] = evolucao["data_parsed"].dt.month
    fig = px.line(evolucao, x="Mês", y="demora_media", color="regiao_norm", line_dash="Ano",
                  markers=True, template="plotly_white",
                  color_discrete_map=cores,
                  line_dash_map={"2025": "solid", "2026": "dot"},
                  labels={"demora_media": "Demora acumulada (dias)", "regiao_norm": "Região"})
    meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
    return fig.update_traces(hovertemplate="%{y:.2f} dias").update_xaxes(
        tickvals=list(range(1, mes_limite + 1)), ticktext=meses[:mes_limite],
        range=[0.65, max(1.35, mes_limite + 0.35)],
    ).update_layout(
        hovermode="x unified", legend=dict(orientation="h", x=0, y=-0.22, title_text=""),
        margin=dict(t=12, b=80, l=8, r=8), height=440,
    )
