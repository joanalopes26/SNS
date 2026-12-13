"""Regressões de integridade analítica e testes das interações do dashboard."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from sns_analise import (MESES_FLUXOS, TIPOS_URGENCIA, demora_agregada,
                         fluxos_mensais, grafico_bimestres, grafico_demografia,
                         mensalizar_urgencias, preparar_registos)

RAIZ = Path(__file__).resolve().parents[1]


class Transformacoes(unittest.TestCase):
    def test_acumulados_viragem_ano_lacuna_revisao(self):
        # Dezembro usa diferença, janeiro reinicia, março não inventa fevereiro.
        valores = [100, 130, 170, 15, 50, 40]
        df = pd.DataFrame({"data_parsed": pd.to_datetime([
            "2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01",
            "2026-03-01", "2026-04-01"]), "instituicao": "A"})
        for coluna in [*TIPOS_URGENCIA, "total_urgencias"]:
            df[coluna] = valores
        mensal = mensalizar_urgencias(df).set_index("data_parsed")["total_urgencias"]
        self.assertEqual(mensal.loc["2025-12-01"], 40)
        self.assertEqual(mensal.loc["2026-01-01"], 15)
        self.assertTrue(pd.isna(mensal.loc["2026-03-01"]))
        self.assertTrue(pd.isna(mensal.loc["2026-04-01"]))

    def test_media_ponderada_e_registos_incompletos(self):
        df = pd.DataFrame({"regiao": ["A"] * 4 + ["B"],
                           "n_dias": [10, 90, 999, np.nan, 0],
                           "n_episodios": [10, 30, np.nan, 1000, 0]})
        resultado = demora_agregada(df, "regiao").set_index("regiao")
        self.assertEqual(resultado.loc["A", "demora_media"], 2.5)
        self.assertTrue(pd.isna(resultado.loc["B", "demora_media"]))

    def test_chaves_conflitantes_e_valores_invalidos(self):
        for valores in ([1, 2], [-1, -1], [float("inf"), float("inf")]):
            df = pd.DataFrame({"tempo": ["2026-01"] * 2, "valor": valores})
            with self.assertRaises(ValueError):
                preparar_registos(df, "tempo", {"valor": "valor"})

    def test_cobertura_fluxos_e_heatmap(self):
        df = pd.DataFrame({"instituicao": ["A", "B", "A", "B"],
                           "regiao_norm": "Norte", "data_parsed": pd.to_datetime([
                               "2025-09-01", "2025-09-01", "2025-10-01", "2025-10-01"]),
                           "total_urgencias": [10, 20, 15, np.nan],
                           "urgencias_geral": [10, 20, 15, np.nan]})
        chamadas = pd.DataFrame({"data_parsed": MESES_FLUXOS, "chamadas_transferidas": 1})
        fluxo = fluxos_mensais(chamadas, df)
        self.assertEqual(fluxo.loc["2025-09-01", "total_urgencias"], 30)
        self.assertTrue(pd.isna(fluxo.loc["2025-10-01", "total_urgencias"]))
        figura = grafico_bimestres(df, {"urgencias_geral": "Geral"})
        self.assertTrue(np.isnan(figura.data[0].z[0, 0]))
        parcial = grafico_bimestres(df, {"urgencias_geral": "Geral"}, permitir_parciais=True)
        self.assertEqual(parcial.data[0].z[0, 0], 45)
        self.assertEqual(parcial.data[0].customdata[0, 0], 75)
        df.loc[3, "urgencias_geral"] = 25
        figura = grafico_bimestres(df, {"urgencias_geral": "Geral"})
        self.assertEqual(figura.data[0].z[0, 0], 70)

        # Modo relativo (% face à média regional) com dois bimestres completos (100 e 200 -> -33.3% e +33.3%).
        df_rel = pd.DataFrame({
            "instituicao": ["A", "A", "A", "A"],
            "regiao_norm": "Norte",
            "data_parsed": pd.to_datetime(["2025-09-01", "2025-10-01", "2025-11-01", "2025-12-01"]),
            "urgencias_geral": [50, 50, 100, 100],
        })
        fig_rel = grafico_bimestres(df_rel, {"urgencias_geral": "Geral"}, relativo=True)
        self.assertTrue(np.isclose(fig_rel.data[0].z[0, 0], -100 / 3, atol=1e-6))
        self.assertTrue(np.isclose(fig_rel.data[0].z[0, 1], 100 / 3, atol=1e-6))

        # Modo mediana na demografia sem erro.
        df_demo = pd.DataFrame({
            "ars": ["ARS Norte", "ARS Centro"],
            "indice_envelhecimento_medio": [270.0, 320.0],
            "mediana_envelhecimento": [230.0, 300.0],
            "tempo_espera_min": [55.0, 65.0],
            "mediana_espera": [54.0, 64.0],
            "n_municipios": [85, 78],
            "dias_disponiveis": [365, 365],
        })
        fig_med = grafico_demografia(df_demo, metrica="mediana")
        self.assertEqual(len(fig_med.data), 2)

    def test_manifesto_e_dados_distribuidos(self):
        manifesto = json.loads((RAIZ / "data/raw/manifesto.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifesto), 4)
        for item in manifesto:
            ficheiro = RAIZ / "data/raw" / f"{item['dataset']}.csv"
            self.assertEqual(hashlib.sha256(ficheiro.read_bytes()).hexdigest(), item["sha256"])
        municipios = pd.read_csv(RAIZ / "data/prepared/municipios_ars_final.csv")
        self.assertEqual(len(municipios), 278)
        self.assertTrue(municipios["cod_str"].is_unique)
        self.assertFalse(municipios.isna().any().any())
        for nome in ("urgencias_12m", "cirurgia_periodo"):
            df = pd.read_csv(RAIZ / f"data/prepared/{nome}.csv")
            self.assertFalse(df.duplicated(["data_parsed", "instituicao"]).any())


class Dashboard(unittest.TestCase):
    def test_filtros_regioes_tipos_meses_e_instituicoes(self):
        app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.get("plotly_chart")), 9)
        self.assertEqual(len(app.sidebar.get("selectbox")), 0)

        # Intervalo de meses nos fluxos (2 meses -> fallback sem erro; 6 meses; repor 12 meses).
        opcoes_fluxos = app.select_slider(key="intervalo_fluxos").options
        app.select_slider(key="intervalo_fluxos").set_value((opcoes_fluxos[0], opcoes_fluxos[1])).run()
        self.assertEqual(list(app.exception), [])
        app.select_slider(key="intervalo_fluxos").set_value((opcoes_fluxos[0], opcoes_fluxos[5])).run()
        self.assertEqual(list(app.exception), [])
        app.select_slider(key="intervalo_fluxos").set_value((opcoes_fluxos[0], opcoes_fluxos[-1])).run()
        self.assertEqual(list(app.exception), [])

        # Modo relativo do heatmap.
        app.radio(key="modo_heatmap").set_value("Variação vs. média regional (%)").run()
        self.assertEqual(list(app.exception), [])
        app.radio(key="modo_heatmap").set_value("Volume absoluto").run()

        # Alternar Média vs. Mediana na demografia.
        app.radio(key="metrica_demo").set_value("Mediana").run()
        self.assertEqual(list(app.exception), [])
        app.radio(key="metrica_demo").set_value("Média").run()

        metricas = [m.value for m in app.metric]
        for regiao in app.selectbox(key="regiao_urgencias").options:
            app.selectbox(key="regiao_urgencias").select(regiao).run()
            self.assertEqual(list(app.exception), [], regiao)
            self.assertEqual([m.value for m in app.metric], metricas)

        urgencias = pd.read_csv(RAIZ / "data/prepared/urgencias_12m.csv")
        for regiao in ("Norte", "Centro", "Lisboa e Vale do Tejo", "Alentejo"):
            app.button_group(key="regiao_demo").set_value(regiao).run()
            self.assertEqual(list(app.exception), [], regiao)
            fig = json.loads(app.get("plotly_chart")[4].proto.spec)
            unidades = urgencias[urgencias["regiao_norm"].eq(regiao)]["instituicao"].nunique()
            self.assertEqual(len(fig["data"][0]["hovertext"]), unidades)
            self.assertGreater(fig["layout"]["map"]["zoom"], 5)
        app.button_group(key="regiao_demo").set_value("Todas").run()

        for indice in range(len(app.selectbox(key="mes_cirurgia").options)):
            app.selectbox(key="mes_cirurgia").select_index(indice).run()
            self.assertEqual(list(app.exception), [], f"mês {indice}")
        cirurgia = pd.read_csv(RAIZ / "data/prepared/cirurgia_periodo.csv")
        cirurgia = cirurgia[cirurgia["data_parsed"].eq("2026-08-01")]
        for regiao in app.selectbox(key="regiao_mapa_cirurgia").options[1:]:
            app.selectbox(key="regiao_mapa_cirurgia").select(regiao).run()
            self.assertEqual(list(app.exception), [], regiao)
            fig = json.loads(app.get("plotly_chart")[6].proto.spec)
            unidades = cirurgia[cirurgia["regiao_norm"].eq(regiao)]["instituicao"].nunique()
            self.assertEqual(len(fig["data"][0]["hovertext"]), unidades)
            self.assertGreater(fig["layout"]["map"]["zoom"], 5)
        app.selectbox(key="regiao_mapa_cirurgia").select("Todas").run()

        for regiao in app.multiselect(key="regiao_evolucao").options:
            app.multiselect(key="regiao_evolucao").set_value([regiao]).run()
            chave = f"evolucao_{regiao}"
            for instituicao in app.selectbox(key=chave).options[1:]:
                app.selectbox(key=chave).select(instituicao).run()
                self.assertEqual(list(app.exception), [], instituicao)
        app.multiselect(key="regiao_evolucao").set_value(["Norte", "Algarve"]).run()
        self.assertEqual(list(app.exception), [])
        app.multiselect(key="regiao_evolucao").set_value(["Algarve"]).run()
        app.button_group(key="anos_cirurgia").set_value([2026]).run()
        fig = json.loads(app.get("plotly_chart")[5].proto.spec)
        self.assertEqual(len(fig["data"]), 1)
        self.assertIn("2026", fig["data"][0]["name"])
        app.button_group(key="anos_cirurgia").set_value([]).run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any("pelo menos um ano" in aviso.value for aviso in app.info))
        app.button_group(key="anos_cirurgia").set_value([2025, 2026]).run()

        app.selectbox(key="regiao_ranking").select("Centro").run()
        self.assertEqual(list(app.exception), [])
        opcoes_centro = app.selectbox(key="instituicao_ranking").options
        dao_lafoes = next(o for o in opcoes_centro if "Dão-Lafões" in o)
        app.selectbox(key="instituicao_ranking").select(dao_lafoes).run()
        self.assertEqual(list(app.exception), [])
        pesquisa = app.dataframe[0].value
        self.assertEqual(pesquisa["Região de saúde"].tolist(), ["Centro"])
        self.assertIn("Dão-Lafões", pesquisa["Instituição"].iloc[0])
        app.selectbox(key="instituicao_ranking").select("Todas").run()
        app.selectbox(key="regiao_ranking").select("Todas").run()

        # Linha de referência, Top N ajustável e ordenação.
        app.checkbox(key="ref_cirurgia").set_value(False).run()
        self.assertEqual(list(app.exception), [])
        app.checkbox(key="ref_cirurgia").set_value(True).run()
        app.slider(key="top_n_cirurgia").set_value(10).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.dataframe[0].value), 10)
        maiores = app.dataframe[0].value["Demora (dias)"].tolist()
        self.assertEqual(maiores, sorted(maiores, reverse=True))
        app.radio(key="ordem_cirurgia").set_value("Menores demoras").run()
        menores = app.dataframe[0].value["Demora (dias)"].tolist()
        self.assertEqual(menores, sorted(menores))


if __name__ == "__main__":
    unittest.main()
