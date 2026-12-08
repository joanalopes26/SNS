"""Regressões de integridade analítica e testes das interações do dashboard."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from sns_analise import (MESES_FLUXOS, TIPOS_URGENCIA, demora_agregada,
                         fluxos_mensais, grafico_bimestres, mensalizar_urgencias,
                         preparar_registos)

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
        app = AppTest.from_file(str(RAIZ / "app.py")).run(timeout=60)
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.get("plotly_chart")), 9)
        app.checkbox[0].set_value(True).run()
        self.assertEqual(list(app.exception), [])
        app.checkbox[0].set_value(False).run()
        metricas = [m.value for m in app.metric]
        # Todas as regiões, incluindo a demografia sem dados do Algarve.
        for regiao in app.selectbox[0].options:
            app.selectbox[0].select(regiao).run()
            self.assertEqual(list(app.exception), [], regiao)
            self.assertEqual([m.value for m in app.metric], metricas)
        app.selectbox[0].select("Todas").run()
        for tipo in app.selectbox[1].options:
            app.selectbox[1].select(tipo).run()
            self.assertEqual(list(app.exception), [], tipo)
        for indice in range(len(app.selectbox[3].options)):
            app.selectbox[3].select_index(indice).run()
            self.assertEqual(list(app.exception), [], f"mês {indice}")
        # Cada instituição deve funcionar também isoladamente.
        for instituicao in app.selectbox[2].options:
            app.selectbox[2].select(instituicao).run()
            self.assertEqual(list(app.exception), [], instituicao)
        app.selectbox[2].select("Todas").run()
        maiores = app.dataframe[0].value["Demora (dias)"].tolist()
        self.assertEqual(maiores, sorted(maiores, reverse=True))
        app.radio[0].set_value("Menores demoras").run()
        menores = app.dataframe[0].value["Demora (dias)"].tolist()
        self.assertEqual(menores, sorted(menores))


if __name__ == "__main__":
    unittest.main()
