"""Guardar as extrações oficiais necessárias para reproduzir o notebook."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

PASTA = Path(__file__).resolve().parent / "data" / "raw"
FILTROS = {
    "sns24": "data >= '2025-09-01' AND data < '2026-09-01'",
    "atendimentos-por-tipo-de-urgencia-hospitalar-link":
        "tempo >= '2025-08-01' AND tempo < '2026-09-01'",
    "monitorizacao-sazonal-csh": "periodo >= '2025-12-01' AND periodo < '2026-12-01'",
    "demora-media-antes-da-cirurgia": "tempo >= '2025-01-01' AND tempo < '2026-09-01'",
}


def descarregar():
    PASTA.mkdir(parents=True, exist_ok=True)
    manifesto = []
    for dataset, filtro in FILTROS.items():
        url = f"https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets/{dataset}/exports/csv"
        resposta = requests.get(url, params={"lang": "pt", "delimiter": ";", "where": filtro}, timeout=120)
        resposta.raise_for_status()
        caminho = PASTA / f"{dataset}.csv"
        caminho.write_bytes(resposta.content)
        manifesto.append({"dataset": dataset, "url": resposta.url,
                          "obtido_em_utc": datetime.now(timezone.utc).isoformat(),
                          "sha256": hashlib.sha256(resposta.content).hexdigest()})
        print(f"{dataset}: {len(resposta.content)} bytes")
    (PASTA / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    descarregar()
