# SNS — Visualização de Dados

## Executar

Ambiente validado: Python 3.12. A partir da pasta do projeto, no PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abrir o endereço indicado pelo Streamlit (normalmente http://localhost:8501).
Os CSV preparados estão incluídos: o dashboard funciona sem descarregar dados.
As bases cartográficas dos mapas precisam de Internet. Para terminar, usar Ctrl+C.

## Reproduzir a análise

Abrir `VD_Projeto_SNS.ipynb` no Jupyter/VS Code, selecionar o ambiente instalado e
executar todas as células por ordem a partir da raiz do projeto. O notebook usa as
extrações oficiais em `data/raw`, os dados do INE e a tabela PDF de correspondência
municipal incluídos, e regenera `data/prepared`. O manifesto dos CSV de origem
regista URL, filtro, data UTC e SHA-256. `SNS_DATA_DIR` permite usar outra pasta de
CSV com os mesmos nomes técnicos e esquemas.

Para atualizar as extrações oficiais, executar `python obter_dados.py` e voltar a
executar o notebook. Os períodos são fixos para preservar comparabilidade; estão
definidos em `sns_analise.py` e nos filtros de `obter_dados.py`. Atualizar os períodos
exige rever os dois ficheiros, a cobertura e as conclusões documentadas.

Execução automática do notebook, com o ambiente ativado:

```powershell
python -c "import nbformat; from nbclient import NotebookClient; p='VD_Projeto_SNS.ipynb'; n=nbformat.read(p,as_version=4); NotebookClient(n,timeout=180,kernel_name='python3').execute(); nbformat.write(n,p)"
```

## Verificar

```powershell
python -m unittest discover -s tests -v
```

Os testes cobrem conversão dos acumulados, reinício anual, lacunas, revisões
negativas, cobertura institucional, médias ponderadas, integridade das extrações
e filtros do dashboard para todas as regiões, tipos, meses e instituições.

O notebook documenta as fontes, as questões, as escolhas visuais, os resultados
e as limitações exigidos no enunciado. O código partilhado está em `sns_analise.py`;
`app.py` contém a interface Streamlit.
