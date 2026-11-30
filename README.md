# O que é este repositório?

Neste repositório, há os scripts de interesse para realizar a análise dos dados sobre a jornada digital dos usuários nas plataformas da DASA, uma grande empresa de medicina diagnóstica no Brasil.

# Repository set up

Pré-requisito: Python 3.13 instalado.

1. Na pasta do repositório, crie o ambiente virtual:

```bash
python3 -m venv .venv
```

2. Ative o ambiente virtual:

```bash
source .venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Coloque a base bruta `base_jornada_agendamento.xlsx` na pasta `data/` (ela não é versionada) e gere as bases limpas:

```bash
python ETL.py
```

5. Abra os notebooks no Cursor (ou VS Code) e selecione o kernel `.venv`.

# Scripts

- **ETL.py**: processo de extração, transformação e inserção dos dados crus em novas bases de dados, prontas para análise. Os outputs principais são a base granular limpa, por etapa da jornada de usuário, e uma base agregada, por sessão.
- **functions.py**: registra todas as funções que calculam os indicadores de interesse e desenham as visualizações para tais indicadores.
- **analise.ipynb**: o notebook que aplica tais funções.
- **metodologia.ipynb**: o notebook que explica a fórmula para cada indicador de uma forma mais amigável que functions.py.
