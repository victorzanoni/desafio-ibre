"""Etapa 1 - limpeza dos textos e remoção de duplicatas.
Rodar da raiz do repositório:  python src/01_limpeza.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ENTRADA = Path("dados/noticias_brutas.json")
SAIDA = Path("dados/noticias_limpas.json")

# Linhas que não são conteúdo da notícia (identificadas na inspeção dos dados)
PREFIXOS_RUIDO = (
    "Leia também", "Fonte:", "Compartilhe", "Publicidade", "Receba as notícias",
    "Todos os direitos", "Por Redação", "Atualizado em", "Publicado em",
)
# Linha que é só uma data com rótulo curto: "30/10/2024 – Nota à Imprensa", "[26/09/2024 11:15]"
DATA_SOLTA = re.compile(r"^\[?\d{1,2}/\d{1,2}/\d{4}[^.]{0,40}$")


def limpar_html(html):
    soup = BeautifulSoup(html, "html.parser")

    # 1) remove o que nunca é conteúdo: scripts, rodapés e a data de publicação
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(class_=["rodape", "data-publicacao"]):
        tag.decompose()

    # 2) marca quebra de linha só nas tags de bloco (assim <strong> não corta a frase)
    for tag in soup.find_all(["p", "div", "br"]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    # 3) linha a linha: normaliza espaços (o split() também resolve o &nbsp;) e descarta ruído
    linhas = []
    for linha in soup.get_text().split("\n"):
        linha = " ".join(linha.split())
        if not linha or linha.startswith(PREFIXOS_RUIDO) or DATA_SOLTA.match(linha):
            continue
        linhas.append(linha)
    return " ".join(linhas)


with open(ENTRADA, encoding="utf-8") as f:
    df = pd.DataFrame(json.load(f))

df["texto"] = df["texto"].map(limpar_html)
df["titulo"] = df["titulo"].str.strip()

# Duplicatas: mesmo título; fica a cópia original (a fonte "Replicado de ..." sai)
df["replicada"] = df["fonte"].str.startswith("Replicado")
n_antes = len(df)
df = (df.sort_values(["replicada", "id"])
        .drop_duplicates(subset="titulo", keep="first")
        .drop(columns="replicada")
        .sort_values("id"))

df.to_json(SAIDA, orient="records", force_ascii=False, indent=2)
print(f"{n_antes} -> {len(df)} notícias | rotuladas: {df['categoria'].notna().sum()} "
      f"| sem categoria: {df['categoria'].isna().sum()}")