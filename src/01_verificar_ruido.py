import pandas as pd

df = pd.read_json("dados/noticias_limpas.json")

padroes = r"Leia também|Fonte:|Compartilhe|Publicidade|Assine|newsletter|Todos os direitos|Por Redação|Atualizado em|Publicado em|Nota à Imprensa|dataLayer|&nbsp|<|>"

sujos = df[df["texto"].str.contains(padroes, case=False, regex=True)]
print(len(sujos), "textos com resíduo")
print(sujos[["id", "texto"]])

#Ruído novo
from collections import Counter

contagem = Counter()
for texto in df["texto"]:
    for frase in texto.split(". "):
        contagem[frase.strip()] += 1

for frase, n in contagem.most_common(10):
    if n > 1:
        print(n, frase)
#Tamanho e começo dos textos
df["n_palavras"] = df["texto"].str.split().str.len()
print(df["n_palavras"].describe())
print(df.nsmallest(5, "n_palavras")[["id", "n_palavras", "texto"]])   # textos suspeitos de curtos
print(df[df["texto"].str.match(r"^[\[\d]")]["id"].tolist())            # começando com data/colchete