# 1) Imports
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 2) Carregar dados, embeddings e modelo
df = pd.read_json("dados/noticias_limpas.json")
X = np.load("dados/embeddings.npy")
assert X.shape[0] == len(df)          # df e X têm que estar alinhados
modelo = SentenceTransformer("intfloat/multilingual-e5-base")
mask = df["texto"].str.split().str.len() >= 10
df = df[mask].reset_index(drop=True)
X = X[mask.to_numpy()]
# 3) A função de busca
def buscar(consulta, k=3):
    q = modelo.encode("query: " + consulta, normalize_embeddings=True)
    scores = X @ q                     # cosseno, pois os vetores estão normalizados
    top = np.argsort(-scores)[:k]
    return df.iloc[top][["id", "titulo", "categoria"]].assign(score=scores[top])

# 4) As queries e a execução (só roda se o arquivo for executado diretamente)
QUERIES = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "o aumento do pib no brasil",
]

if __name__ == "__main__":
    pd.set_option("display.max_colwidth", None)
    with open("resultados/resultados_busca.txt", "w", encoding="utf-8") as f:
        for q in QUERIES:
            bloco = f'Query: "{q}"\n{buscar(q).to_string()}\n'
            print(bloco)
            f.write(bloco + "\n")
print(buscar("o aumento do PIB no Brasil"))

