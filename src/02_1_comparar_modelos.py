import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

dados = json.load(open("dados/noticias_limpas.json", encoding="utf-8"))
rot = [d for d in dados if d["categoria"]]
textos = [d["titulo"] + ". " + d["texto"] for d in rot]
y = [d["categoria"] for d in rot]

modelos = {
    "paraphrase-multilingual-mpnet-base-v2": "",
    "intfloat/multilingual-e5-base": "query: ",
    "intfloat/multilingual-e5-small": "query: ",
}

cv = StratifiedKFold(4, shuffle=True, random_state=0)
for nome, prefixo in modelos.items():
    m = SentenceTransformer(nome)
    emb = m.encode([prefixo + t for t in textos], normalize_embeddings=True)
    pred = cross_val_predict(LogisticRegression(max_iter=1000), emb, y, cv=cv)
    print(f"{nome:42s} acc={accuracy_score(y, pred):.2f} "
          f"f1_macro={f1_score(y, pred, average='macro'):.2f} "
          f"dim={emb.shape[1]} max_seq={m.max_seq_length}")

m = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
n_tokens = [len(m.tokenizer(t)["input_ids"]) for t in textos]
print(f"{np.mean(np.array(n_tokens) > 128):.0%} das notícias passam de 128 tokens "
      f"(mediana={int(np.median(n_tokens))}, máx={max(n_tokens)})")

cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=0)
for nome, prefixo in modelos.items():
    emb = SentenceTransformer(nome).encode([prefixo + t for t in textos], normalize_embeddings=True)
    s = cross_val_score(LogisticRegression(max_iter=1000), emb, y, cv=cv, scoring="f1_macro")
    print(f"{nome:42s} f1_macro = {s.mean():.3f} ± {s.std():.3f}")