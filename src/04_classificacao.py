"""Etapa 4 - classificação de temas com TF-IDF + Regressão Logística.
Rodar da raiz do repositório:  python src/04_classificacao.py
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

df = pd.read_json("dados/noticias_limpas.json")
df["entrada"] = df["titulo"] + ". " + df["texto"]          # título + corpo

rot = df[df["categoria"].notna()].reset_index(drop=True)   # 48 rotuladas (treino/avaliação)
sem = df[df["categoria"].isna()].reset_index(drop=True)    # 13 sem categoria (alvo)


def pipeline(**tfidf):
    # TF-IDF dentro do Pipeline: é recalculado em cada fold, sem vazar o conjunto de teste
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", sublinear_tf=True, **tfidf)),
        ("clf", LogisticRegression(max_iter=1000, C=10)),
    ])


# 1) Validação: mesmos folds usados nos embeddings (4 folds x 10 repetições, seed 0)
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=0)
configs = {
    "palavras (1-gram)": dict(ngram_range=(1, 1)),
    "palavras + bigramas": dict(ngram_range=(1, 2)),
    "1-gram, min_df=2": dict(ngram_range=(1, 1), min_df=2),
}
for nome, params in configs.items():
    s = cross_val_score(pipeline(**params), rot["entrada"], rot["categoria"], cv=cv, scoring="f1_macro")
    print(f"{nome:22s} f1_macro = {s.mean():.3f} ± {s.std():.3f}")

# 2) Detalhe do modelo escolhido (uma rodada de 4 folds, uma previsão por notícia)
escolhido = pipeline(ngram_range=(1, 1))
pred = cross_val_predict(escolhido, rot["entrada"], rot["categoria"],
                         cv=RepeatedStratifiedKFold(n_splits=4, n_repeats=1, random_state=0))
print("\n", classification_report(rot["categoria"], pred, zero_division=0))
rotulos = sorted(rot["categoria"].unique())
print(pd.DataFrame(confusion_matrix(rot["categoria"], pred, labels=rotulos),
                   index=[f"real: {r[:14]}" for r in rotulos], columns=[r[:6] for r in rotulos]))

# 3) Análise dos erros
erros = rot.assign(prevista=pred)[rot["categoria"] != pred]
print(f"\n{len(erros)} erros em {len(rot)}:")
print(erros[["id", "titulo", "categoria", "prevista"]].to_string(index=False, max_colwidth=60))

# 4) Modelo final (todas as 48) -> previsões para as 13 sem categoria
escolhido.fit(rot["entrada"], rot["categoria"])
proba = escolhido.predict_proba(sem["entrada"])
sem["categoria_prevista"] = escolhido.classes_[proba.argmax(axis=1)]
sem["confianca"] = proba.max(axis=1).round(3)
sem[["id", "categoria_prevista", "confianca"]].to_csv("resultados/previsoes.csv", index=False)
print("\n", sem[["id", "titulo", "categoria_prevista", "confianca"]].to_string(index=False, max_colwidth=55))
