import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_json("dados/noticias_limpas.json")
entradas = ("passage: " + df["titulo"] + ". " + df["texto"]).tolist()

modelo = SentenceTransformer("intfloat/multilingual-e5-base")
X = modelo.encode(entradas, normalize_embeddings=True, batch_size=32, show_progress_bar=True)

np.save("dados/embeddings.npy", X)
