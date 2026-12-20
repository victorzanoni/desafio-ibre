# Desafio FGV IBRE: busca semântica e classificação de notícias econômicas

Mini motor de busca semântico e classificador de temas aplicados a 63 notícias
(fictícias) sobre a economia brasileira em 2024.

## Como rodar

Requer Python 3.10+ (testado em 3.14). O primeiro uso do passo 2 baixa o modelo
de embeddings (precisa de internet uma vez; não usa API paga nem chave).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/01_limpeza.py          # dados/noticias_brutas.json -> dados/noticias_limpas.json
python src/02_2_embeddings.py     # -> dados/embeddings.npy
python src/03_busca.py            # -> resultados/resultados_busca.txt
python src/04_classificacao.py    # -> resultados/previsoes.csv
```

Rodar sempre da raiz do repositório. Scripts de apoio (não fazem parte do fluxo principal):

- `src/01_verificar_ruido.py`: checa se a limpeza deixou resíduos.
- `src/02_1_comparar_modelos.py`: compara os modelos de embedding (leva alguns minutos).

Contagens esperadas ao rodar: 63 → 61 notícias após a limpeza (48 rotuladas, 13 sem categoria).

## Estrutura

```
dados/        entrada, dados limpos e embeddings
src/          código, numerado na ordem de execução
resultados/   saída da busca e previsões
```

## Etapa 1: Limpeza

**O que encontrei nos dados brutos**
- HTML dentro do texto (`<p>`, `<br/>`, `<div>`, `<span>`), entidades como `&nbsp;` e scripts de rastreamento.
- Espaços e quebras de linha irregulares.
- Ruído que muda de notícia para notícia: rodapés ("Publicidade", "Assine a newsletter"), assinaturas, datas soltas, linhas "Leia também" e "Fonte:".
- Corpo da notícia às vezes dentro de `<p>` e às vezes como texto solto.
- 2 pares de duplicatas, em que uma cópia tem a fonte marcada como "Replicado de ...".
- 13 notícias sem categoria e uma notícia de uma palavra só ("Dólar.", id 47).

**Decisões**
- Remover por classe (`rodape`, `data-publicacao`) e por prefixo de linha, e não por lista fixa de frases.
- Quebrar linha só nas tags de bloco, para que `<strong>` e `<a>` não cortem frases.
- Manter números, `%` e `R$`, que carregam a informação econômica.
- Manter a cópia original de cada duplicata e descartar a "Replicado de" (ids 32 e 52).
- Entrada dos modelos: `título + ". " + texto`.

**Erro que corrigi:** minha primeira versão extraía só o conteúdo de `<p>`, o que deixou
9 notícias praticamente vazias, pois o corpo delas está fora de `<p>`. Percebi ao comparar
o tamanho do texto limpo com o bruto.

**Verificação:** 0 resíduos para os padrões de ruído procurados; tamanho dos textos entre
45 e 75 palavras (exceto o id 47, que já vinha com uma palavra). [ESCREVA: o que mais você
checou ou notou?]

## Etapa 2: Embeddings

Comparei três modelos multilíngues do `sentence-transformers` com validação cruzada
estratificada repetida (4 folds × 10 repetições), classificando as 48 notícias rotuladas
com regressão logística sobre os embeddings:

| Modelo | F1 macro (média ± desvio) | max_seq |
|---|---|---|
| paraphrase-multilingual-mpnet-base-v2 | 0,818 ± 0,095 | 128 |
| **intfloat/multilingual-e5-base** | **0,843 ± 0,116** | 512 |
| intfloat/multilingual-e5-small | 0,807 ± 0,124 | 512 |

**Escolha: `multilingual-e5-base`.** Os três ficaram estatisticamente empatados (a diferença
entre médias é bem menor que o desvio, e cada fold de teste tem ~12 notícias), então a
validação não indica um vencedor. Desempatei por ter o maior resultado nominal e aceitar
512 tokens. Medi que só 2% das notícias passam de 128 tokens (mediana 104, máximo 137),
então a truncagem do mpnet teria pouco efeito. Roda em CPU, sem chave de acesso.

O E5 exige prefixos: `passage: ` nos documentos e `query: ` nas consultas.

## Etapa 3: Busca semântica

Similaridade de cosseno entre o embedding da consulta e os das notícias (vetores
normalizados, então basta o produto escalar). Retorna as 3 mais similares com o score.
Os scores ficam numa faixa estreita (~0,83 a 0,89), típico do E5, então vale mais a
**ordem** do que o valor absoluto.

A notícia 47 ("Nota curta") foi excluída do índice de busca: com uma palavra só, ela
apareceu em 1º numa query sobre dólar e exportações sem ter relação com exportações.

Query: "déficit fiscal e endividamento do governo"
    id                                                                                    titulo        categoria     score
53  57                      Governo bloqueia R$ 15 bilhões do Orçamento para cumprir meta fiscal  Contas Públicas  0.858831
38  40                           Governo central tem déficit primário de R$ 18,4 bilhões em maio  Contas Públicas  0.855060
37  39  Projeção de déficit primário para 2025 sobe para 0,7% do PIB, mostra consenso de mercado  Contas Públicas  0.852071

Query: "queda da atividade industrial"
    id                                                                   titulo            categoria     score
45  48  Produção industrial recua 0,9% em abril e interrompe sequência de altas  Atividade Econômica  0.885473
59  63     Indústria fecha vagas em dois meses seguidos, mostram dados do Caged  Mercado de Trabalho  0.874370
40  42     IPA agropecuário recua e reduz pressão sobre os preços ao consumidor                  NaN  0.850117

Query: "valorização do dólar e impacto nas exportações"
    id                                                           titulo               categoria     score
5    6  Real tem a maior desvalorização entre moedas emergentes em 2024  Setor Externo e Câmbio  0.840119
21  22     Dólar fecha acima de R$ 5,50 com aversão a risco no exterior                     NaN  0.834791
23  24     Balança comercial tem superávit de US$ 8,3 bilhões em agosto  Setor Externo e Câmbio  0.830316

Query: "o aumento do pib no brasil"
    id                                                                  titulo            categoria     score
29  30  PIB cresce 0,8% no primeiro trimestre e supera expectativas do mercado  Atividade Econômica  0.851353
56  60                    Dívida bruta do governo geral sobe para 78,1% do PIB                  NaN  0.849122
41  43       IBC-Br indica expansão de 0,3% da atividade econômica em setembro  Atividade Econômica  0.843609

    id                                                                  titulo            categoria     score
29  30  PIB cresce 0,8% no primeiro trimestre e supera expectativas do mercado  Atividade Econômica  0.876135
41  43       IBC-Br indica expansão de 0,3% da atividade econômica em setembro  Atividade Econômica  0.868930
56  60                    Dívida bruta do governo geral sobe para 78,1% do PIB                  NaN  0.858886

| Query | Top 3 (id) | Avaliação |
|---|---|---|
| déficit fiscal e endividamento do governo | 57, 40, 39 | Relevantes (a meu ver): 39, 40 e 60. Acertou o déficit fiscal: as notícias 40 e 39 tratam de déficit primário e a 57 é sobre a meta fiscal. Ficou de fora o endividamento: a notícia 60 (dívida bruta) não apareceu, nem a 1 (juros da dívida). |
| queda da atividade industrial | 48, 63, 42 | O primeiro está certo (produção industrial recua). O segundo é aceitável (indústria fecha vagas). O terceiro é um erro: a 42 fala de preços agropecuários. O modelo se prendeu a "queda/recua" e perdeu "industrial". |
| valorização do dólar e impacto nas exportações | 6, 22, 24 | A 6 fala em desvalorização do real, o mesmo fenômeno dito de outro jeito e com pouco vocabulário em comum com a consulta, o que indica que o modelo captou o significado. A 22 trata do dólar. A 24 (balança comercial) cobre parcialmente o tema de exportações. Como no corpus não há notícia que ligue câmbio e exportações, não havia resultado perfeito. A notícia 47 (uma palavra só) foi excluída da busca por aparecer em 1º sem relação com exportações. |
| o aumento do pib no brasil | 30, 60, 43 | Escolhi esta consulta porque "PIB" aparece em dois sentidos no corpus (crescimento do PIB e dívida/juros/déficit como % do PIB). A 30 e a 43 estão certas. A 60 em 2º lugar mostra a confusão entre os dois sentidos, e o score dela (0,849) é quase idêntico ao da 30 (0,851). |

**Observações gerais.** O indício mais claro de um padrão está nas consultas com duas ideias (déficit e endividamento; valorização e exportações): o modelo tende a seguir apenas uma delas. Outro padrão é que palavras isoladas fortes ("PIB", "recua") podem puxar notícias de outro assunto. Nestas quatro consultas, os scores dos 3 primeiros ficaram entre ~0,83 e ~0,89, então o que conta é a ordem, e não o valor absoluto. Em um caso (notícia 6) o modelo captou um quase-sinônimo, mas com quatro consultas não dá para generalizar.

## Etapa 4: Classificação de temas

**Modelo:** TF-IDF (palavras, minúsculas, sem acentos, `sublinear_tf`) + Regressão Logística,
dentro de um `Pipeline`, para que o TF-IDF seja recalculado em cada fold e o teste não
"vaze" para o treino. Treinado nas 48 notícias rotuladas.

**Validação:** validação cruzada estratificada repetida (4 × 10), em vez de um único
split, porque com 48 exemplos um teste de ~10 notícias daria uma nota instável.
**Métrica:** F1 macro (trata as 6 classes com o mesmo peso); a acurácia vai ao lado.
As classes estão balanceadas (8 por categoria), então as duas ficam próximas.

| Variante de TF-IDF | F1 macro |
|---|---|
| palavras (1-gram) | **0,768 ± 0,103** |
| palavras + bigramas | 0,750 ± 0,111 |
| palavras, min_df=2 | 0,747 ± 0,100 |

As três variantes empatam dentro do ruído. Escolhi a primeira, mas a escolha foi feita
sobre a mesma validação que reporto (leve otimismo) e o `C=10` não foi ajustado.

**Resultado por classe** (uma rodada de 4 folds): acurácia 0,77, F1 macro 0,76.

| Categoria | Precisão | Recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0,60 | 0,38 | 0,46 |
| Contas Públicas | 0,78 | 0,88 | 0,82 |
| Inflação | 0,67 | 1,00 | 0,80 |
| Mercado de Trabalho | 1,00 | 0,75 | 0,86 |
| Política Monetária | 0,78 | 0,88 | 0,82 |
| Setor Externo e Câmbio | 0,86 | 0,75 | 0,80 |

**Onde erra** (11 erros em 48): Atividade econômica concentra 5 dos 11 erros porque é um termo muito redundante. Salário e informalidade caem em inflação pois nas notícias 23, 41 e 49 o termo salário se encontra junto da palavra inflação, criando a correlação apreendida pelo modelo.

**Comparação com embeddings (bônus):** os embeddings do e5-base obtiveram F1 macro de 0,843
com os mesmos folds, contra 0,768 do TF-IDF. Sugere que os embeddings foram mais precisos que o TF-IDF, mas vale ressaltar que o modelo e5 fica apreendido na faixa de 0,7-1 então não pesa tanto

**Previsões (`resultados/previsoes.csv`):** 13 notícias, com `id` e `categoria_prevista`
Treinei o modelo com as 48 notícias rotuladas e o apliquei às 13 sem categoria (resultados/previsoes.csv). A confiança (probabilidade do modelo, não calibrada) ficou entre 0,24 e 0,63; como são 6 classes, o acaso seria 0,17. As previsões mais firmes são 16 e 37, ambas de Política Monetária. Revisaria à mão quatro casos de baixa confiança: [id 31: previsto como Inflação, mas o conteúdo é de confiança do comércio, que me parece Atividade Econômica], [id 47: uma palavra só, previsão equivale a um palpite], [id 61: ...], [id 4: ...]. Como a acurácia na validação foi 0,77, aceito que cerca de 3 das 13 estejam erradas. Não tenho os rótulos verdadeiros, então a confiança no conjunto vem da validação e da minha leitura, e não de uma conferência direta.
## Avaliação crítica

**O que funcionou**
- A limpeza por seletor + verificação de resíduos; a validação repetida; a busca captar sinônimos ("desvalorização do real" para "valorização do dólar").

**O que não funcionou ou tem limite**
- Conjunto pequeno (48 rotuladas): as métricas variam bastante entre sorteios.
- Consultas com duas ideias: o modelo tende a seguir uma só.
- A palavra "PIB" confunde a busca (crescimento do PIB vs. dívida como % do PIB).
- Atividade Econômica é uma categoria heterogênea e a mais difícil de prever.
- A confiança do classificador não é calibrada.

**O que faria com mais tempo**
- Mais dados rotulados; ajustar `C` e o vetorizador com validação aninhada; stopwords em português; reranking ou busca híbrida (TF-IDF + embeddings); testar um classificador sobre embeddings no pipeline principal; calibrar as probabilidades.

