# FSC-HMC: Seleção de Atributos Sensível à Correlação para Classificação Hierárquica Multirrótulo

> **TCC** · Bacharelado em Sistemas de Informação, IFMA (Campus Monte Castelo), 2026
> **Autor:** Luís André Tavares da Silva · **Orientador:** Prof. Me. Raimundo Osvaldo Vieira

O **FSC-HMC** (*Fisher Score and Correlation for Hierarchical Multi-label Classification*) é uma estratégia de seleção de atributos do tipo filtro. Ela estende o método FSF-HMC (Vieira, 2022) com uma etapa que **remove atributos redundantes**. Nas 10 bases avaliadas, a estratégia reduziu em **média ~74% dos atributos** sem perda estatisticamente significativa de desempenho preditivo.

---

## 📌 O problema

Na **Classificação Hierárquica Multirrótulo (HMC)**, cada exemplo pode pertencer a várias classes ao mesmo tempo, e essas classes formam uma hierarquia (árvore ou DAG). Um caso clássico é prever a função de genes na *Gene Ontology*.

Essas bases costumam ter **muitos atributos**, o que aumenta o custo computacional e pode piorar os modelos. O FSF-HMC já selecionava os atributos mais **relevantes** usando um *Fisher Score* adaptado à hierarquia. Porém, ele avalia cada atributo **isoladamente**. Assim, pode manter vários atributos "gêmeos", que carregam a mesma informação.

## 💡 A solução

O FSC-HMC funciona como um filtro em duas etapas, seguindo o princípio de **máxima relevância e mínima redundância**:

1. **Relevância:** aplica o FSF-HMC, ranqueia os atributos pelo *Fisher Score* hierárquico e mantém os que ficam com pontuação **≥ média**.
2. **Redundância:** percorre o ranking do mais relevante para o menos relevante e calcula a correlação de **Pearson** com os atributos já escolhidos. Se |ρ| ≥ **0,9**, o atributo é descartado. Isso preserva sempre o mais relevante de cada par redundante.

```text
Entrada: X (dados), Y (rótulos hierárquicos), Lc = 0,9
1. scores ← FSF-HMC(X, Y)
2. candidatos ← atributos com score ≥ média(scores), em ordem decrescente
3. Sf ← ∅
4. para cada f em candidatos:
5.     se |ρ(f, g)| < Lc para todo g em Sf:
6.         Sf ← Sf ∪ {f}
7. retornar Sf
```

**Complexidade:** O(n·d + d·log d + K²·n), em que *K* é o número de atributos pré-selecionados.

## 🧪 Experimentos

| Item | Configuração |
|---|---|
| **Bases** | 10 bases da *Gene Ontology* (estrutura DAG): Cellcycle, Church, Derisi, Eisen, Expr, Gasch1, Gasch2, Pheno, Seq e Spo |
| **Classificadores** | **Clus-HMC** (árvores de agrupamento preditivo) e **MHC-CNN** (redes neurais competitivas, 1000 épocas) |
| **Métrica** | AUPRC (área sob a curva precisão–revocação) |
| **Estatística** | Teste de postos sinalizados de Wilcoxon, α = 0,05 |

## 📊 Resultados

### Redução de dimensionalidade

| Base | Atributos originais | FSF-HMC | **FSC-HMC** | Redução FSC-HMC |
|---|---:|---:|---:|---:|
| Cellcycle | 77 | 29 | **29** | 62,34% |
| Church | 27 | 7 | **6** | 77,78% |
| Derisi | 63 | 29 | **9** | 85,71% |
| Eisen | 79 | 30 | **30** | 62,03% |
| Expr | 551 | 154 | **118** | 78,58% |
| Gasch1 | 173 | 65 | **52** | 69,94% |
| Gasch2 | 52 | 19 | **17** | 67,31% |
| Pheno | 69 | 22 | **17** | 75,36% |
| Seq | 478 | 143 | **138** | 71,13% |
| Spo | 80 | 14 | **11** | **86,25%** |

O FSC-HMC selecionou **significativamente menos atributos** que o FSF-HMC (Wilcoxon, W = 0, p ≈ 0,008).

### Desempenho preditivo (AUPRC)

| Base | Clus-HMC original | **Clus-HMC FSC-HMC** | MHC-CNN original | **MHC-CNN FSC-HMC** |
|---|---:|---:|---:|---:|
| Cellcycle | 0,439 | 0,441 | 0,10 | 0,10 |
| Church | 0,452 | 0,450 | 0,12 | 0,09 |
| Derisi | 0,438 | 0,438 | 0,11 | 0,14 |
| Eisen | 0,455 | 0,455 | 0,14 | 0,14 |
| Expr | 0,473 | **0,487** | 0,08 | **0,11** |
| Gasch1 | 0,456 | 0,451 | 0,11 | 0,13 |
| Gasch2 | 0,438 | 0,436 | 0,10 | 0,09 |
| Pheno | 0,421 | 0,423 | 0,10 | **0,17** |
| Seq | 0,470 | 0,466 | 0,10 | 0,10 |
| Spo | 0,468 | 0,468 | 0,12 | 0,08 |

Nos dois classificadores, o desempenho com as bases reduzidas foi **estatisticamente equivalente** ao das bases completas (Wilcoxon, p > 0,05). A comparação com o FSF-HMC também não mostrou diferença significativa de AUPRC.

### Correlação antes e depois: base Expr

Na base Expr, a etapa de correlação removeu **36 atributos redundantes**, que caíram de 154 para 118.

| Antes | Depois |
|---|---|
| ![Correlação Expr antes](GOExpr/GOExpr_corr_grafico_antes.png) | ![Correlação Expr depois](GOExpr/GOExpr_corr_grafico_depois.png) |

## 🔎 Principais conclusões

- Remover a redundância gera subconjuntos **mais compactos** sem prejudicar a classificação.
- A etapa de correlação só age quando precisa: em Cellcycle e Eisen, nenhum par passou de 0,9, e nada foi removido.
- O Clus-HMC (árvores) se mostrou **robusto** a atributos correlacionados. Já a rede neural competitiva MHC-CNN **se beneficiou** da descorrelação em várias bases, como Pheno (+0,07) e Expr (+0,03).

## 🐍 Código

A etapa de correlação está em [`src/fsc_hmc.py`](src/fsc_hmc.py), escrita em Python com pandas, NumPy, Matplotlib e seaborn. O módulo faz quatro coisas:

1. **Mapeia** cada coluna da base reduzida pelo FSF-HMC para a coluna correspondente na base original.
2. **Calcula o *Fisher Score*** de cada atributo sobre o treino original, comparando quem pertence e quem não pertence a cada classe e ponderando pela frequência das classes. Também aceita os scores prontos, por arquivo.
3. **Filtra por correlação** seguindo o Quadro 2 da monografia: ordem decrescente de score, comparando só com os atributos já mantidos, limiar |ρ| ≥ 0,9.
4. **Salva** as bases finais de treino e teste e os *heatmaps* de correlação antes e depois.

### Como executar

Os arquivos de entrada são CSV sem cabeçalho, com os atributos numéricos e, na última coluna, os rótulos separados por `@`.

```bash
pip install -r requirements.txt

python src/fsc_hmc.py \
  --original   GOChurchTreinamento_original.csv \
  --fsf-treino GOChurchTreinamento_FSF-HMC.csv \
  --fsf-teste  GOChurchTeste_FSF-HMC.csv \
  --saida      resultados/GOChurch \
  --nome       GOChurch
```

Exemplo de saída para a base Church:

```text
RELATÓRIO: GOChurch (FSC-HMC) | limiar de correlação = 0.9
============================================================
Atributos originais:            27
Mantidos pelo FSF-HMC:          7
Removidos pela correlação:      1 -> [9]
Atributos finais (FSC-HMC):     6 -> [2, 3, 19, 20, 21, 22]
Percentual de redução:          77.78%
```

✅ **Reprodutibilidade:** rodando o módulo sobre as bases da Church do repositório [FSF-Corr](https://github.com/LuisAndree/FSF-Corr), as bases geradas ficam **idênticas** às publicadas em [`GOChurch/MHC-CNN`](GOChurch/MHC-CNN).

### Avaliação com o Clus-HMC

Com o [Clus](https://dtai.cs.kuleuven.be/clus/) instalado, dentro da pasta `Clus-HMC` de cada base:

```bash
java -jar Clus.jar GO<Base>.s
```

O arquivo `.out` gerado traz a medida *pooled* AUPRC usada nas tabelas acima.

## 📁 Estrutura do repositório

```text
src/fsc_hmc.py                                     # implementação da etapa de correlação
requirements.txt
GO<Base>/
├── GO<Base>Treino.csv / GO<Base>Teste.csv         # bases reduzidas pelo FSC-HMC
├── GO<Base>_corr_grafico_antes.png / _depois.png  # heatmaps de correlação
├── Clus-HMC/
│   ├── GO<Base>.s                                 # arquivo de configuração do Clus
│   ├── GO<Base>Treino.arff / GO<Base>Teste.arff   # dados no formato ARFF hierárquico
│   ├── hierarchy.txt                              # hierarquia de classes
│   └── GO<Base>.out / GO<Base>.model              # saída e modelo gerados (inclui AUPRC)
└── MHC-CNN/
    ├── GO<Base>Treinamento.txt / GO<Base>Teste.txt
    ├── GO<Base>pesoinicial.txt / GO<Base>PesoFinal.txt
    └── GO<Base>iteracao = 1000CurvaPR.txt         # curva precisão–revocação
```

As bases originais e as reduzidas pelo FSF-HMC, usadas como entrada, estão no repositório [FSF-Corr](https://github.com/LuisAndree/FSF-Corr).

## 📚 Referência principal

VIEIRA, R. O. V. **Um método para seleção de atributos em bases de dados de classificação hierárquica multirrótulo.** Dissertação (Mestrado em Ciência da Computação), 2022.
