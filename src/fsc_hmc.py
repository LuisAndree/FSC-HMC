"""
FSC-HMC: Fisher Score and Correlation for Hierarchical Multi-label Classification.

Segunda etapa da estratégia FSC-HMC (TCC, IFMA 2026). Recebe a base original e a
base já reduzida pelo FSF-HMC (Vieira, 2022) e remove os atributos redundantes:

1. Mapeia cada coluna da base reduzida para a coluna correspondente na original.
2. Calcula o Fisher Score de cada atributo selecionado pelo FSF-HMC
   (ou usa scores fornecidos em arquivo).
3. Percorre os atributos do maior para o menor score e descarta todo atributo
   com |rho de Pearson| >= limiar em relação a algum atributo já mantido.
4. Gera as bases finais (treino/teste) e os heatmaps de correlação antes e depois.

Formato esperado dos arquivos de entrada: CSV sem cabeçalho, atributos numéricos e,
na última coluna, os rótulos da instância separados por '@'.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LIMIAR_CORRELACAO_PADRAO = 0.9
TOLERANCIA_MAPEAMENTO = 1e-5


@dataclass
class MapeamentoFSF:
    """Relação entre as colunas da base reduzida pelo FSF-HMC e as da base original."""

    mapa: dict[int, int]
    selecionados: list[int]
    removidos: list[int]
    total_originais: int


@dataclass
class ResultadoFSC:
    treino: pd.DataFrame
    teste: pd.DataFrame
    atributos_finais: list[int]
    atributos_removidos_correlacao: list[int]
    correlacao_antes: pd.DataFrame
    correlacao_depois: pd.DataFrame | None = None
    scores: np.ndarray = field(default_factory=lambda: np.array([]))


def mapear_atributos_fsf(df_original: pd.DataFrame, df_fsf: pd.DataFrame,
                         tolerancia: float = TOLERANCIA_MAPEAMENTO) -> MapeamentoFSF:
    """Descobre, para cada coluna da base do FSF-HMC, qual é a coluna original equivalente."""
    vals_orig = df_original.iloc[:, :-1].to_numpy(dtype=float)
    vals_fsf = df_fsf.iloc[:, :-1].to_numpy(dtype=float)

    mapa: dict[int, int] = {}
    for i in range(vals_fsf.shape[1]):
        for j in range(vals_orig.shape[1]):
            if np.allclose(vals_fsf[:, i], vals_orig[:, j], atol=tolerancia):
                mapa[i] = j
                break
        else:
            print(f"AVISO: coluna {i} do FSF-HMC não foi encontrada na base original.")

    total = vals_orig.shape[1]
    selecionados = sorted(mapa.values())
    removidos = sorted(set(range(total)) - set(selecionados))
    return MapeamentoFSF(mapa, selecionados, removidos, total)


def fisher_score_hmc(df_original: pd.DataFrame, mapeamento: MapeamentoFSF) -> np.ndarray:
    """
    Fisher Score de cada coluna da base do FSF-HMC, calculado sobre o treino original.

    Para cada classe c (rótulos separados por '@'; caminhos com '/' são expandidos para
    os ancestrais), compara as instâncias que pertencem a c com as que não pertencem:
    razão entre a variância interclasse e a intraclasse. O score final de cada atributo
    é a média dessas razões, ponderada pela frequência das classes.
    """
    colunas = [mapeamento.mapa[i] for i in sorted(mapeamento.mapa)]
    X = df_original.iloc[:, :-1].to_numpy(dtype=float)[:, colunas]
    n = X.shape[0]

    membros: dict[str, set[int]] = {}
    for idx, rotulo in enumerate(df_original.iloc[:, -1].astype(str)):
        for r in rotulo.split("@"):
            partes = r.strip().split("/")
            for k in range(len(partes)):
                membros.setdefault("/".join(partes[:k + 1]), set()).add(idx)

    media_global = X.mean(axis=0)
    soma = np.zeros(X.shape[1])
    peso_total = 0.0
    for ids in membros.values():
        n1 = len(ids)
        n0 = n - n1
        if n1 == 0 or n0 == 0:
            continue
        mascara = np.zeros(n, dtype=bool)
        mascara[list(ids)] = True
        X1, X0 = X[mascara], X[~mascara]
        inter = n1 * (X1.mean(0) - media_global) ** 2 + n0 * (X0.mean(0) - media_global) ** 2
        intra = n1 * X1.var(0) + n0 * X0.var(0)
        fs = np.divide(inter, intra, out=np.zeros_like(inter), where=intra > 0)
        soma += n1 * fs
        peso_total += n1
    return soma / peso_total if peso_total > 0 else soma


def filtrar_por_correlacao(X: pd.DataFrame, scores: np.ndarray,
                           limiar: float = LIMIAR_CORRELACAO_PADRAO) -> tuple[list[int], list[int]]:
    """
    Quadro 2 da monografia: percorre os atributos em ordem decrescente de score e mantém
    um atributo só se |rho| < limiar em relação a todos os já mantidos.
    Em empate de score, vale a ordem original das colunas.

    Retorna (índices mantidos em ordem crescente, índices removidos em ordem crescente).
    """
    scores = np.asarray(scores, dtype=float)
    if len(scores) != X.shape[1]:
        raise ValueError("É preciso um score para cada coluna de atributos.")

    corr = np.nan_to_num(X.corr().abs().to_numpy(), nan=0.0)  # coluna constante: sem correlação
    ordem = sorted(range(X.shape[1]), key=lambda c: (-scores[c], c))

    mantidos: list[int] = []
    removidos: list[int] = []
    for f in ordem:
        if any(corr[f, g] >= limiar for g in mantidos):
            removidos.append(f)
        else:
            mantidos.append(f)
    return sorted(mantidos), sorted(removidos)


def aplicar_fsc_hmc(df_original: pd.DataFrame, df_fsf_treino: pd.DataFrame,
                    df_fsf_teste: pd.DataFrame, limiar: float = LIMIAR_CORRELACAO_PADRAO,
                    scores: np.ndarray | None = None) -> tuple[ResultadoFSC, MapeamentoFSF]:
    """Executa a etapa de correlação do FSC-HMC sobre as bases reduzidas pelo FSF-HMC."""
    mapeamento = mapear_atributos_fsf(df_original, df_fsf_treino)
    if scores is None:
        scores = fisher_score_hmc(df_original, mapeamento)

    df_fsf_treino = df_fsf_treino.reset_index(drop=True)
    df_fsf_teste = df_fsf_teste.reset_index(drop=True)
    X = df_fsf_treino.iloc[:, :-1]
    classe = df_fsf_treino.shape[1] - 1

    mantidos, removidos = filtrar_por_correlacao(X, scores, limiar)
    colunas_finais = mantidos + [classe]
    treino = df_fsf_treino.iloc[:, colunas_finais]
    teste = df_fsf_teste.iloc[:, colunas_finais]

    resultado = ResultadoFSC(
        treino=treino,
        teste=teste,
        atributos_finais=sorted(mapeamento.mapa[i] for i in mantidos if i in mapeamento.mapa),
        atributos_removidos_correlacao=sorted(mapeamento.mapa[i] for i in removidos if i in mapeamento.mapa),
        correlacao_antes=X.corr().abs(),
        correlacao_depois=treino.iloc[:, :-1].corr().abs() if mantidos else None,
        scores=np.asarray(scores, dtype=float),
    )
    return resultado, mapeamento


def salvar_heatmap(matriz: pd.DataFrame, caminho: Path, titulo: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10, 8))
    sns.heatmap(matriz, cmap="coolwarm", vmin=0, vmax=1)
    plt.title(titulo)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()


def relatorio(nome: str, limiar: float, mapeamento: MapeamentoFSF, resultado: ResultadoFSC) -> str:
    linhas = [
        f"RELATÓRIO: {nome} (FSC-HMC) | limiar de correlação = {limiar}",
        "=" * 60,
        f"Atributos originais:            {mapeamento.total_originais}",
        f"Mantidos pelo FSF-HMC:          {len(mapeamento.selecionados)}",
        f"Removidos pela correlação:      {len(resultado.atributos_removidos_correlacao)}"
        f" -> {resultado.atributos_removidos_correlacao}",
        f"Atributos finais (FSC-HMC):     {len(resultado.atributos_finais)}"
        f" -> {resultado.atributos_finais}",
    ]
    reducao = 100 * (1 - len(resultado.atributos_finais) / mapeamento.total_originais)
    linhas.append(f"Percentual de redução:          {reducao:.2f}%")
    return "\n".join(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Etapa de correlação do FSC-HMC.")
    parser.add_argument("--original", required=True, type=Path, help="Treino original (CSV sem cabeçalho)")
    parser.add_argument("--fsf-treino", required=True, type=Path, help="Treino reduzido pelo FSF-HMC")
    parser.add_argument("--fsf-teste", required=True, type=Path, help="Teste reduzido pelo FSF-HMC")
    parser.add_argument("--saida", required=True, type=Path, help="Pasta de saída")
    parser.add_argument("--nome", default="base", help="Nome da base (usado nos arquivos gerados)")
    parser.add_argument("--limiar", type=float, default=LIMIAR_CORRELACAO_PADRAO)
    parser.add_argument("--scores", type=Path, default=None,
                        help="Opcional: CSV com 1 Fisher Score por coluna da base do FSF-HMC")
    parser.add_argument("--sem-graficos", action="store_true")
    args = parser.parse_args()

    df_original = pd.read_csv(args.original, header=None)
    df_fsf_treino = pd.read_csv(args.fsf_treino, header=None)
    df_fsf_teste = pd.read_csv(args.fsf_teste, header=None)
    scores = np.loadtxt(args.scores, delimiter=",").ravel() if args.scores else None

    resultado, mapeamento = aplicar_fsc_hmc(df_original, df_fsf_treino, df_fsf_teste,
                                            args.limiar, scores)

    args.saida.mkdir(parents=True, exist_ok=True)
    resultado.treino.to_csv(args.saida / f"{args.nome}Treino.csv", header=False, index=False)
    resultado.teste.to_csv(args.saida / f"{args.nome}Teste.csv", header=False, index=False)

    if not args.sem_graficos:
        salvar_heatmap(resultado.correlacao_antes, args.saida / f"{args.nome}_corr_grafico_antes.png",
                       f"Correlação (entrada FSF-HMC) - {args.nome}")
        if resultado.correlacao_depois is not None:
            salvar_heatmap(resultado.correlacao_depois, args.saida / f"{args.nome}_corr_grafico_depois.png",
                           f"Correlação (final FSC-HMC) - {args.nome}")

    print(relatorio(args.nome, args.limiar, mapeamento, resultado))


if __name__ == "__main__":
    main()
