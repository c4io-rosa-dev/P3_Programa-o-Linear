"""
P3 - Programação Linear
Problema de Corte de Estoque

Caso:
    Barras padrão de 6 m devem ser cortadas para obter:
        50 barras de 2 m
        60 barras de 3 m
        90 barras de 4 m
    Objetivo: definir como cortar as barras de forma a minimizar as perdas.

Requisitos:  pip install "pulp==2.9.0"
"""

import sys
from itertools import product

import pulp

# ---------------------------------------------------------------------------
# 1) DADOS DO PROBLEMA
# ---------------------------------------------------------------------------
COMPRIMENTO_BARRA = 6

DEMANDA = {
    2: 50,
    3: 60,
    4: 90,
}


# ---------------------------------------------------------------------------
# 2) GERAÇÃO DOS PADRÕES DE CORTE
# ---------------------------------------------------------------------------
def gerar_padroes(comprimento_barra, tamanhos):
    
    # quantidade máxima de cada peça que cabe sozinha numa barra
    maximos = [comprimento_barra // t for t in tamanhos]

    padroes = []
    for combinacao in product(*(range(m + 1) for m in maximos)): # -> product vai gerar cada combinação possível. totalizando 24 combinações
        usado = sum(q * t for q, t in zip(combinacao, tamanhos))
        if 0 < usado <= comprimento_barra: # ignora a combinação (0,0,0)
            padroes.append(combinacao)
    return padroes


def descrever_padrao(padrao, tamanhos):
    """Texto legível, ex.: '1x2m + 1x4m'."""
    partes = [f"{q}x{t}m" for q, t in zip(padrao, tamanhos) if q > 0]
    return " + ".join(partes)


# ---------------------------------------------------------------------------
# 3) MODELO DE PROGRAMAÇÃO LINEAR INTEIRA
# ---------------------------------------------------------------------------
def resolver(comprimento_barra, demanda):
    tamanhos = sorted(demanda)
    padroes = gerar_padroes(comprimento_barra, tamanhos)

    # Perda (retalho) de cada padrão = barra - soma das peças cortadas
    perdas = [comprimento_barra - sum(q * t for q, t in zip(p, tamanhos))
              for p in padroes]

    modelo = pulp.LpProblem("Corte_de_Barras", pulp.LpMinimize)

    # Variáveis de decisão: quantas barras cortar em cada padrão
    x = [pulp.LpVariable(f"x_{j}", lowBound=0, cat="Integer")
         for j in range(len(padroes))]

    # Variáveis auxiliares: peças produzidas acima da demanda (sobra)
    sobra = {t: pulp.LpVariable(f"sobra_{t}m", lowBound=0) for t in tamanhos}

    # Função objetivo: minimizar perda total (retalhos + peças excedentes)
    modelo += (pulp.lpSum(perdas[j] * x[j] for j in range(len(padroes)))
               + pulp.lpSum(t * sobra[t] for t in tamanhos)), "Perda_total"

    # Restrições de demanda: produção = demanda + sobra
    for i, t in enumerate(tamanhos):
        modelo += (pulp.lpSum(padroes[j][i] * x[j] for j in range(len(padroes)))
                   == demanda[t] + sobra[t]), f"Demanda_{t}m"

    modelo.solve(pulp.PULP_CBC_CMD(msg=False))

    return modelo, tamanhos, padroes, perdas, x, sobra


# ---------------------------------------------------------------------------
# 4) RELATÓRIO
# ---------------------------------------------------------------------------
def imprimir_relatorio(modelo, tamanhos, padroes, perdas, x, sobra):
    print("=" * 62)
    print(" PROBLEMA DE CORTE DE BARRAS - barras de", COMPRIMENTO_BARRA, "m")
    print("=" * 62)

    print("\nPadrões de corte viáveis gerados:")
    for j, p in enumerate(padroes):
        print(f"  P{j + 1:<2} {descrever_padrao(p, tamanhos):<22} perda = {perdas[j]} m")

    print(f"\nStatus da solução: {pulp.LpStatus[modelo.status]}")

    print("\nPlano de corte ótimo:")
    total_barras = 0
    for j, p in enumerate(padroes):
        qtd = int(round(x[j].value() or 0))
        if qtd > 0:
            total_barras += qtd
            print(f"  {qtd:>4} barras no padrão P{j + 1} ({descrever_padrao(p, tamanhos)})"
                  f" -> perda {qtd * perdas[j]} m")

    print("\nConferência da produção:")
    for i, t in enumerate(tamanhos):
        produzido = sum(padroes[j][i] * int(round(x[j].value() or 0))
                        for j in range(len(padroes)))
        print(f"  Peças de {t} m: produzidas {produzido:>3} | demanda {DEMANDA[t]:>3}"
              f" | sobra {produzido - DEMANDA[t]}")

    material_util = sum(t * q for t, q in DEMANDA.items())
    material_total = total_barras * COMPRIMENTO_BARRA
    perda_total = pulp.value(modelo.objective)

    print("\nResumo:")
    print(f"  Barras de {COMPRIMENTO_BARRA} m utilizadas: {total_barras}")
    print(f"  Material total consumido:  {material_total} m")
    print(f"  Material aproveitado:      {material_util} m")
    print(f"  Perda total mínima:        {perda_total:.0f} m "
          f"({perda_total / material_total:.1%} do material)")
    # Justificativa de otimalidade (limite inferior obtido "à mão")
    print("\nObservação: a perda de 80 m é o mínimo possível. Cada peça de 4 m exige\n"
          "uma barra própria (4+3 > 6) -> 90 barras; as 60 peças de 3 m só cabem\n"
          "2 por barra e não combinam com 4 m -> mais 30 barras. Logo, >= 120 barras\n"
          "e perda >= 720 - 640 = 80 m. Existem soluções alternativas com a mesma\n"
          "perda (ex.: 50x[2m+4m] + 40x[4m] + 30x[3m+3m]).")
    print("=" * 62)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # acentos corretos no terminal do Windows
    resultado = resolver(COMPRIMENTO_BARRA, DEMANDA)
    imprimir_relatorio(*resultado)
