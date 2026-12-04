# CNN v5: o dobro de filtros

**Mudança em relação à v4:** cada camada convolucional passou a ter o dobro de filtros, 32 / 64 / 128 em vez de 16 / 32 / 64. Flips, Dropout 0,5, camada escondida de 128 neurônios e protocolo continuam iguais aos da v4.

```
[3, 64, 64] → Conv(32)+ReLU+Pool → Conv(64)+ReLU+Pool → Conv(128)+ReLU+Pool → [128, 8, 8]
            → Flatten → Linear(128) + ReLU → Dropout(0,5) → Linear(10)
```

Como o último bloco agora solta 128 canais, a entrada da primeira `Linear` passou de `64 * 8 * 8` para `128 * 8 * 8`.

**Hipótese:** a maior confusão que sobrou na v4 (HerbaceousVegetation ↔ PermanentCrop) não mudou com mais regularização, então não parecia ser overfitting. As duas classes são verdes; o que as separa é a textura (PermanentCrop tem fileiras regulares). Com mais filtros, o modelo teria um "vocabulário" maior de padrões para enxergar essa diferença.

## Parâmetros

| Camada | v4 | v5 |
|---|---|---|
| Conv 1 | 448 | 896 |
| Conv 2 | 4.640 | 18.496 |
| Conv 3 | 18.496 | 73.856 |
| Linear (entrada → 128) | 524.416 | 1.048.704 |
| Linear (128 → 10) | 1.290 | 1.290 |
| **Total** | **549.290** | **1.143.242** |

O total praticamente dobrou, e quase todo o aumento está na primeira `Linear`.

## Resultados

Rodada na GPU, 04/12/2026.

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 44) | 93,09% | 0,196 |
| **Teste** | **93,85%** | **0,186** |

O treino parou na época 64. O maior intervalo entre dois recordes de `val_loss` foi de 7 épocas (22 → 29).

| Classe | Recall | Δ vs v4 | Precisão |
|---|---|---|---|
| AnnualCrop | 94,3% | +0,6 | 93,7% |
| Forest | 99,3% | 0,0 | 94,9% |
| HerbaceousVegetation | 91,0% | −3,0 | 88,1% |
| Highway | 88,8% | +2,4 | 96,1% |
| Industrial | 94,4% | −2,4 | 97,1% |
| Pasture | 91,0% | +1,0 | 90,5% |
| PermanentCrop | 85,6% | +3,2 | 91,1% |
| Residential | 98,3% | 0,0 | 98,0% |
| River | 94,4% | +3,6 | 89,4% |
| SeaLake | 98,3% | −0,4 | 98,7% |

**Principais erros que sobraram:**
- PermanentCrop → HerbaceousVegetation: 21, e HerbaceousVegetation → PermanentCrop: 8 (29 no total; eram 36 na v4)
- Highway → River: 11, e River → Highway: 3
- HerbaceousVegetation → Forest: 9

### Galeria HerbaceousVegetation × PermanentCrop

O `evaluate.py` agora guarda a confiança do modelo em cada previsão (a probabilidade da classe escolhida) e monta a galeria `figures/comparacao_herbaceous_permanentcrop.png`: acertos e erros das duas classes, com a confiança embaixo de cada imagem.

| Grupo | Imagens | Confiança média |
|---|---|---|
| HerbaceousVegetation certas | 273 | 94,7% |
| HerbaceousVegetation → PermanentCrop (erros) | 8 | 67,0% |
| PermanentCrop → HerbaceousVegetation (erros) | 21 | 77,9% |
| PermanentCrop certas | 214 | 90,9% |

## Histórico

| Rodada | Melhor época | Parou na | Val loss | Val acc | Teste acc | Teste loss | Herb ↔ Perm |
|---|---|---|---|---|---|---|---|
| CPU | 38 | 58 | 0,189 | 93,80% | 94,00% | 0,192 | 17 + 15 = 32 |
| GPU, 1ª rodada (04/12/2026) | n/d | n/d | 0,180 | 93,85% | 94,11% | 0,179 | 16 + 19 = 35 |
| **GPU, rodada final (04/12/2026)** | **44** | **64** | **0,196** | **93,09%** | **93,85%** | **0,186** | **21 + 8 = 29** |

Na CPU, cada época levou ~91 s, contra ~52 s da v4. Na GPU, a v1 rodando sozinha levou ~19 s por época. A rodada final da v5 rodou em paralelo com outras versões, então o tempo por época do log dela não serve de comparação.

A 1ª rodada na GPU foi feita com o mesmo código e a mesma seed da rodada final, mas o resultado saiu diferente: na GPU o treino não é determinístico por padrão. O log das épocas dela não foi guardado; a val loss e a acurácia de validação foram recalculadas com o modelo salvo.

## O que aprendi

> **Atenção (04/12/2026):** este texto foi escrito com a rodada em CPU (ver Histórico). As tabelas de Resultados são da rodada final na GPU; o texto ainda precisa ser revisto.

**Melhor na validação, empate na acurácia de teste.** A `val_loss` caiu de 0,214 para 0,189, bem acima do ruído entre rodadas. No teste a acurácia subiu só 0,1 ponto (3 imagens), mas a loss caiu de 0,208 para 0,192: o modelo acerta quase as mesmas imagens, com mais confiança nas respostas certas. Pelo critério combinado (validação), a v5 é a nova melhor versão.

**Mais filtros, convergência mais rápida.** O melhor modelo saiu na época 38, contra 95 na v4. Como cada época custa quase o dobro, o tempo total ficou parecido.

**A hipótese não se confirmou.** HerbaceousVegetation ↔ PermanentCrop ficou em 32 imagens, contra 33 na v4; os erros só trocaram de lado. Várias classes melhoraram e outras pioraram na mesma medida, o que indica redistribuição de erros, não ganho real. Dobrar a largura não resolveu essa confusão.

Ficam duas explicações possíveis: o modelo ainda é raso demais para essa textura, ou o limite está no próprio dado (64×64 pixels, só RGB), com imagens ambíguas até para uma pessoa.

## Próximo passo

Montar a galeria de erros HerbaceousVegetation × PermanentCrop (classes 2 e 6), como foi feito com Highway × River na v1, para decidir entre as duas explicações antes da v6.

**Atualização (04/12/2026):** galeria feita (ver "Galeria HerbaceousVegetation × PermanentCrop" acima). A análise ainda está pendente.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com flips, Dropout 0,5 e o dobro de filtros, e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão, confiança de cada previsão e galerias de erros (Highway × River e HerbaceousVegetation × PermanentCrop) |
