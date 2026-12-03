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

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 38) | 93,80% | 0,189 |
| **Teste** | **94,00%** | **0,192** |

O treino parou na época 58. O maior intervalo entre dois recordes de `val_loss` foi de 7 épocas (26 → 33). Cada época levou ~91 s, contra ~52 s da v4.

| Classe | Recall | Δ vs v4 | Precisão |
|---|---|---|---|
| AnnualCrop | 94,3% | +0,7 | 90,4% |
| Forest | 98,7% | +1,3 | 98,7% |
| HerbaceousVegetation | 92,0% | +3,3 | 91,4% |
| Highway | 88,0% | −2,4 | 93,6% |
| Industrial | 93,2% | −2,8 | 97,5% |
| Pasture | 91,5% | 0,0 | 94,3% |
| PermanentCrop | 88,0% | −3,2 | 86,6% |
| Residential | 99,3% | 0,0 | 99,3% |
| River | 94,8% | +4,8 | 87,8% |
| SeaLake | 97,3% | −1,3 | 99,7% |

**Principais erros que sobraram:**
- PermanentCrop → HerbaceousVegetation: 17, e HerbaceousVegetation → PermanentCrop: 15 (32 no total; eram 33 na v4)
- Highway → River: 13, e River → Highway: 6
- PermanentCrop → AnnualCrop: 8

## O que aprendi

**Melhor na validação, empate na acurácia de teste.** A `val_loss` caiu de 0,214 para 0,189, bem acima do ruído entre rodadas. No teste a acurácia subiu só 0,1 ponto (3 imagens), mas a loss caiu de 0,208 para 0,192: o modelo acerta quase as mesmas imagens, com mais confiança nas respostas certas. Pelo critério combinado (validação), a v5 é a nova melhor versão.

**Mais filtros, convergência mais rápida.** O melhor modelo saiu na época 38, contra 95 na v4. Como cada época custa quase o dobro, o tempo total ficou parecido.

**A hipótese não se confirmou.** HerbaceousVegetation ↔ PermanentCrop ficou em 32 imagens, contra 33 na v4; os erros só trocaram de lado. Várias classes melhoraram e outras pioraram na mesma medida, o que indica redistribuição de erros, não ganho real. Dobrar a largura não resolveu essa confusão.

Ficam duas explicações possíveis: o modelo ainda é raso demais para essa textura, ou o limite está no próprio dado (64×64 pixels, só RGB), com imagens ambíguas até para uma pessoa.

## Próximo passo

Montar a galeria de erros HerbaceousVegetation × PermanentCrop (classes 2 e 6), como foi feito com Highway × River na v1, para decidir entre as duas explicações antes da v6.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com flips, Dropout 0,5 e o dobro de filtros, e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
