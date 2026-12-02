# CNN v4: Dropout

**Mudança em relação à v3:** uma camada de Dropout na parte classificadora do modelo, depois do `ReLU` da camada escondida e antes da última `Linear`. Flips, protocolo e o resto do modelo são iguais aos da v3.

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → Flatten → Linear(128) + ReLU → Dropout(p) → Linear(10)
```

**Hipótese:** a v3 ainda tinha overfitting (95% no treino contra 91% na validação). A `Linear(4096, 128)` concentra 524.416 dos 549.290 parâmetros, e é ali que mora a capacidade de decorar. Desligando neurônios aleatórios no treino, o modelo não consegue depender de poucos neurônios.

O Dropout não tem parâmetros, então o total continua em 549.290. Ele só fica ativo com `model.train()`; com `model.eval()` (validação e teste) o modelo roda inteiro.

## Rodadas

Testei dois valores de `p`, cada um na sua pasta em `runs/`. A escolha foi pela **loss de validação**, não pelo teste.

| Rodada | Melhor época | Parou na | Val loss | Val acc | Teste acc | Teste loss |
|---|---|---|---|---|---|---|
| `runs/p0.2` | 61 | 81 | 0,240 | 92,50% | 92,89% | 0,240 |
| **`runs/p0.5`** | **95** | 115 | **0,214** | **93,35%** | **93,89%** | **0,208** |

**Valor escolhido: p = 0,5.**

A p0.5 rodou primeiro com teto de 100 épocas e bateu no teto sem o early stopping agir. Retreinei com teto de 200: o melhor modelo continuou na época 95 e o treino parou na 115. O resultado saiu idêntico (mesma seed), então o teto de 100 não estava cortando nada.

## Resultados (p = 0,5)

| Classe | Recall | Δ vs v3 | Precisão |
|---|---|---|---|
| AnnualCrop | 93,7% | −0,3 | 91,2% |
| Forest | 97,3% | −1,3 | 99,3% |
| HerbaceousVegetation | 88,7% | +4,7 | 91,7% |
| Highway | **90,4%** | **+7,6** | 92,6% |
| Industrial | 96,0% | +5,6 | 96,8% |
| Pasture | 91,5% | +3,0 | 92,0% |
| PermanentCrop | 91,2% | +5,2 | 86,7% |
| Residential | 99,3% | +0,3 | 98,0% |
| River | 90,0% | +3,6 | 90,7% |
| SeaLake | 98,7% | +0,7 | 98,0% |

**Principais erros que sobraram:**
- HerbaceousVegetation → PermanentCrop: 19, e PermanentCrop → HerbaceousVegetation: 14
- River → Highway: 10, e Highway → River: 9 (eram 30 na v1)
- River → AnnualCrop: 7

## O que aprendi

**Dropout funcionou, e a dose importa.** Com 0,2 o teste subiu 1,7 ponto sobre a v3; com 0,5, mais 1 ponto. A Highway, pior classe desde a v1, passou de 82,8% para 90,4%.

**Treino abaixo da validação não é erro.** Com p = 0,5, a acurácia de treino ficou abaixo da validação até perto da época 60. No treino o modelo é medido com metade dos neurônios desligados e com imagens espelhadas; na validação ele roda inteiro, com as imagens originais. A diferença mostra o tamanho do "handicap" que o Dropout impõe.

**Mais regularização deixa o treino mais lento.** Com Dropout, a loss de validação passou até 16 épocas sem recorde (p0.2: da 43 para a 59) e depois voltou a melhorar. Com paciência 10, o treino teria parado antes, e a conclusão seria que o Dropout não ajudou.

**Nem todo erro é overfitting.** HerbaceousVegetation ↔ PermanentCrop ficou praticamente igual com 0,2 e com 0,5 (32 e 33 imagens). Mais regularização não resolve essa confusão; ela parece ser de capacidade do modelo de enxergar a diferença.

## Próximo passo

v5: a definir. Como o erro que sobrou parece ser de capacidade e não de overfitting, as opções são melhorar o que o modelo enxerga (BatchNorm, um modelo maior ou transfer learning) em vez de regularizar mais.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `runs/p0.X/train.py` | treina com flips e Dropout(p) e salva `runs/p0.X/models/best_model.pt` |
| `runs/p0.X/evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
| `runs/p0.X/figures/` | gráficos de cada rodada |
