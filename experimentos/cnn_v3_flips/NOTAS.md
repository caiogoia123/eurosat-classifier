# CNN v3: flips

**Mudança em relação à v1:** espelhamento aleatório, horizontal e vertical, nas imagens de treino. Modelo e protocolo iguais aos da v1. O ColorJitter da v2 foi descartado.

```python
transforms.RandomHorizontalFlip(),
transforms.RandomVerticalFlip(),
```

A validação e o teste continuam só com `ToTensor()`.

**Hipótese:** uma foto de satélite espelhada continua sendo da mesma classe. Variando a orientação, a mesma imagem quase nunca volta igual, e fica mais difícil decorar.

## Resultados

Rodada na GPU, 04/12/2026.

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 42) | 90,89% | 0,272 |
| **Teste** | **91,22%** | **0,262** |

O treino parou na época 62. O maior intervalo entre dois recordes de `val_loss` foi de 5 épocas (30 → 35).

| Classe | Recall | Δ vs v1 | Precisão |
|---|---|---|---|
| AnnualCrop | 87,7% | +1,0 | 93,9% |
| Forest | 99,0% | +1,7 | 93,1% |
| HerbaceousVegetation | 84,0% | +8,3 | 90,0% |
| Highway | **80,8%** | **+12,4** | 90,6% |
| Industrial | 94,4% | +3,2 | 94,4% |
| Pasture | 92,0% | +9,0 | 86,8% |
| PermanentCrop | 86,0% | +12,4 | 81,7% |
| Residential | 98,7% | −0,6 | 95,8% |
| River | 90,0% | +1,6 | 85,2% |
| SeaLake | 97,7% | +7,7 | 97,7% |

**Principais erros que sobraram:**
- HerbaceousVegetation → PermanentCrop: 23, e PermanentCrop → HerbaceousVegetation: 18
- Highway → River: 19 (eram 33 na v1), e River → Highway: 7
- AnnualCrop → PermanentCrop: 14, e Highway → Industrial: 11

## O que aprendi

> **Atenção (04/12/2026):** este texto foi escrito com a rodada em CPU (números no Histórico). As tabelas acima são da rodada na GPU; o texto ainda precisa ser revisto.

**Augmentation como regularização.** Com os flips, o modelo continuou melhorando até a época 48; a v1 travou na 14. A distância entre treino e validação na melhor época caiu: 95% contra 91% aqui, contra 97% contra 85% no fim da v1. Ainda sobra um pouco de overfitting.

**Paciência.** Com paciência 5, o treino teria parado em um dos intervalos de 7 épocas sem recorde. Paciência 10 teria bastado; 20 só gastou 10 épocas a mais no fim.

## Histórico

| Rodada | Protocolo | Melhor época | Teste |
|---|---|---|---|
| 1ª | até 40 épocas, paciência 5 | 31 | 88,85% (loss 0,316) |
| 2ª | até 60 épocas, paciência 10 | n/d | 91,04% (loss 0,277) |
| CPU | até 100 épocas, paciência 20 | 48 | 91,19% (loss 0,283); val 91,44% (loss 0,270); Highway 82,8% |
| **GPU (04/12/2026)** | até 100 épocas, paciência 20 | 42 | 91,22% (loss 0,262); val 90,89% (loss 0,272); Highway 80,8% |

A 2ª rodada mudou o teto de épocas e a paciência ao mesmo tempo, e sobrescreveu o modelo da 1ª. Por isso todas as versões foram retreinadas com o mesmo protocolo.

## Próximo passo

v4: Dropout na parte classificadora, para atacar o overfitting que ainda sobra.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com flips e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
