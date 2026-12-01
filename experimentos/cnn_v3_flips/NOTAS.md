# CNN v3: flips

**Mudança em relação à v1:** espelhamento aleatório, horizontal e vertical, nas imagens de treino. Modelo e protocolo iguais aos da v1. O ColorJitter da v2 foi descartado.

```python
transforms.RandomHorizontalFlip(),
transforms.RandomVerticalFlip(),
```

A validação e o teste continuam só com `ToTensor()`.

**Hipótese:** uma foto de satélite espelhada continua sendo da mesma classe. Variando a orientação, a mesma imagem quase nunca volta igual, e fica mais difícil decorar.

## Resultados

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 48) | 91,44% | 0,270 |
| **Teste** | **91,19%** | **0,283** |

O treino parou na época 68. O maior intervalo entre dois recordes de `val_loss` foi de 7 épocas (22 → 29 e 40 → 47).

| Classe | Recall | Δ vs v1 | Precisão |
|---|---|---|---|
| AnnualCrop | 94,0% | +9,7 | 88,7% |
| Forest | 98,7% | +0,7 | 92,8% |
| HerbaceousVegetation | 84,0% | +1,0 | 91,3% |
| Highway | **82,8%** | **+18,8** | 85,2% |
| Industrial | 90,4% | −3,2 | 97,4% |
| Pasture | 88,5% | +10,0 | 90,8% |
| PermanentCrop | 86,0% | +7,6 | 82,7% |
| Residential | 99,0% | 0,0 | 94,9% |
| River | 86,4% | −1,6 | 87,5% |
| SeaLake | 98,0% | +7,0 | 99,0% |

**Principais erros que sobraram:**
- HerbaceousVegetation → PermanentCrop: 22, e PermanentCrop → HerbaceousVegetation: 13
- Highway → River: 13 (eram 30 na v1), e River → Highway: 13
- Highway → AnnualCrop: 11, e Industrial → Highway: 11

## O que aprendi

**Augmentation como regularização.** Com os flips, o modelo continuou melhorando até a época 48; a v1 travou na 14. A distância entre treino e validação na melhor época caiu: 95% contra 91% aqui, contra 97% contra 85% no fim da v1. Ainda sobra um pouco de overfitting.

**Paciência.** Com paciência 5, o treino teria parado em um dos intervalos de 7 épocas sem recorde. Paciência 10 teria bastado; 20 só gastou 10 épocas a mais no fim.

## Histórico

| Rodada | Protocolo | Melhor época | Teste |
|---|---|---|---|
| 1ª | até 40 épocas, paciência 5 | 31 | 88,85% (loss 0,316) |
| 2ª | até 60 épocas, paciência 10 | n/d | 91,04% (loss 0,277) |
| Atual | até 100 épocas, paciência 20 | 48 | 91,19% (loss 0,283) |

A 2ª rodada mudou o teto de épocas e a paciência ao mesmo tempo, e sobrescreveu o modelo da 1ª. Por isso todas as versões foram retreinadas com o mesmo protocolo.

## Próximo passo

v4: Dropout na parte classificadora, para atacar o overfitting que ainda sobra.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com flips e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
