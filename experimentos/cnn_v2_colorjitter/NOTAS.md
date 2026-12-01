# CNN v2: ColorJitter

**Mudança em relação à v1:** variação aleatória de cor nas imagens de treino. Modelo e protocolo iguais aos da v1.

```python
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03)
```

A validação e o teste continuam só com `ToTensor()`.

**Hipótese:** a v1 confundia Highway com River pela cor do fundo. Se a cor variar no treino, ela deixa de ser uma pista confiável e o modelo é obrigado a olhar a forma.

## Resultados

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 16) | 84,41% | 0,456 |
| **Teste** | **84,52%** | **0,448** |

O treino parou na época 36. O maior intervalo entre dois recordes de `val_loss` foi de 4 épocas.

| Classe | Recall | Δ vs v1 | Precisão |
|---|---|---|---|
| AnnualCrop | 88,7% | +4,3 | 87,2% |
| Forest | 99,0% | +1,0 | 85,3% |
| HerbaceousVegetation | **71,3%** | **−11,7** | 77,5% |
| Highway | 65,2% | +1,2 | 76,9% |
| Industrial | 93,6% | 0,0 | 92,9% |
| Pasture | 75,0% | −3,5 | 80,6% |
| PermanentCrop | 81,2% | +2,8 | 65,5% |
| Residential | 96,0% | −3,0 | 95,1% |
| River | **72,8%** | **−15,2** | 82,7% |
| SeaLake | 95,0% | +4,0 | 99,0% |

## O que aprendi

**Resultado negativo: a cor é uma pista legítima.** Nessas imagens, os tons de verde são o que separa as classes de vegetação. Tirando essa pista:
- **HerbaceousVegetation → PermanentCrop** saltou para 55 imagens (18%), contra 19 na v1.
- **River** caiu 15 pontos. Os erros passaram a ir para Highway (19), Forest (14) e AnnualCrop (11).
- **Highway → River** caiu de 30 para 22, mas a Highway não melhorou: os erros só mudaram de lugar.

Atrapalhar a cor não ensinou o modelo a olhar a forma. Só tirou dele uma informação útil.

Outros pontos:
- Cada época ficou mais lenta (~110 s contra ~80 s da v1), por causa da transformação extra.
- O `train.py` ainda tem um print de teste (`train_ds[0]`) antes da criação do modelo. Ele consome números aleatórios e muda a inicialização dos pesos em relação à v1.

## Histórico

| Rodada | Protocolo | Teste |
|---|---|---|
| Original | até 40 épocas, paciência 5 | 84,59% (loss 0,441) |
| Atual | até 100 épocas, paciência 20 | 84,52% (loss 0,448) |

## Próximo passo

v3: em vez de mexer na cor, mexer na orientação (flips), que não muda a classe de uma foto de satélite.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com ColorJitter e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
