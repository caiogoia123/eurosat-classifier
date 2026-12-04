# CNN v2: ColorJitter

**Mudança em relação à v1:** variação aleatória de cor nas imagens de treino. Modelo e protocolo iguais aos da v1.

```python
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03)
```

A validação e o teste continuam só com `ToTensor()`.

**Hipótese:** a v1 confundia Highway com River pela cor do fundo. Se a cor variar no treino, ela deixa de ser uma pista confiável e o modelo é obrigado a olhar a forma.

## Resultados

Rodada na GPU, 04/12/2026.

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 15) | 83,72% | 0,470 |
| **Teste** | **84,22%** | **0,445** |

O treino parou na época 35. O maior intervalo entre dois recordes de `val_loss` foi de 2 épocas.

| Classe | Recall | Δ vs v1 | Precisão |
|---|---|---|---|
| AnnualCrop | 88,3% | +1,6 | 90,1% |
| Forest | 95,7% | −1,6 | 95,7% |
| HerbaceousVegetation | **60,0%** | **−15,7** | 86,1% |
| Highway | 64,4% | −4,0 | 70,3% |
| Industrial | 96,4% | +5,2 | 87,0% |
| Pasture | 83,0% | 0,0 | 79,0% |
| PermanentCrop | 81,6% | +8,0 | 65,0% |
| Residential | 95,7% | −3,6 | 94,1% |
| River | **80,0%** | **−8,4** | 72,2% |
| SeaLake | 94,3% | +4,3 | 99,3% |

**Principais erros:**
- HerbaceousVegetation → PermanentCrop: 62 (21% das HerbaceousVegetation; eram 34 na v1)
- Highway → River: 30, e River → Highway: 25
- Highway → PermanentCrop: 20

## O que aprendi

> **Atenção (04/12/2026):** este texto foi escrito com a rodada em CPU (números no Histórico). As tabelas acima são da rodada na GPU; o texto ainda precisa ser revisto.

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
| CPU | até 100 épocas, paciência 20 | 84,52% (loss 0,448); melhor época 16, val 84,41% (loss 0,456); HerbaceousVegetation 71,3%, River 72,8% |
| **GPU (04/12/2026)** | até 100 épocas, paciência 20 | 84,22% (loss 0,445); melhor época 15, val 83,72% (loss 0,470); HerbaceousVegetation 60,0%, River 80,0% |

## Próximo passo

v3: em vez de mexer na cor, mexer na orientação (flips), que não muda a classe de uma foto de satélite.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina com ColorJitter e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
