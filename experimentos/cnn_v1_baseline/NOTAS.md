# CNN v1: baseline

Primeira versão: CNN simples construída do zero, sem augmentation nem regularização. Serve de ponto de comparação para as próximas versões.

## Modelo

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → [64, 8, 8] → Flatten → Linear(128) → Linear(10)
```

- 549.290 parâmetros
- CrossEntropyLoss, Adam (lr = 0,001), batch 64, seed 42
- Até 100 épocas, early stopping com paciência de 20 épocas sobre a loss de validação
- Transform: só `ToTensor()`

## Resultados

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 14) | 86,11% | 0,410 |
| **Teste** | **86,41%** | **0,412** |

O treino parou na época 34, depois de 20 épocas sem melhora. O maior intervalo entre dois recordes de `val_loss` foi de 3 épocas, então a paciência maior não mudou nada.

| Classe | Recall | Precisão |
|---|---|---|
| AnnualCrop | 84,3% | 91,7% |
| Forest | 98,0% | 89,9% |
| HerbaceousVegetation | 83,0% | 83,6% |
| Highway | **64,0%** | 82,1% |
| Industrial | 93,6% | 94,0% |
| Pasture | 78,5% | 86,3% |
| PermanentCrop | 78,4% | 73,1% |
| Residential | 99,0% | 90,0% |
| River | 88,0% | 74,8% |
| SeaLake | 91,0% | 97,2% |

Pior classe: **Highway**. A maior confusão é **Highway → River**: 30 imagens, ou 12% das Highways.

## O que aprendi

**Overfitting.** Na época em que parou, o modelo tinha 97% de acerto no treino e 85% na validação. Depois da época 14 ele só decorava o treino, e a loss de validação subia.

**Cor e fundo, não forma.** Na galeria de erros (`figures/comparacao_highway_river.png`), as Highways confundidas com River têm em comum um **fundo de floresta verde-escura** e um tom geral escuro, às vezes azulado. É o mesmo contexto dos rios. Já as Highways que o modelo acerta costumam ter um fundo claro, de plantação ou cidade. O modelo se apoia mais na **cor e no fundo** do que na **forma** da faixa. O rio é largo e curvo; a estrada é fina e reta.

## Histórico

| Rodada | Protocolo | Melhor época | Teste |
|---|---|---|---|
| Original | até 40 épocas, paciência 5 | 14 | 86,59% (loss 0,398); Highway 60%, Highway → River 44 |
| Atual | até 100 épocas, paciência 20 | 14 | 86,41% (loss 0,412) |

A diferença entre as duas é ruído: mesma época escolhida, e as contas em paralelo na CPU mudam um pouco os arredondamentos.

## Próximo passo

v2: `ColorJitter` no treino, para a cor deixar de ser uma pista confiável e o modelo ser obrigado a usar a forma.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
| `inspect_model.py` | passo a passo de uma imagem, camada por camada |
| `show_features.py` | filtros e mapas de ativação |
