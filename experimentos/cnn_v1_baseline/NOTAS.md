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
- Treinado na GPU (NVIDIA RTX 3050 Ti) desde 04/12/2026; antes, em CPU (ver Histórico)

## Resultados

Rodada na GPU, 04/12/2026.

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 15) | 84,87% | 0,439 |
| **Teste** | **85,81%** | **0,428** |

O treino parou na época 35, depois de 20 épocas sem melhora. O maior intervalo entre dois recordes de `val_loss` foi de 3 épocas (11 → 14).

| Classe | Recall | Precisão |
|---|---|---|
| AnnualCrop | 86,7% | 90,9% |
| Forest | 97,3% | 92,4% |
| HerbaceousVegetation | 75,7% | 83,8% |
| Highway | **68,4%** | 78,4% |
| Industrial | 91,2% | 93,8% |
| Pasture | 83,0% | 83,4% |
| PermanentCrop | 73,6% | 75,4% |
| Residential | 99,3% | 85,1% |
| River | 88,4% | 73,4% |
| SeaLake | 90,0% | 99,3% |

Pior classe: **Highway** (68,4%). As maiores confusões são **HerbaceousVegetation → PermanentCrop** (34 imagens, 11% das HerbaceousVegetation) e **Highway → River** (33 imagens, 13% das Highways).

## O que aprendi

> **Atenção (04/12/2026):** este texto foi escrito com a rodada em CPU (números no Histórico). As tabelas acima são da rodada na GPU; o texto ainda precisa ser revisto.

**Overfitting.** Na época em que parou, o modelo tinha 97% de acerto no treino e 85% na validação. Depois da época 14 ele só decorava o treino, e a loss de validação subia.

**Cor e fundo, não forma.** Na galeria de erros (`figures/comparacao_highway_river.png`), as Highways confundidas com River têm em comum um **fundo de floresta verde-escura** e um tom geral escuro, às vezes azulado. É o mesmo contexto dos rios. Já as Highways que o modelo acerta costumam ter um fundo claro, de plantação ou cidade. O modelo se apoia mais na **cor e no fundo** do que na **forma** da faixa. O rio é largo e curvo; a estrada é fina e reta.

## Histórico

| Rodada | Protocolo | Melhor época | Teste |
|---|---|---|---|
| Original | até 40 épocas, paciência 5 | 14 | 86,59% (loss 0,398); Highway 60%, Highway → River 44 |
| CPU | até 100 épocas, paciência 20 | 14 | 86,41% (loss 0,412); val 86,11% (loss 0,410); Highway 64,0%, Highway → River 30 |
| **GPU (04/12/2026)** | até 100 épocas, paciência 20 | 15 | 85,81% (loss 0,428); val 84,87% (loss 0,439); Highway 68,4%, Highway → River 33 |

A diferença entre as duas primeiras é ruído: mesma época escolhida, e as contas em paralelo na CPU mudam um pouco os arredondamentos.

Na GPU, mesmo com a mesma seed, as contas são feitas em outra ordem, e os números não reproduzem os da CPU. Por isso todas as versões foram retreinadas na GPU, para a comparação entre elas continuar no mesmo hardware.

## Próximo passo

v2: `ColorJitter` no treino, para a cor deixar de ser uma pista confiável e o modelo ser obrigado a usar a forma.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
| `inspect_model.py` | passo a passo de uma imagem, camada por camada |
| `show_features.py` | filtros e mapas de ativação |
