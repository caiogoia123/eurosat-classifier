# CNN v1: baseline

Primeira versão: CNN simples construída do zero, sem augmentation nem regularização. Serve de ponto de comparação para as próximas versões.

## Modelo

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → [64, 8, 8] → Flatten → Linear(128) → Linear(10)
```

- 549.290 parâmetros
- CrossEntropyLoss, Adam (lr = 0,001), batch 64
- Early stopping: paciência de 5 épocas sobre a loss de validação
- Transform: só `ToTensor()`

## Resultados

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 14) | 86,39% | 0,409 |
| **Teste** | **86,59%** | **0,398** |

Pior classe: **Highway**, com recall de 60%. A maior confusão é **Highway → River**: 44 imagens, ou 18% das Highways.

## O que aprendi com os erros

Na galeria de erros (`figures/comparacao_highway_river.png`), as Highways confundidas com River têm em comum um **fundo de floresta verde-escura** e um tom geral escuro, às vezes azulado. É o mesmo contexto dos rios. Já as Highways que o modelo acerta costumam ter um fundo claro, de plantação ou cidade.

Conclusão: o modelo se apoia mais na **cor e no fundo** do que na **forma** da faixa. O rio é largo e curvo; a estrada é fina e reta.

## Próximo passo

v2: `ColorJitter` no treino, para a cor deixar de ser uma pista confiável e o modelo ser obrigado a usar a forma.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `train.py` | treina e salva `models/best_model.pt` |
| `evaluate.py` | avalia no teste: matriz de confusão, recall, precisão e galerias de erros |
| `inspect_model.py` | passo a passo de uma imagem, camada por camada |
| `show_features.py` | filtros e mapas de ativação |
