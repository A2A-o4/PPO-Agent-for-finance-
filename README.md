# Agent PPO pour le trading d'actions

Un agent d'apprentissage par renforcement décide chaque jour quelle part de son capital investir dans une action : 0 %, 50 % ou 100 %. L'algorithme PPO est écrit à la main avec PyTorch, sans bibliothèque de RL.

L'agent est entraîné sur AAPL, GOOGL et AMZN, puis évalué sur près de trois ans de données qu'il n'a jamais vues (janvier 2024 à octobre 2026).

**En bref :** la version améliorée trade environ 9 fois moins que la version de base et passe d'un Sharpe de 0,32 à 0,79. Elle ne bat pas encore le Buy & Hold (0,87).

![Portefeuille et positions sur AAPL pendant le test](figures/test_AAPL.png)

## Les deux approches

Le code PPO est le même. Seuls trois réglages changent :

| | PPO de base | PPO amélioré |
|---|---|---|
| Encodeur | MLP (aplatit les 30 jours) | LSTM (lit les 30 jours dans l'ordre) |
| γ | 0,95 (≈ 20 jours) | 0,99 (≈ 100 jours) |
| Frais à l'entraînement | 0,1 % | 0,5 % |

La version de base tradait beaucoup trop. Des frais plus élevés à l'entraînement apprennent à l'agent à changer de position moins souvent. Pendant la validation et le test, les deux versions paient les mêmes frais de 0,1 %.

## Résultats sur le test

Moyenne sur les trois actions. Pour les agents, moyenne ± écart-type sur 3 graines.

| Stratégie | Sharpe | Rendement (%) | Max drawdown (%) | Trades | % investi |
|---|---|---|---|---|---|
| PPO de base | 0,32 ± 0,17 | 14,68 ± 11,95 | 28,65 ± 0,92 | 305,67 ± 15,28 | 54,72 ± 1,90 |
| **PPO amélioré** | **0,79 ± 0,06** | **63,83 ± 12,35** | **30,14 ± 2,57** | **33,33 ± 3,76** | **84,04 ± 10,85** |
| Buy & Hold | 0,87 | 84,04 | 31,55 | 1 | 100 |
| SMA 20/50 | 0,56 | 38,55 | 27,63 | 16,67 | 62,91 |
| Aléatoire (20 tirages) | 0,07 ± 0,17 | 0,18 ± 9,93 | 28,09 ± 3,34 | 473,78 ± 6,92 | 50,21 ± 0,85 |

Un agent investi à 84 % gagne forcément une partie de la hausse du marché. Pour isoler ses choix, je le compare à un portefeuille investi en permanence à la même hauteur :

| | Exposition moyenne | Rendement de l'agent | Exposition constante équivalente |
|---|---|---|---|
| PPO de base | 55 % | 14,7 % | 44,1 % |
| PPO amélioré | 84 % | 63,8 % | 69,9 % |

L'agent amélioré reste légèrement en dessous : il a appris à moins trader, mais pas encore à choisir les bons moments.

<details>
<summary>Autres figures : apprentissage, GOOGL et AMZN</summary>

![Courbes d'apprentissage](figures/apprentissage.png)
![Test sur GOOGL](figures/test_GOOGL.png)
![Test sur AMZN](figures/test_AMZN.png)

</details>

## Comment ça marche

**Données.** Prix journaliers ajustés, de 2012 à octobre 2026, découpés dans l'ordre chronologique :

| Train | Validation | Test |
|---|---|---|
| 2012 à 2021 | 2022 à 2023 | 2024 à octobre 2026 |

La normalisation utilise uniquement les statistiques du train. La validation sert à choisir le modèle ; le test ne sert qu'à l'évaluation finale.

**Environnement**

- **État** : les 30 derniers jours × 9 indicateurs (rendements sur 1, 5 et 20 jours, volatilité, RSI, MACD, bandes de Bollinger, volume, amplitude), plus la position actuelle, soit 271 nombres.
- **Action** : exposition de 0 %, 50 % ou 100 %.
- **Récompense** : log-rendement journalier du portefeuille après frais, en %.
- **Épisode** : 252 jours de bourse à partir d'une date aléatoire.

**Agent.** Acteur et critique avec chacun leur encodeur, avantages GAE (λ = 0,95), clip à 0,2, bonus d'entropie de 0,01, Adam à 3e-4. Chaque agent est entraîné sur 300 000 pas, et le modèle gardé est celui qui a le meilleur Sharpe moyen sur la validation.

## Lancer le projet

```bash
git clone https://github.com/A2A-o4/PPO-Agent-for-finance-.git
cd PPO-Agent-for-finance-
pip install -r requirements.txt
jupyter notebook PPO.ipynb
```

Les données et les modèles entraînés sont inclus : le notebook les recharge et refait toute l'évaluation en moins d'une minute sur CPU.

- **Réentraîner** : supprimer les fichiers `.pt` de `models/`. Sur CPU, compter environ 10 min par graine pour le MLP et 30 min pour le LSTM.
- **Tester rapidement toute la chaîne** : mettre `QUICK = True` dans la cellule de configuration.

## Structure

```
├── PPO.ipynb          # tout le projet : données, environnement, PPO, entraînement, évaluation
├── data/              # prix journaliers (AAPL, GOOGL, AMZN)
├── models/            # modèles entraînés (.pt), journaux (.json) et tableau des résultats
├── figures/           # figures du README
└── requirements.txt
```

## Limites et suite

- Trois actions seulement, toutes de grandes valeurs technologiques américaines qui ont beaucoup monté : un contexte très favorable au Buy & Hold.
- Pas de vente à découvert ni de slippage.
- Prochaine étape : tester l'agent sur des périodes de marché plus instables.

Projet réalisé à des fins pédagogiques, ce n'est pas un conseil en investissement. Les prix proviennent de Yahoo Finance via `yfinance`.

## Auteur

**Ayoub Assim** · [GitHub](https://github.com/A2A-o4) · [LinkedIn](https://www.linkedin.com/in/assim-ayoub-815a29267)
