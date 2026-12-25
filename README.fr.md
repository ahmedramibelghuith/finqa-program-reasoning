# FinQA Program Reasoning

[English](README.md) · **Français**

[![Tests](https://github.com/ahmedramibelghuith/finqa-program-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmedramibelghuith/finqa-program-reasoning/actions/workflows/tests.yml)

Par **Ahmed Rami Belghuith** · **[Démo en ligne](https://ahmedramibelghuith.github.io/finqa-program-reasoning/)** (en anglais)

Répondre à une question sur un rapport financier demande en général un calcul : une marge, un taux de croissance, une moyenne sur une ligne de tableau. Dans ce projet, un modèle de langage écrit ce calcul sous la forme d'un court programme. Le programme est ensuite exécuté, et son résultat est évalué sur [FinQA](https://github.com/czyssrs/FinQA), un jeu de données de questions-réponses.

```
Question :  what percentage of total facilities as measured in square feet are leased?
Programme : divide(8.1, 56.0)
Réponse :   0.14464
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" alt="Exactitude d'exécution sur 500 questions. 0-shot : Llama 0,4 %, Mistral 0,8 %. 3-shot : 2,0 %, 12,4 %. 5-shot : 3,2 %, 15,0 %. LoRA : 43,4 %, 44,2 %.">
</picture>

Le projet compare l'apprentissage en contexte, les nouvelles tentatives après erreur, LoRA, QLoRA et l'appel d'outils, avec les mêmes données, le même évaluateur et les mêmes modèles de base.

## Démo

**[Ouvrir la démo en ligne](https://ahmedramibelghuith.github.io/finqa-program-reasoning/)** pour parcourir les 1 147 questions de test avec le rapport, le programme de chaque modèle LoRA, chaque étape du calcul et la bonne réponse. La démo affiche des prédictions enregistrées : aucun modèle ne tourne en direct.

Pour la lancer sur votre ordinateur, sans GPU ni téléchargement de modèle :

```bash
python -m http.server 8000 --bind 127.0.0.1 -d docs
```

Ouvrez ensuite http://localhost:8000.

## Résultats

C'est le fine-tuning qui a fait la plus grande différence. Sur les mêmes 500 questions de test, LoRA atteint 43 à 44 % d'exactitude d'exécution, contre 15 % pour le meilleur prompt few-shot.

| Méthode | Llama 3 8B Instruct | Mistral 7B Instruct v0.2 |
|---|---|---|
| 0-shot | 0,4 % | 0,8 % |
| 3-shot | 2,0 % | 12,4 % |
| 5-shot | 3,2 % | 15,0 % |
| **LoRA** | **43,4 %** | **44,2 %** |
| **LoRA, les 1 147 questions de test** | **45,3 %** | **45,3 %** |

Les sorties des modèles proviennent d'expériences antérieures, dont les scripts se trouvent dans [`legacy/`](legacy). Je les ai réévaluées avec l'évaluateur de ce dépôt, en prenant le premier programme de chaque sortie. Le code d'entraînement et d'inférence présent ici n'a pas encore été évalué.

Les lignes 0-, 3- et 5-shot partagent la même configuration de prompt, la meilleure des deux essayées avec Mistral. Beaucoup de sorties few-shot n'étaient pas des programmes valides, surtout avec Llama, où seulement 8 % se sont exécutés dans le test 5-shot. Une partie de l'écart vient donc du format de sortie, et pas uniquement du raisonnement.

Les fichiers de prédictions sont dans [`results/`](results). Pour reproduire le tableau :

```bash
python -m finqa evaluate results/llama-3-8b-instruct/lora.json
python -m finqa evaluate results/mistral-7b-instruct-v0.2/icl-5shot.json --predicted-only
```

Les fichiers few-shot couvrent 500 questions et nécessitent donc `--predicted-only`. Chaque entrée contient le programme et la réponse extraits de la sortie du modèle, et non le texte complet.

### Exécuter le programme donne de meilleurs résultats que le calcul du modèle

Chaque sortie LoRA contient un programme et une réponse que le modèle a calculée lui-même. Sur les 1 147 questions de test :

| Correct à 0,5 % près | Llama 3 8B Instruct | Mistral 7B Instruct v0.2 |
|---|---|---|
| Réponse écrite par le modèle | 31,7 % | 29,4 % |
| **Résultat de l'exécution de son programme** | **46,1 %** | **45,9 %** |

L'exécution du programme a corrigé 167 réponses de Llama et 194 de Mistral, et en a dégradé respectivement 2 et 4. Ce gain suppose d'obtenir des programmes valides. Avec le prompt 5-shot, Mistral a moins progressé (de 12,2 % à 15,8 %), et Llama a obtenu de meilleurs résultats avec ses réponses écrites (11,4 %) qu'avec ses programmes (3,2 %).

### Où les modèles LoRA se trompent

| Résultat | Llama 3 8B Instruct | Mistral 7B Instruct v0.2 |
|---|---|---|
| Correct | 520 | 520 |
| Bonnes opérations, mauvais nombres ou mauvaises lignes de tableau | 329 | 317 |
| Mauvaises opérations et mauvaises entrées | 262 | 257 |
| Résultat faux d'un facteur 100 | 15 | 14 |
| Bonnes entrées, mauvaises opérations | 8 | 15 |
| Bonnes opérations et bonnes entrées, mauvais ordre | 6 | 10 |
| Programme illisible ou impossible à exécuter | 7 | 14 |

La plupart des erreurs viennent de mauvaises entrées. Mieux repérer les bons chiffres dans le rapport semble donc une piste d'amélioration plus prometteuse que la syntaxe des programmes.

## Installation

Python 3.10 ou une version ultérieure est requis. Le téléchargement des données, la vérification du plan d'expériences et l'évaluation des prédictions fonctionnent sur CPU :

```bash
git clone https://github.com/ahmedramibelghuith/finqa-program-reasoning.git
cd finqa-program-reasoning
pip install "pyyaml>=6.0"
python -m finqa download
python -m finqa plan
```

`download` récupère environ 100 Mo depuis le dépôt officiel de FinQA, à une révision fixe, et vérifie la somme de contrôle de chaque fichier. `plan` vérifie les données et liste toutes les exécutions prévues.

Pour l'entraînement et l'inférence, installez toutes les dépendances avec `pip install -r requirements.txt`. Les modèles par défaut nécessitent :

- un GPU NVIDIA prenant en charge bfloat16 nativement ; 24 Go de mémoire sont un bon point de départ
- l'accès à [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) et à [Mistral 7B Instruct v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) sur Hugging Face

## Utilisation

```bash
# Vérification rapide de bout en bout sur 8 exemples par partition
python -m finqa run --limit 8

# Expérience complète : entraîner les adaptateurs, puis prédire et évaluer chaque variante
python -m finqa run

# Une étape à la fois
python -m finqa train --model mistral-7b-instruct-v0.2 --method lora
python -m finqa predict --model mistral-7b-instruct-v0.2 --variant lora

# Évaluer un fichier de prédictions enregistré
python -m finqa evaluate predictions.json

# Régénérer le graphique et les données de la démo après une modification de results/
python -m finqa site

# Comparer les réponses écrites aux programmes exécutés et compter les types d'erreurs
python -m finqa analyze predictions.json
```

Les résultats sont enregistrés dans `runs/`. Une exécution interrompue reprend là où elle s'est arrêtée. Un dossier d'exécution ne peut pas être réutilisé si le code, les données ou les paramètres ont changé.

Un fichier de prédictions est une liste JSON avec une entrée par question de test :

```json
[{"id": "INTC/2015/page_41.pdf-4", "predicted_program": "divide(8.1, 56.0)", "predicted_answer": "0.145"}]
```

`predicted_answer` est facultatif et n'est utilisé que par `analyze`.

## Expériences

| Variante | Fonctionnement |
|---|---|
| `icl-0shot`, `icl-3shot`, `icl-5shot` | Interroge le modèle de base avec 0, 3 ou 5 exemples résolus |
| `icl-executor` | Utilise 5 exemples et renvoie les erreurs d'exécution au modèle, avec 2 nouvelles tentatives au maximum |
| `lora` | Entraîne un adaptateur LoRA |
| `qlora` | Entraîne un adaptateur LoRA sur un modèle de base en 4 bits |
| `lora-tool-calling` | Le modèle LoRA exécute une opération à la fois et voit chaque résultat |

Les modèles, les paramètres d'entraînement et les variantes sont définis dans [`configs/experiments.yaml`](configs/experiments.yaml).

## Évaluation

- **Exactitude d'exécution :** le résultat du programme correspond à la réponse de référence à 5 décimales près.
- **Équivalence des programmes :** le programme calcule la même formule que le programme de référence ; `add(a, b)` équivaut donc à `add(b, a)`. Les modèles LoRA obtiennent 42,3 % (Llama) et 42,7 % (Mistral).
- **Correspondance exacte :** le programme contient les mêmes opérations et les mêmes opérandes, dans le même ordre que le programme de référence.

`evaluate` exécute chaque programme sur le tableau officiel et ignore toute réponse écrite par le modèle. Les programmes absents ou invalides sont comptés comme faux. Les programmes ne peuvent utiliser qu'un ensemble fixe d'opérations arithmétiques et de tableau, et le package `finqa` ne transmet jamais les sorties du modèle à `eval`.

## Tests

```bash
python -m unittest discover -s tests
```

## Données et licence

Les données proviennent de *FinQA: A Dataset of Numerical Reasoning over Financial Data* (Chen et al., EMNLP 2021) : [article](https://arxiv.org/abs/2109.00122), [dépôt](https://github.com/czyssrs/FinQA). Le jeu de données complet n'est pas inclus ici, mais `docs/data/` contient les questions de test et les textes de rapports affichés dans la démo.

Le crédit d'auteur et la [licence MIT](LICENSE) couvrent le code situé hors de [`legacy/`](legacy). Les anciens scripts de ce dossier sont conservés à titre de référence et ne sont couverts ni par l'un ni par l'autre. Les modèles de base ont leurs propres licences.
