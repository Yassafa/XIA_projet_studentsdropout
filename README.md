# Prédiction du décrochage universitaire

Ce projet étudie le risque de décrochage scolaire à partir du jeu de données « Predict Students' Dropout and Academic Success ». Il compare plusieurs modèles de classification, puis utilise différentes méthodes d'explicabilité de l'IA pour analyser les prédictions.

## Contenu du projet

- `data.csv` : jeu de données complet.
- `train_data.csv` : données d'entraînement utilisées par les modèles.
- `test_data.csv` : données de test utilisées pour l'évaluation.
- `pretraitement_comparaison.py` : préparation des données, comparaison et calibration de plusieurs modèles.
- `instances_test.py` : entraînement d'un modèle XGBoost et génération des explications SHAP, Anchors et contrefactuelles.
- `Analyse_Preparation/` : scripts d'analyse exploratoire et résultats descriptifs.
- `Instances_test/` : instances sélectionnées et fichiers d'explications générés.

## Modèles comparés

Le script `pretraitement_comparaison.py` évalue les modèles suivants :

- Régression logistique
- Arbre de décision
- Forêt aléatoire
- K plus proches voisins
- Machine à vecteurs de support
- Réseau de neurones MLP
- XGBoost


## Méthodes d'explication

Le script `instances_test.py` applique trois approches explicatives :

- **SHAP**
- **Anchors**
- **Contrefactuels avec DiCE**

## Installation

Python 3.10 recommendé

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sous Windows :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Utilisation

Exécutez les scripts depuis la racine du projet afin que les chemins relatifs soient correctement résolus.
