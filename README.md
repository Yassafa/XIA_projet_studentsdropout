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

### Étape 1 : Comprendre les données

```bash
python Analyse_Preparation/import_documentation.py
python Analyse_Preparation/analyse_valeurs.py
```

### Étape 2 : Analyse Exploratoire
```bash
python Analyse_Preparation/analyse_exploratoire.py
```

### Étape 3 : Prétraitement et comparaison des modèles

```bash
python pretraitement_comparaison.py
```

Ce script :

1. charge `data.csv` ;
2. standardise les variables explicatives ;
3. crée les jeux `train_data.csv` et `test_data.csv` ;
4. recherche les meilleurs hyperparamètres ;
5. affiche les rapports de classification et les matrices de confusion.

### Étape 4 : Instances de test et explications XAI

```bash
python instances_test.py
```

Ce script entraîne un classificateur XGBoost et crée les fichiers suivants dans `Instances_test/` :

- `instances_test.csv` : 15 instances représentatives de la base de test ;
- `reserved_instances.csv` : 3 instances réservées distinctes ;
- `anchor_rules.csv` : règles Anchors, précision locale et couverture ;
- `counterfactuals.csv` : contrefactuels générés pour les 15 instances ;
- `explanations.txt` : explications SHAP, Anchors et contrefactuelles sérialisées.
