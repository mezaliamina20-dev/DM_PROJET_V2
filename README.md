# DM_projet

Système multi-agents pour l'agriculture de précision (Data Mining Project).

## Structure du Projet

```
DM_projet/
├── agents/
│   ├── data_preprocessing_agent/   # Agent 1 : Audit, nettoyage et préparation des données tabulaires et images
│   ├── disease_agent/               # Agent 2 : Détection des maladies des plantes (ResNet9 CNN)
│   ├── yield_agent/                 # Agent 3 : Prédiction du rendement des cultures (LSTM)
│   ├── treatment_agent/             # Recommandations et dosages de traitement
│   └── orchestrator/                # Orchestrateur central du système
├── backend/                         # API backend
├── shared/                          # Schémas et utilitaires partagés
└── requirements.txt                 # Dépendances Python
```

## Agents Principaux

1. **Agent 1 - Data Preprocessing Agent (`agents/data_preprocessing_agent/`)**
   - Pipeline tabulaire : Nettoyage et validation de `crop_yield.csv`.
   - Pipeline vision : Audit d'intégrité et division stratifiée de `PlantVillage`.
   - Sorties : `outputs/cleaned_datasets/Crop_Yield/` et `outputs/cleaned_datasets/PlantVillage/`.

2. **Agent 2 - Disease Detection Agent (`agents/disease_agent/`)**
   - Modèle : ResNet9 CNN (PyTorch).
   - Entrée : Manifestes CSV nettoyés par l'Agent 1.
   - Script d'inférence : `agent.py`.

3. **Agent 3 - Yield Prediction Agent (`agents/yield_agent/`)**
   - Modèle : CropYieldLSTM (PyTorch).
   - Entrée : Données nettoyées et transformées de l'Agent 1 (`Crop_Yield/`).
   - Notebook & script d'inférence : `yield_lstm.ipynb` & `agent.py`.

4. **Agent 4 - Treatment Recommendation Agent (`agents/treatment_agent/`)**
   - Modèle : DecisionTreeClassifier (Scikit-Learn).
   - Prescription : 6 classes de traitement (Fongicides, Bactéricides, etc.) et règles météo d'aspersion.
   - Script d'inférence : `agent.py`.

5. **Orchestrateur LangGraph (`agents/orchestrator/`)**
   - Machine à états LangGraph reliant les agents de bout en bout.
   - Synthèse agronomique via Google Gemini LLM.

## Utilisation & Interface Frontend

Aucun backend séparé n'est nécessaire. L'interface utilisateur est construite avec **Streamlit** et appelle directement le pipeline en Python :

```bash
# Installation des dépendances
pip install -r requirements.txt

# Lancement de l'interface graphique
streamlit run app.py
# ou
python main.py
```

Système multi-agents pour l'agriculture de précision (Data Mining Project).

## Structure du Projet

```
DM_projet/
├── agents/
│   ├── data_preprocessing_agent/   # Agent 1 : Audit, nettoyage et préparation des données tabulaires et images
│   ├── disease_agent/               # Agent 2 : Détection des maladies des plantes (ResNet9 CNN)
│   ├── yield_agent/                 # Agent 3 : Prédiction du rendement des cultures (LSTM)
│   ├── treatment_agent/             # Recommandations et dosages de traitement
│   └── orchestrator/                # Orchestrateur central du système
├── backend/                         # API backend
├── shared/                          # Schémas et utilitaires partagés
└── requirements.txt                 # Dépendances Python
```

## Agents Principaux

1. **Agent 1 - Data Preprocessing Agent (`agents/data_preprocessing_agent/`)**
   - Pipeline tabulaire : Nettoyage et validation de `crop_yield.csv`.
   - Pipeline vision : Audit d'intégrité et division stratifiée de `PlantVillage`.
   - Sorties : `outputs/cleaned_datasets/Crop_Yield/` et `outputs/cleaned_datasets/PlantVillage/`.

2. **Agent 2 - Disease Detection Agent (`agents/disease_agent/`)**
   - Modèle : ResNet9 CNN (PyTorch).
   - Entrée : Manifestes CSV nettoyés par l'Agent 1.
   - Script d'inférence : `agent.py`.

3. **Agent 3 - Yield Prediction Agent (`agents/yield_agent/`)**
   - Modèle : CropYieldLSTM (PyTorch).
   - Entrée : Données nettoyées et transformées de l'Agent 1 (`Crop_Yield/`).
   - Notebook & script d'inférence : `yield_lstm.ipynb` & `agent.py`.

4. **Agent 4 - Treatment Recommendation Agent (`agents/treatment_agent/`)**
   - Modèle : DecisionTreeClassifier (Scikit-Learn).
   - Prescription : 6 classes de traitement (Fongicides, Bactéricides, etc.) et règles météo d'aspersion.
   - Script d'inférence : `agent.py`.

5. **Orchestrateur LangGraph (`agents/orchestrator/`)**
   - Machine à états LangGraph reliant les agents de bout en bout.
   - Synthèse agronomique via Google Gemini LLM.

## Utilisation & Interface Frontend

Aucun backend séparé n'est nécessaire. L'interface utilisateur est construite avec **Streamlit** et appelle directement le pipeline en Python :

```bash
# Installation des dépendances
pip install -r requirements.txt

# Lancement de l'interface graphique
streamlit run app.py
# ou
python main.py
```
