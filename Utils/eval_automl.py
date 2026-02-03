import sys
import os

# Ajouter le dossier parent dans le path pour pouvoir importer le module automl
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Automl")))

from automl import AutoML

# Chemins vers les fichiers déjà préparés
dataset_dir = "../datasets/mushroom_caract"
data_file = os.path.join(dataset_dir, "mushrooms.data")
solution_file = os.path.join(dataset_dir, "mushrooms.solution")

automl = AutoML()

# Initialiser AutoML avec le dataset
print("\n=== Training AutoML on mushroom dataset ===")
model = automl.fit(path=os.path.join(dataset_dir, "mushrooms"), train_method='h')

# Évaluer le modèle entraîné
print("\n=== Evaluating trained AutoML model ===")
metrics = automl.eval()
print("\nMetrics:", metrics)

# Faire des prédictions sur le même dataset
print("\n=== Making predictions ===")
predictions = automl.predict(test_path=data_file)
print("First 10 predictions:", predictions[:10])
