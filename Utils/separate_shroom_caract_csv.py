import pandas as pd
import os

# Chemin vers le fichier CSV Kaggle
input_csv = "../datasets/mushroom_caract/mushrooms.csv"

# Répertoire de sortie pour AutoML
output_dir = "../datasets/mushroom_caract"
os.makedirs(output_dir, exist_ok=True)

# Charger le dataset
df = pd.read_csv(input_csv)

# Séparer features et target
X = df.drop(columns=["class"]).copy()
y = df["class"].copy()

# Encoder toutes les colonnes catégorielles en entiers
for col in X.columns:
    X[col], _ = pd.factorize(X[col])

# Encoder la target 'class' (edible/poisonous) en 0/1
y, _ = pd.factorize(y)
y = pd.Series(y)

# Sauvegarder les fichiers pour AutoML
data_path = os.path.join(output_dir, "mushrooms.data")
solution_path = os.path.join(output_dir, "mushrooms.solution")

# AutoML attend un format .data en valeurs séparées par espace
X.to_csv(data_path, sep=" ", index=False, header=False)
y.to_csv(solution_path, sep=" ", index=False, header=False)

print(f"[INFO] Dataset préparé pour AutoML:")
print(f"  - Data: {data_path}")
print(f"  - Solution: {solution_path}")
