import sys
import os
import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Automl")))
from automl import AutoML

# Entraînement du modèle AutoML
dataset_dir = "../datasets/mushroom_caract"
automl = AutoML()
automl.fit(path=os.path.join(dataset_dir, "mushrooms"), train_method="h")
model = automl.model

# Charger le dataset pour récupérer les encodages
csv_path = os.path.join(dataset_dir, "mushrooms.csv")
df = pd.read_csv(csv_path)

# Exclure veil-type
FEATURE_ORDER = [f for f in df.columns[1:] if f != "veil-type"]

# Encodage factorisé comme le .data
ENCODING = {}
for col in FEATURE_ORDER:
    _, uniques = pd.factorize(df[col])
    ENCODING[col] = {v: i for i, v in enumerate(uniques)}

DEFAULTS = {f: list(ENCODING[f].keys())[0] for f in FEATURE_ORDER}

# GUI Tkinter
root = tk.Tk()
root.title("Mushroom Predictor 🍄")
root.geometry("500x750")

inputs = {}
row = 0

tk.Label(root, text="⚠️ Tous les champs sont obligatoires", font=("Arial", 12, "bold")).grid(row=row, column=0, columnspan=2, pady=5)
row += 1

for f in FEATURE_ORDER:
    tk.Label(root, text=f).grid(row=row, column=0, padx=5, pady=5, sticky="w")
    var = tk.StringVar(value=DEFAULTS[f])
    ttk.Combobox(
        root,
        textvariable=var,
        values=list(ENCODING[f].keys()),
        state="readonly"
    ).grid(row=row, column=1)
    inputs[f] = var
    row += 1

result = tk.Label(root, text="", font=("Arial", 12, "bold"))
result.grid(row=row+1, column=0, columnspan=2, pady=10)

# Prediction
def predict():
    # Vérifier que toutes les features sont remplies
    for f in FEATURE_ORDER:
        if inputs[f].get() == "":
            result.config(text=f"{f} est obligatoire !", fg="red")
            return

    # Encodage factorisé identique au .data
    x = [ENCODING[f][inputs[f].get()] for f in FEATURE_ORDER]
    X = np.array(x).reshape(1, -1)

    pred = model.predict(X)[0]

    if pred == 0:
        result.config(text="Vénéneux", fg="red")
    else:
        result.config(text="Comestible", fg="green")

tk.Button(root, text="Prédire", command=predict).grid(row=row, column=0, columnspan=2, pady=10)

root.mainloop()
