# PoC_Mushroom_Class_Prediction_by_AutoML 🍄

This repository is a **proof of concept** demonstrating that it is possible to classify mushrooms as **edible** or **poisonous** based on their features, using our AutoML package and an open-source Kaggle dataset.

## Dataset

The project uses the following dataset:
[Mushroom Classification Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/mushroom-classification)

It contains 22 categorical features describing mushrooms (such as cap shape, color, odor, gill characteristics, and stalk features) along with the target class (`edible` or `poisonous`).

## Features

Some of the key features include:

* `cap-shape`, `cap-surface`, `cap-color`
* `bruises`, `odor`
* `gill-attachment`, `gill-spacing`, `gill-size`, `gill-color`
* `stalk-shape`, `stalk-root`, `stalk-surface-above-ring`, `stalk-surface-below-ring`
* `stalk-color-above-ring`, `stalk-color-below-ring`
* `veil-type`, `veil-color`, `ring-number`, `ring-type`
* `spore-print-color`, `population`, `habitat`

All features are **categorical** and are encoded to match the format expected by the AutoML pipeline.

## Usage

1. Launch the GUI:

```bash
python basic_guesser.py
```

2. Select the feature values for a mushroom and click **Predict**.
   The tool will output whether the mushroom is **edible** or **poisonous** .

## Notes

* All features are **mandatory** for prediction.
* The AutoML model has been trained to mimic the `.data` and `.solution` format, ensuring consistency with the original dataset.
* This is a **proof of concept** and should **not** be used to determine mushroom edibility in real life.