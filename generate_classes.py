"""Write classes.json from the dataset folder (one sub-folder per class).

Only real class folders are kept: hidden/system folders such as
".ipynb_checkpoints" and nested copies of the dataset such as "PlantVillage"
are skipped, so they can never become output classes of the model.

NOTE: the current crop_disease_model.h5 was trained with 17 outputs (it
included those two folders by mistake), so the committed classes.json keeps all
17 names in the same order and app.py masks out the two bad ones. If you
retrain the model, run this script first so the new model has 15 outputs.
"""
import json
import os

DATA_DIR = "Dataset"  # change this if your dataset folder is elsewhere
SKIP = {"PlantVillage"}

class_names = sorted(
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and not d.startswith(".")
    and d not in SKIP
)

with open("classes.json", "w") as f:
    json.dump(class_names, f, indent=4)

print(f"classes.json created with {len(class_names)} classes:")
print(class_names)
