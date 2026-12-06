# Plant Health AI

I built this project to classify plant leaf images into 38 disease and healthy classes across 14 plant species from the PlantVillage dataset.

The deployed app uses Streamlit and a saved TensorFlow model. I have also included the two notebooks from the model experiments so the training work can be followed separately from the app.

## Files

- `app.py` - Streamlit app for uploading and classifying a leaf image.
- `plant_disease_model.h5` - model file loaded by the app.
- `notebooks/01_Custom_CNN.ipynb` - the CNN I trained from scratch.
- `notebooks/02_Transfer_Learning.ipynb` - experiments with MobileNetV2 transfer learning and fine-tuning.
- `requirements.txt` and `runtime.txt` - deployment dependencies and Python version.

## Run locally

Use Python 3.11. Install the packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keep `plant_disease_model.h5` in the same folder as `app.py`.

## Model experiments

I started with a four-block CNN using randomly initialized weights. I then tried MobileNetV2 with ImageNet weights and fine-tuned part of the network for the plant classes.

The notebooks expect the PlantVillage class folders inside a local `data` folder. The dataset is not included here. Download it from [Kaggle](https://www.kaggle.com/datasets/vipoooool/plantdisease) and follow the folder layout described in the notebooks.

## Evaluation note

The transfer-learning notebook records 92.69% accuracy on its held-out test generator. A separate evaluation report used a different split and preprocessing setup and reports 84% accuracy. These figures are from different evaluation runs and should not be compared as though they came from one test. The evaluation should be rerun with one fixed split and preprocessing pipeline before choosing a final reported result.

The app classifies one uploaded image at a time. It is a project prototype and is not a replacement for advice from an agricultural specialist.
