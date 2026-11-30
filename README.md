# CSN441 Mini Project: Waste Classification Using Images

A beginner-friendly CNN image-classification project with six classes:
`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

## Recommended setup
- Python 3.10 or 3.11
- Google Colab (recommended for training) or a computer with Python installed
- A publicly available Garbage Classification image dataset arranged in class folders

## Dataset
Download a six-class Garbage Classification dataset from Kaggle. One commonly used dataset is:
https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification

Check the dataset's current folder structure and license/terms before use. The dataset should contain one folder per class. Folder names should be `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash` (case-insensitive). If the downloaded dataset has an extra parent folder, point the script to the folder containing the six class folders.

Example:
```
dataset/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  trash/
```

## Google Colab steps
1. Open https://colab.research.google.com/
2. Upload `prepare_dataset.py`, `train.py`, and `evaluate.py` or upload this ZIP and extract it.
3. Upload/extract your dataset into the Colab working directory. For example, after extraction, set `SOURCE_DIR` to `/content/garbage_classification`.
4. Run:
```
!python prepare_dataset.py --source /content/garbage_classification --output ./data
!python train.py --data ./data --epochs 15
!python evaluate.py --data ./data
```
5. Download the generated `artifacts/` folder. It contains the trained model, class names, plots and evaluation results.

If training is too slow, begin with `--epochs 5` to verify that everything works. For your final results, train for longer and record the actual outputs.

## Run the Streamlit application
After training, keep `artifacts/waste_classifier.keras` and `artifacts/class_names.json` in the project folder. Install requirements and run:
```
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown in the terminal, usually http://localhost:8501.

## Run prediction from terminal
```
python predict.py --image path/to/your_test_image.jpg
```

## Important academic note
Do not copy sample accuracy values from anywhere. Your accuracy, loss, classification report and confusion matrix must come from your own training and test run. Keep a record of your dataset source, number of images, training settings and actual results. The model is an image classifier and may predict incorrectly on images unlike its training dataset.
