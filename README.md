# Coconut Disease Identifier

This is a coconut leaf disease classification project I developed using PyTorch and FastAPI. The user uploads a leaf photo, and the model predicts one of five conditions and shows a confidence score. The website also gives a short explanation and suggested action for each result.

The five classes are Healthy, CCI, WCLWD Yellowing, WCLWD Flaccidity and WCLWD Drying.

## Tools used

Python and PyTorch (ResNet18)
FastAPI for the backend
HTML, CSS and JavaScript for the website
Pandas and scikit-learn for dataset handling
Pytest for tests

## How to run

I tested this setup with **Python 3.13**. Open PowerShell in the project folder and run:

powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --reload


Open **http://127.0.0.1:8000** in your browser. The API documentation is available at **http://127.0.0.1:8000/docs**.

The trained model is already in `models/coconut_resnet18.pth`, so you do not need to train it to use the website.

## Running the tests

From the project folder, run:

powershell
python -m pytest -q


## Project folders

`app/` - FastAPI backend
`frontend/` - website files
`src/` - model, preprocessing, dataset, training and evaluation code
`models/` - saved model weights
`notebook/` - original experiments
`tests/` - automated tests

## Dataset and results

The original notebook records **95.67% test accuracy** for ResNet18 on the five-class dataset. That number comes from the notebook experiments; the current project package does not include the raw training images or saved dataset split lists, so the result has not been reproduced from this package alone.

To use `src/train.py` or `src/evaluate.py`, the original images must be placed in `data/raw/`, in the folders expected by `src/dataset.py`. The model is not retrained when you run the website. Running the training script will replace the saved model, so keep a backup first.

## Limitations

This model assumes the uploaded photo is a coconut leaf. It does not check whether an image is from another plant or an unrelated object. The predictions should be treated as guidance rather than a confirmed field diagnosis.
