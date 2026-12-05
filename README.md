# Infant Cry Reason Classification

CSDS4208 Deep Learning course project. We classify the likely reason behind an infant's cry from a short audio clip, using CNN and CRNN models trained on log-Mel spectrograms.

The five classes are `belly_pain`, `burping`, `discomfort`, `hungry` and `tired`.

## Contents

| Path | What it is |
|------|------------|
| `Infant_Cry_Classification.ipynb` | Data preparation, feature extraction, model training and evaluation |
| `cry_model.keras` | The trained model used by the app |
| `app.py` | Streamlit app: upload a `.wav` file and get the predicted reason |
| `donateacry_corpus_cleaned_and_updated_data/` | Training data, one folder per class |
| `for testing/` | One sample clip per class for trying the app |
| `CSDS4208_Project_Report.docx` | Project report |
| `CSDS4208_IEEE_Paper.docx` | Paper in IEEE format |

## Live app

Try it online: https://infant-cry-classification-539ndwddnpmu43h4scd4qx.streamlit.app/

## Running the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the address Streamlit prints and upload a clip, for example one from `for testing/`.

Audio is resampled to 8 kHz and padded or cut to 7 seconds before prediction, the same way as in training.

The prediction is a suggestion only, not a medical diagnosis.

## Data

The dataset is the cleaned version of the [donateacry corpus](https://github.com/gveres/donateacry-corpus), released under the Open Database License. See `donateacry_corpus_cleaned_and_updated_data/README.md` for details on its source, labels and license.

## Team

- Hamida Al Mandhari (team lead)
- Mariya Al Balushi
- Malak Maher
