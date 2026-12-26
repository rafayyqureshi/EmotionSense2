# EmotionSense2

[Try the classifier](https://rafay-qureshi.netlify.app/#emotion) · [Test metrics and confusion matrix](metrics.json) · [Training pipeline](benchmark.py)

An English text classifier that runs locally in Python and in the browser. Both use the same fitted weights. No API key or model server is required.

## Held-out evaluation

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Most common training label | 34.64% | 0.086 |
| TF-IDF + balanced logistic regression | **88.82%** | **0.844** |

The [DAIR-AI Emotion corpus](https://huggingface.co/datasets/dair-ai/emotion) contains English social media posts labeled for sadness, joy, love, anger, fear and surprise. The training script pins the revision and verifies each file by SHA-256. It removes duplicate token sequences within and across the official splits, prioritizing training, then validation, then test. The remaining splits contain 15,969 / 1,993 / 1,986 texts.

A 5,000-term vocabulary and IDF are fitted only on training text. Validation macro F1 selects C=10 from 1, 10 and 50. The reported test scores use the exported six-decimal weights. The benchmark checks every test prediction against scikit-learn. Confusion matrix rows are actual labels, columns are predictions.

Surprise had the weakest F1 (0.699, 65 examples). Bag-of-words features lose word order and can miss negation or sarcasm. Scores are uncalibrated. A prediction describes language in a post, not the author's mental state. Unknown vocabulary produces no prediction.

## Run with Python 3.12

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

The default classifier uses the checked-in JSON model. To reproduce the weights and report from the original data, run the following in a clean environment from this directory.

```sh
python -m pip install -r benchmark-requirements.txt
OPENBLAS_NUM_THREADS=1 python benchmark.py
python -m unittest test_inference
```

The benchmark downloads the splits or accepts matching train.parquet, validation.parquet and test.parquet files. Raw posts are excluded from this repository.

## Optional neural models

The original BERT and GPT training scripts remain available. Install PyTorch for your hardware alongside the app dependencies and run `python setup_and_train.py --num_epochs 2` before selecting local checkpoints. The numbers above apply only to the linear model. Missing dependencies or weights never trigger generated predictions.
