# AI Sentiment Analyzer

A Streamlit web app that classifies English text as **Positive** or **Negative** using a
pre-trained transformer model from Hugging Face.

**Live demo:** https://asmaa-sentiment-app.streamlit.app

## Model
[`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
— DistilBERT (~67M parameters) fine-tuned by its authors on the SST-2 dataset.
I did not train the model; I selected, integrated, tested, and deployed it.

## Features
- Single-text analysis with a confidence score
- Batch mode: many reviews at once, summary chart, CSV download
- Model cached after the first load for fast responses

## Run locally
```bash
pip install -r requirements.txt
python test_model.py      # quick check that the model works
streamlit run app.py
```

## Tech stack
Python · Hugging Face Transformers · PyTorch · Streamlit · Pandas

---
Built by **Asmaa Adel Ali** · [Portfolio](https://asmaa-adel-portfolio.streamlit.app)
