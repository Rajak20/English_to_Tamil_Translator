# Lingua — English to Tamil Translator

A Streamlit translation application with a modern dark-gradient interface. It translates English text into Tamil using Meta's M2M100 multilingual translation model.

## Features

- English-to-Tamil translation
- Responsive two-panel translator interface
- Sample sentences
- Character counter
- Recent translation history for the current session
- Clear input and history controls
- CPU and CUDA device detection

## Project structure

```text
english_tamil_translator_app/
├── app.py
├── requirements.txt
└── README.md
```

## Important note about the uploaded model files

The supplied `custom_encoder_model.keras` and `custom_decoder_model.keras` files describe an LSTM encoder-decoder with a vocabulary size of 2,000. A compatible tokenizer/vocabulary file is not included in the supplied files, so those two Keras models cannot reliably tokenize and decode text on their own.

The supplied `m2m100_tamil_translator.zip` archive is incomplete: its `model.safetensors` entry declares a much larger model file than the archive contains. Therefore this app uses the official `facebook/m2m100_418M` checkpoint from Hugging Face instead of silently loading incompatible or incomplete weights.

The first run downloads the model from Hugging Face. The download is large (around 1.8 GB), so make sure the machine has a stable internet connection and enough disk space. Later runs use the local Hugging Face cache.

## Run locally

Use Python 3.10, 3.11, or 3.12.

### 1. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the app

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md`.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/).
4. Connect your GitHub account and select the repository.
5. Set the main file path to `app.py`.
6. Deploy.

**Deployment note:** The model download is large. Deployment may take time and may run into memory, disk, or build limits on free hosting. For reliable hosting, use a machine with sufficient RAM and storage.

## Model details

- Model: `facebook/m2m100_418M`
- Library: Hugging Face Transformers
- Source language code: `en`
- Target language code: `ta`
- Translation generation: beam search

## Disclaimer

Machine translation can make mistakes, especially with names, idioms, regional expressions, and context-dependent phrases. Review important translations before using them in formal or official settings.
