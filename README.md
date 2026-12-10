# Hinglish Fintech Aspect-Based Sentiment Analysis (ABSA) & Drift Monitor

An end-to-end NLP & interactive analytics application for understanding what Indian users say about fintech/UPI apps (PhonePe, Paytm, Google Pay, CRED, MobiKwik, Freecharge) in Hinglish and English, tracking aspect-level sentiment over time, detecting concept drift, flagging unfamiliar complaint types, and explaining predictions at the word level.

## Project Structure

- `app.py` — Interactive **Streamlit + Plotly** dashboard (6 tabs: Overview & Apps, Trends Over Time, Live Analyzer & Explainability, Model Benchmarks, Concept Drift & Mitigation, Novelty & Spelling Robustness).
- `src/config.py` — 8-aspect fintech taxonomy, sentiment labels, and file paths.
- `src/preprocessing.py` — Hinglish spelling normalizer (`accha`/`acha`/`achha` -> `accha`), emoji-to-token mapper, PII scrubber, and adversarial spelling perturbation generator.
- `src/lexicon_absa.py` — Fast, interpretable Hinglish + English ABSA engine (offline fallback & silver-label bootstrapper).
- `src/llm_labeler.py` — Google Gemini API structured ABSA labeler with automatic fallback and Cohen's kappa calculation.
- `src/models.py` — TF-IDF + LogisticRegression multi-label aspect extractor & aspect-conditioned sentiment classifier with bootstrap 95% CIs and word-level coefficient explanations.
- `src/drift_novelty.py` — Chronological concept drift evaluation, mitigation strategies (Static vs. Periodic Retraining vs. Recent-Data Augmentation), and held-out novelty detection.
- `src/train_transformers_lora.py` — GPU/Colab-ready training script for **mBERT**, **XLM-R**, **MuRIL**, and **LoRA** distilled student models.
- `scripts/run_pipeline.py` — End-to-end local pipeline runner.

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the data processing, model training, drift & novelty pipeline:**
   ```bash
   python scripts/run_pipeline.py
   ```
   This processes `cleaned_reviews.csv` into `data/processed_reviews.csv` and `data/labeled_reviews.csv`, trains `artifacts/models/tfidf_svm_absa.joblib`, and saves benchmark metrics in `artifacts/results/`.

3. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

4. **(Optional) Enable Google Gemini LLM comparison:**
   Set `GEMINI_API_KEY` in your environment or paste it in the dashboard sidebar.

5. **(Optional, GPU/Colab) Train mBERT / XLM-R / MuRIL / LoRA:**
   ```bash
   pip install -r requirements-gpu.txt
   python -m src.train_transformers_lora --model muril --data data/labeled_reviews.csv --use_lora
   ```
