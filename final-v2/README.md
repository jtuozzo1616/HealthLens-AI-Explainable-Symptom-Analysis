# HealthLens AI 2.0 | ITAI 2372 Final Showcase

**José Miguel Tuozzo Izaguirre · Houston Community College · Fall 2026**

HealthLens is an explainable bilingual NLP classroom prototype for categorizing fictional symptom narratives. It compares TF-IDF cosine retrieval, logistic regression and multinomial naive Bayes. It is NOT clinical software, a symptom checker, a diagnostic tool, a triage system or a treatment recommendation service. Use fictional scenarios only; no personal health data. A missed warning never means safety.

## Features
- English and Spanish input, seven topic labels, three selectable models, a bilingual Gradio interface.
- Literal warning phrase gate before classification; negated or quoted warnings may trigger intentionally. Incomplete coverage; no clinical claims.
- Abstention on empty, oversized, no-symptom, low-similarity and common-word-only inputs. This heuristic cannot detect all out-of-domain text.
- Nearest same-topic synthetic example, matching TF-IDF terms, cosine similarity (not probability), and model agreement. Example-based explanations are not causal feature attribution for LR/NB.
- Interactive evaluation table and confusion matrix selector, with separate English and Spanish accuracy.

## Setup (Python 3.12 or 3.13)
From this folder (final-v2 on GitHub):
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:7860. No API key, database, model download or external inference service needed. The application does not intentionally store submitted text; infrastructure may log requests.

## Reproduce evaluation
```bash
pip install -r requirements-dev.txt
python -m pytest -q
python evaluate.py
```
The TSV has language, topic, pipe-separated training examples, and pipe-separated holdout examples. TF-IDF is fitted ONLY on 112 training sentences. A fixed 56-case holdout has four sentences per topic/language. Examples are synthetic and AI-assisted, with no patient records, external validation, independent annotation or representative demographics. Similar phrasing across splits can inflate performance; exact normalized duplicates are checked. Hyperparameters and gate are illustrative, not calibrated. The holdout is a classroom comparison, not a clinical test. Do not interpret results as medical sensitivity/specificity.

| Model | Raw accuracy | Macro F1 | Coverage | End-to-end accuracy | EN raw | ES raw |
|---|---:|---:|---:|---:|---:|---:|
| Cosine retrieval | 92.86% | 92.81% | 98.21% | 92.86% | 89.29% | 96.43% |
| Logistic regression | 96.43% | 96.41% | 98.21% | 94.64% | 92.86% | 100.00% |
| Multinomial NB | 98.21% | 98.21% | 98.21% | 96.43% | 96.43% | 100.00% |

Raw accuracy and macro F1 score forced seven-topic model predictions. Coverage is fraction of held-out cases receiving a topic; end-to-end accuracy counts abstentions as incorrect. Default cosine retrieval is retained for interpretability, not chosen using holdout performance. 54 automated tests passed locally; five live HTTP inference calls and one plot call also passed (Python 3.13.5, scikit-learn 1.8.0, Gradio 6.5.1). Browser navigation was blocked in the test environment; no browser screenshot or full browser interaction is claimed.

## Architecture
Fictional text → normalization → warning gate → no-symptom check → TF-IDF → nearest-neighbor similarity and vocabulary gate → selected model → example-based explanation. Evaluation is separate from the user inference path. Models train on startup. Dependencies: Python, scikit-learn, NumPy, pandas, matplotlib, Gradio, pytest.

## Online deployment (not yet live)
Use Render: connect this GitHub repository, choose branch final-v2, set Root Directory to final-v2, Python runtime, build command `pip install -r requirements.txt`, start command `python app.py`, environment HOST=0.0.0.0 and PYTHON_VERSION=3.12.12. Render provides PORT. The local default is 127.0.0.1. A render.yaml template is provided for a standalone copy of this folder. Verify the public URL and disclaimer after deployment; use fictional examples only. No public endpoint has been provisioned or verified. The project can be demonstrated locally.

## Reflection and future work
The multilingual corpus and separate test split illustrate practical AI engineering. The warning gate is deterministic, incomplete and deliberately conservative; a negated phrase can produce a false positive. Out-of-domain text can still be mislabeled. No patient-facing deployment should occur without independent clinical validation, privacy/security review, clinician oversight and applicable regulatory assessment. Future educational work: independently authored evaluation, typo and paraphrase stress cases, better OOD detection, calibrated abstention and model-specific explanations.

## Credits and references
AI-assisted coding, data creation, evaluation and documentation; student should personally review, execute and explain the work. Prior Module 03 HealthLens code remains in the original repository. Background: [Riboli-Sasco et al. (2023)](https://doi.org/10.2196/43803), [MedlinePlus medical emergencies](https://medlineplus.gov/ency/article/001927.htm), [WHO AI ethics guidance](https://www.who.int/news/item/18-01-2024-who-releases-ai-ethics-and-governance-guidance-for-large-multi-modal-models). These are not training data.
