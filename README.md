# SmartTriage

SmartTriage helps a support agent route an English financial complaint to one of nine product teams. Paste a narrative to compare the two leading products, inspect the phrases behind the suggestion and review possible urgency and sentiment signals.

[Docker quick start](#docker-quick-start) · [Run locally](#run-locally) · [Verify the data](#verify-the-data) · [Explore the notebooks](#from-source-to-prediction) · [Reproduce training](#reproduce-training) · [Use the API](#local-api)

## Docker quick start

Start Docker Desktop in Linux container mode, or use Docker Engine with the Compose plugin. You only need Git and Docker on the host. Skip the large training archive when cloning for inference.

```bash
git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone https://github.com/Yassine-Ben-Terras/SmartTriage-NLP.git
cd SmartTriage-NLP
docker compose up --build -d --wait
```

If you already have the repository, run just the last command from its root. The initial build needs internet access. Open [SmartTriage](http://127.0.0.1:8080/) and choose **Disputed card charge**, then **Analyze complaint**. Check [service readiness](http://127.0.0.1:8080/health) for `ready` and nine products.

| Task | Command |
| --- | --- |
| Check container health | `docker compose ps` |
| Read startup logs | `docker compose logs --tail 50 smarttriage` |
| Stop and remove the container | `docker compose down` |
| Start again with the existing image | `docker compose up -d --wait` |

Compose binds the service to localhost. If port 8080 is busy, create a file named `.env` beside `compose.yaml` containing `SMARTTRIAGE_PORT=8081`, rerun the start command and open port 8081. The container uses Waitress on internal port 8766, a non-root user and a read-only filesystem with temporary space in `/tmp`. The trained bundle is part of the image. The CSV, notebooks and training dependencies stay outside it. Rebuild after changing the code or model.

![SmartTriage comparing two routes for a held-out complaint. The narrative is masked for privacy.](notebooks/04_application_validation/interface.png)

## Run locally

Use **Python 3.12**. The trained model and English language resources are in [bundle/](bundle/). You can run the app without downloading the training data. On Windows, double-click **Start-SmartTriage.cmd** or run the following commands in PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m flask --app app:create_app run --host 127.0.0.1 --port 8766
```

On Linux or macOS use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python` with `.venv/bin/python`. The first installation needs internet access. Open [the routing desk](http://127.0.0.1:8766/), choose **Disputed card charge** or enter a complaint, then select **Analyze complaint**. Press Ctrl+C in the server terminal to stop it.

The commands below use `python` from the activated environment. In PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

## Verify the data

The exact historical **Consumer Financial Protection Bureau (CFPB)** export is stored in [data/](data/) using Git LFS. The filename covers May 2021 through October 2022. The [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) provides source context. A newer export may contain different records.

| File | Role |
| --- | --- |
| `data/CCDB_Export_3_May_2021_through_October_2022.csv` | Original, unmodified export. 977,426 records and 708,907,289 bytes. |
| [splits.csv](data/splits.csv) | One row per selected complaint. The ID joins to `Complaint ID` in the original CSV. The predicted label is populated only for test records. |
| [label_mapping.csv](notebooks/02_text_representation/evidence/label_mapping.csv) | Maps numerical labels to the original product names. |
| [checksums.json](data/checksums.json) | SHA-256 hashes of the archive, split manifest and deployed resources. |

After cloning, install Git LFS and run these commands in the repository root. If the CSV is a short text pointer, use a Git clone with LFS or place the exact original file in `data/`.

```bash
git lfs install
git lfs pull
python tools/verify_data.py
python tools/verify_data.py --full
```

The first check needs only Python. It verifies the hashes, scans the CSV and checks the selected IDs, product labels and presence of text. The full check uses the app environment to clean and tokenize every held-out narrative, compute its TF-IDF representation and replay the classifier. It compares each output to the saved prediction and measures correctness against the original CFPB product.

Expected result: **15,000 predictions reproduced, 12,777 correct (85.18%)**. The replay verifies the released model on the original data. Rebuilding its training inputs is a separate procedure below.

## From source to prediction

| Stage | What happens | Evidence |
| --- | --- | --- |
| [1. Corpus preparation](notebooks/01_corpus_preparation/prepare_complaint_corpus.ipynb) | Read the original CSV, screen and deduplicate narratives, sample 100,000 complaints with seed 42 and produce cleaned and normalized views. | [Corpus audit](notebooks/01_corpus_preparation/evidence/corpus_summary.json) |
| [2. Text representation](notebooks/02_text_representation/compare_text_representations.ipynb) | Split by product into 70,000 training, 15,000 validation and 15,000 test rows. Compare word counts, TF-IDF, Word2Vec, GloVe and BERT-Tiny. | [Split counts](notebooks/02_text_representation/evidence/class_split_counts.csv) · [Feature sizes](notebooks/02_text_representation/evidence/feature_comparison.csv) |
| [3. Model evaluation](notebooks/03_model_evaluation/train_and_evaluate_classifiers.ipynb) | Compare eight trained configurations and a majority baseline. Choose by validation macro F1 and evaluate the winner on the held-out set. | [All validation scores](notebooks/03_model_evaluation/evidence/validation.csv) · [Test metrics](notebooks/03_model_evaluation/evidence/metrics.json) |
| [4. Application validation](notebooks/04_application_validation/validate_routing_application.ipynb) | Check the exported classifier, replay a real complaint, exercise Flask and inspect measured latency. | [Deployment audit](notebooks/04_application_validation/deployment_audit.json) · [Latency plot](notebooks/04_application_validation/latency.png) |

The [training code](notebooks/03_model_evaluation/) uses the narrative as input and the CFPB product as the target. The vocabulary and IDF are fitted on training records only. The [exporter](tools/export_weights.py) saves the vocabulary, class order, fitted IDF, coefficients, intercepts and upstream artifact hashes. The [runtime pipeline](pipeline.py) imports the same [cleaning function](notebooks/01_corpus_preparation/corpus.py), preserves negation, counts known unigrams and bigrams and applies L2 normalization before classification. It loads the fitted parameters at startup. An individual request never scans the full archive.

### Why this model?

The best TF-IDF logistic regression (C = 4, 30,000 features) scored **0.7463 validation macro F1**, just ahead of the linear SVM at 0.7448. The SVM had higher validation accuracy (85.13% versus 84.91%). Macro F1 gives each product equal weight, which matters because credit reporting accounts for 53.7% of validation complaints.

On the held-out set, macro F1 was **0.7560**. The model recovered only 85 of 207 payday, title or personal loan cases. Review ambiguous cases manually. Scores are uncalibrated. Sentiment and urgency use keyword matches and have no ground-truth labels in this evaluation.

![Test confusion matrix by true product, with each row expressed as percentages](notebooks/03_model_evaluation/evidence/confusion.png)

## Reproduce training

Work in a separate checkout to preserve the released model and reference hashes. Run the following commands from the project root in **three separate Python 3.12 virtual environments**. The corpus and feature stages use different NumPy versions. Each runner sets the notebook working directory automatically. The public notebooks have cleared outputs. Keep a copy of the original release for verification. The final notebook checks the audit against the active model. If you re-export the classifier, refresh the audit first. Running them regenerates the local outputs.

**Corpus environment**

```bash
python -m pip install -r notebooks/01_corpus_preparation/requirements.txt
python -m nltk.downloader stopwords wordnet
python notebooks/01_corpus_preparation/run_notebook.py
```

The first notebook verifies the archive fingerprint and writes `evidence/prepared_complaints.csv` inside its directory. The next stage checks that file against the generated corpus audit.

**Feature and training environment**

```bash
python -m pip install -r notebooks/02_text_representation/requirements.txt
python tools/fetch_embeddings.py
python notebooks/02_text_representation/run_notebook.py
python notebooks/03_model_evaluation/run_notebook.py
python tools/export_weights.py .
```

The download helper retrieves pretrained [GloVe vectors](https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-100) and a pinned [BERT-Tiny checkpoint](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f) into the ignored `.models` directory. These inputs are only needed for the full comparison. The export step replaces the fitted classifier and rebuilds its validation reference. Different library builds can change numerical results and serialized hashes.

**Application environment**

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pip install nbformat nbclient ipykernel
python notebooks/04_application_validation/run_notebook.py
```

To remeasure latency after a complete rebuild, start the rebuilt server on port 8766 and run `python tools/audit_deployment.py` in a second terminal before running the fourth notebook. Refresh the plot with `python tools/plot_latency.py` in the feature environment. The audit requires the locally regenerated matrices, prediction files and fitted model objects. It times 90 warm, sequential local HTTP requests, ten per product. The stored measurements describe one Windows machine and do not measure concurrent throughput.

## Local API

| Route | Response |
| --- | --- |
| `GET /` | Browser interface |
| `GET /health` | Readiness, model name and product count |
| `POST /predict` | Suggested product, model ID, score, alternative, term contributions, entities, cleaned text and review signals |
| `POST /feedback` | Send `text`, `predicted`, `model_id`, `correction` and optional boolean `save_vector`. An outdated prediction returns HTTP 409. |

Example request in PowerShell using your own text. Use port 8080 for Docker and 8766 for the local Python server.

```powershell
$text = Read-Host "Enter an English complaint"
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/predict -ContentType application/json -Body (@{text=$text} | ConvertTo-Json)
```

The API accepts a JSON string field named `text` up to 50,000 characters. HTTP 413 indicates a body over 256,000 bytes, 415 an unsupported media type and 422 malformed JSON, invalid text or no recognizable features.

The Flask development server is for local use. The response includes cleaned text. Avoid entering personal information or publishing raw request logs. The packaged English language model retains its [license](bundle/english/LICENSE) and [source acknowledgments](bundle/english/LICENSES_SOURCES).

## Explain and correct a route

Docker Compose keeps corrections in the named feedback volume when you stop or recreate the container. Do not use `docker compose down -v` unless you intend to remove the volume. Running directly with Python uses a separate local file.

**Why this route?** compares the suggested class with its closest alternative for this input. Each bar is the normalized TF-IDF value times the difference between the two coefficients. The displayed effects plus the omitted terms and intercept sum to the log probability ratio. Only the five strongest positive and two strongest negative terms are shown. The red urgency marker calls for review of a lexical match. Orange indicates negative wording.

Use **Mauvais routage** to select a different product and save a correction. The API rechecks the prediction against the submitted narrative. SQLite stores a hash of the model and cleaned text, the model ID, both product names, score and timestamp in `instance/feedback.sqlite3`. The same cleaned text and model share a single record. A later save replaces the previous correction. The original text is never written to the database. Only an explicit opt-in stores the sparse TF-IDF vector, which can reveal vocabulary and must be treated as sensitive. Saving again without consent clears the stored vector.

Feedback is local and unverified. Review labels and separate evaluation data before using consented vectors with the same vocabulary and IDF. The application does not retrain automatically. Keep this single-user demo on loopback.
