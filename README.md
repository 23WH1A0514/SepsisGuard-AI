# SepsisGuard AI

Early Sepsis Risk Assessment for ICU Patients Using Attention Based Transformer

**Academic prototype for synthetic data only.** No real patient information. No diagnostic use, treatment guidance or clinical validation. This project classifies synthetic ICU summaries. The title describes the research goal. Genuine early forecasting is unavailable.

### Public demo

Community Cloud runs app.py on Python 3.12 with CPU dependencies from requirements.txt. Hosted prediction history is private to the current session and is lost on refresh or disconnect. Use fictional data only. The Windows launcher opts into persistent local history.

### Quick start for teammates

Use a Windows x64 laptop, [Git for Windows](https://git-scm.com/download/win) and [64-bit Python 3.12](https://www.python.org/downloads/windows/) with the Python launcher and pip. A GPU, cloud account and database server are unnecessary. Allow several GB of free space and internet access for the first install. Use a short writable local path outside synced folders where possible.

Open PowerShell in your preferred parent directory and run each line after the preceding one succeeds.

```powershell
git --version
py -3.12 --version
git clone https://github.com/23WH1A0514/SepsisGuard-AI.git
cd SepsisGuard-AI
.\setup.bat
.\test_app.bat
.\run_app.bat
```

Setup creates a local .venv, installs pinned wheels, checks dependencies, loads both saved Transformers and creates history.sqlite3. No training or separate dataset download is required. The tests check the held-out predictions, input validation, SHAP sums, history and all ten pages. Look for ALL CHECKS PASSED, then press a key to exit the test window.

In VS Code open the cloned folder and choose .venv\\Scripts\\python.exe under Python: Select Interpreter. The scripts can also be launched from Explorer.

### Run locally on Windows

1. Open the Sepsis_Risk_Assessment folder. Double-click **run_app.bat**. Leave the terminal open. Open http://127.0.0.1:8501 if the browser does not open automatically.
2. To launch manually from PowerShell in this folder, run the command below. No environment activation is necessary.
3. Stop the server with Ctrl+C in its terminal. Use only one server on port 8501 at a time.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

### Reproduce the environment

The tested Windows environment uses Python 3.12.10 and CPU PyTorch. For a manual installation in a fresh checkout use the following commands. Original aggregate metrics live in models/baseline.json. No local log is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r verified_versions.txt
.\.venv\Scripts\python.exe -m pip check
```

### Collaboration and troubleshooting

- To update a clean checkout, stop the app, run `git pull --ff-only`, then rerun setup and tests. For changes use `git switch -c feature/my-change`, review `git status` and `git diff --cached`, and submit a pull request. Review any retrained artifacts separately.
- If Python is missing, install Python 3.12 x64 with the launcher and reopen PowerShell. If an existing .venv uses another version, rename it with the app stopped and rerun setup. Never copy a teammate's virtual environment.
- On an interrupted download, check your connection and rerun setup. If the port is in use by another Streamlit project, stop that project or use the manual launch command with port 8502. Open the matching local address. If a model is missing, restore the tracked file from a trusted checkout.
- Local databases, logs, uploaded files and environments are outside the shared application. Never commit credentials, personal details, real patient inputs or generated reports. The included synthetic dataset and both trained checkpoints were authorized for public distribution by the project owner. No third-party clinical dataset is included.

### Demonstration

- Explore class balance, missing cells and distributions on Overview. In Patient records search for 37464 (high) or 65291 (low) using Snapshot at its default cutoff. Select Assess selected record. Training examples are available for demonstration, so use the test results for evaluation.
- New patient prediction accepts fictional values in the same units as the supplied CSV. Use the placeholder ranges as input limits for this synthetic dataset only. The seven core values are mandatory. Leave unknown lab values blank. Use the CSV example for exact headers. Original schema extras are discarded. Choose one uploaded row to assess. Uploads do not modify the dataset.
- Switch Snapshot or Restricted in the sidebar. Enable Override threshold to change classification without retraining. High means score at least the cutoff. Model scores are not calibrated probabilities. The downloadable HTML report can be printed from a browser.
- Choose Save to history for an explicit local SQLite entry. The history page exports CSV including evaluated inputs. No user accounts or encryption. The database and exports in this OneDrive folder may sync. Never enter or upload identifiable information.
- SHAP uses a permutation estimate on the score with 16 training background records and 12 forward/reverse permutation cycles. Background mean plus signed contributions reconstructs the displayed score. Correlated fields can make importance unstable. These explanations do not establish causes.
- Model performance uses fixed validation cutoffs. Export the comparison as CSV or all curves and training results as JSON. Early detection research compares both models on the same record.

### Dataset and leakage audit

sepsis_icu_synthetic.csv has 5,000 unique subjects, 77 fields, 750 positive labels and 7,350 empty cells. It is synthetic. The MIMIC reference in the presentation does not establish MIMIC provenance. column_audit.csv describes the original script's inputs. The revised allowlist is in guard.py.

The restricted experiment uses age and mean heart rate, systolic and diastolic pressure, temperature, oxygen saturation and respiratory rate. Snapshot adds WBC, lactate, creatinine, platelets, bilirubin, glucose, arterial pH, sodium and potassium. No identifiers, labels, stay length, readmission, treatments, administrative fields, composite scores or full-stay extrema enter the models. The source includes questionable summaries such as saturation maxima above 100 and constant mechanical ventilation. Selected fields are range-checked, without inventing clinical corrections. Ranges are dataset compatibility checks, not normal ranges.

Measurement windows and the label-generation rule are unknown. Lactate alone reaches about 0.998 training ROC-AUC. Strong synthetic shortcuts and residual target or timing leakage are possible. There are no dated observations or onset times. Taking a fraction of columns or patients cannot recover a timeline. A future study needs chronological measurements, a defined prediction cutoff, later onset labels and independent evaluation. Using eventual stay length would introduce future knowledge.

### Training and evaluation

Stop the app before retraining. The first command replaces derived model files only. Skip it to use the supplied weights. The second command verifies saved predictions, preprocessing, SHAP, records and Streamlit pages.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe test_guard.py
```

Seed 42 stratifies 3,250 training, 750 validation and 1,000 test records. One row per subject. The test IDs match the original 80/20 split. Training medians and standardization parameters are stored with the weights. Each scalar gets a learned feature identity plus a value embedding. A learned summary token feeds the binary head. AdamW uses learning rate 0.002 and batches of 128. Positive-weighted binary cross entropy counters imbalance. Two candidates use width/heads/layers/dropout of 16/2/1/0.10 and 24/4/2/0.15. The lowest validation loss selects a checkpoint with patience four and a 24-epoch limit. Validation F1 selects the cutoff. Test metrics use the reloaded models. CPU versions can produce small differences.

| Original verification and saved runs | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 96.40% | 82.02% | 97.33% | 89.02% | 96.24% | 0.9931 | unavailable |
| Snapshot | 99.70% | 100% | 98% | 98.99% | 100% | 0.999953 | 0.999738 |
| Restricted | 98% | 95.14% | 91.33% | 93.20% | 99.18% | 0.994980 | 0.979876 |

The original script fitted preprocessing on the entire dataset. Its saved log has no per-test scores for a PR curve. Different features, training sizes and cutoffs prevent attributing the difference to architecture alone. Current results and both trials are in models/results.json. The stored baseline and repeated use of the same test cohort limit independent evidence.

### Project files

app.py contains the ten views. guard.py defines input validation, models, inference and explanations. records.py handles CSV, reports, history and the baseline summary. train.py writes models/Snapshot.pt, models/Restricted.pt, models/splits.csv and models/results.json. test_guard.py exercises the project locally. The original Python script is preserved for reference. Do not run the original CSV auto-discovery script to launch the dashboard.
