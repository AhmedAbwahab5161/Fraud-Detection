## 🚀 Step-by-Step Implementation

### 1. Exploratory Data Analysis (EDA)
* **Notebook:** `notebooks/eda-and-feature-engineering.ipynb`
  Conducted extensive analysis to understand class imbalance, check for missing values, analyze distribution of features, and discover statistical correlations associated with fraudulent behaviors.

### 2. Features Engineering & Feature Processing
To ensure production-grade reliability, the transformation steps were modularized into reusable scripts:
* `data_loader.py`: Handles data ingestion from raw sources securely.
* `features_engineering.py`: Encapsulates custom transformation on features.
* `create_fe_model.py`: Orchestrates the processing flow. It loads raw data, applies `features_engineering.py`, saves the separated processed training and testing sets, and serializes the state into a `feature_engineering.joblib` file to prevent data leakage during inference.

### 3. Experimentation, Tuning & Tracking
* **Notebook:** `notebooks/models_experments.ipynb`
* Evaluated multiple machine learning algorithms (e.g., XGBoost, LightGBM, Random Forest) within structured pipelines.
* Integrated **Optuna** for automated hyperparameter optimization to maximize ROC-AUC-Score given the highly imbalanced target.
* Utilized **MLflow** to track all experiment parameters, metrics, and models transparently.
* The risks of data leakage and its impact on inference were demonstrated. Performance decreased from 97% to 88%.

### 4. Production Training Pipeline
Once the optimal model structure and hyperparameters were locked:
* `create_pipeline.py`: Dynamically generates the complete end-to-end training pipeline.
* `train_model.py`: Pulls processed training configurations, trains the final estimator, evaluates against test sets, and exports the serialized production model.

### 5. Data & Model Versioning (DVC)
* Data files and large binary model models are **not** stored in Git.
* **DVC (Data Version Control)** tracks large datasets and model weights (`.joblib` artifacts), This guarantees full reproducibility of data states and models across environments.

### 6. Deployment & Interface
* **Backend (FastAPI):** Built a REST API inside `api_main.py` that exposes a `/predict` endpoint. It loads the saved pipeline, takes real-time transaction payloads, and returns fraud prediction.
* **Frontend (Streamlit):** Developed an simple user dashboard inside `streamlit_app.py`. Users can input transaction details (file) through a web UI, which sends requests to the FastAPI backend and visualizes predictions instantly.

---
## 🛠️ Tech Stack
* **Data Analysis:** Pandas, seaborn, matplotlib 
* **Machine Learning:** Scikit-Learn, LightGBM, XGBoost
* **Experiment Tracking & Tuning:** MLflow, Optuna
* **Version Control & Pipeline:** Git, DVC (Data Version Control)
* **Deployment:** FastAPI, Streamlit

## 📁 Repository Structure

```text
├── data/                # raw and proceed data 
├── logs/                # [Generated] Application execution logs
│   └── app.log         
├── outputs/             # [Generated] Saved model (.joblib)
├── research-notebooks/  # Jupyter notebooks for exploratory data analysis & model tryouts
├── src/                 # all python scripts 
├── pyproject.toml       # Fully dependency for production setup
├── dvc.yaml             # Multi-stage DVC pipeline 
└── .example.env         # Template for local environment variables
```

## 🚀 How to Run the Project
### 1. Prerequisites & Environment Setup
Clone the repository and set up a virtual environment:

```bash
git clone [https://github.com/your-username/fraud-detection-system.git](https://github.com/your-username/fraud-detection-system.git)
cd fraud-detection-system

# create virtual environment with dependencies
uv sync 

# Configure your environment variables
cp .example.env .env
```
### 2. Run the Application Instantly (No Retraining Required)
If you just want to launch the operational web interface and make predictions using the pre-trained model, run the following commands:
```bash
# 1. Pull the serialized model checkpoint and data version from DVC storage
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <YOUR_username>
dvc remote modify origin --local password <YOUR_token>
dvc pull

# 2. Start the FastAPI backend server
cd .\src
uvicorn api_main:app --reload
```
Leave that terminal window active. Open a new terminal window, activate your virtual environment, and run the frontend:
```bash
# Launch the Streamlit dashboard
cd .\src
streamlit run streamlit_app.py
```
The interactive interface will automatically open in your default web browser.  

### 3. Full Reproducible Pipeline (Re-train From Scratch)
```bash
# 1. Start the mlflow server , need to register model after train
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000 --workers 1
# 2. Reproducible use dvc
dvc repro
```
Access the local MLflow experiment dashboard at http://127.0.0.1:5000 to show parameters and performance metrics
