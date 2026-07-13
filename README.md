# Exoplanet Transit Detection & Classification System

Welcome to the **Exoplanet Transit Detection System**. This repository implements an end-to-end scientific pipeline designed to acquire, detrend, and detect exoplanet transit signals from space telescope light curves (TESS / Kepler), classify candidates into a false-positive taxonomy, fit physical transit models using Bayesian MCMC, and produce publication-ready diagnostic visualizations.

The core implementation, source code, config parameters, and scripts are housed within the [Project2_v2](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2) directory.

---

## 📁 Repository Structure

* **[.gitignore](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/.gitignore)**: Workspace-level git ignore rules for Python, virtual environments, large data catalogs, and models.
* **[Project2_v2/](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2)**: The main project directory:
  * **[Project2_v2/src/](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src)**: Implementation of the 8 pipeline stages.
  * **[Project2_v2/scripts/](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/scripts)**: Datasets generation and model training scripts.
  * **[Project2_v2/config.yaml](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/config.yaml)**: Central configuration parameters, thresholds, and paths.
  * **[Project2_v2/requirements.txt](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/requirements.txt)**: Python package dependencies.
  * **[Project2_v2/run_pipeline.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/run_pipeline.py)**: The primary CLI entry point.
  * **[Project2_v2/README.md](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/README.md)**: Exhaustive project documentation, architectural tradeoffs, environment setups, and detailed analysis.

---

## 🚀 Quick Start Guide

To run the exoplanet transit pipeline, open your terminal and navigate to the project directory:

```bash
cd Project2_v2
```

### 1. Set Up the Environment
Create a Python virtual environment and install the required scientific dependencies:
```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
*(See the "Environment notes" in the [inner README](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/README.md#environment-notes-read-before-pip-install) for dependency tips regarding `triceratops` and `setuptools`).*

### 2. Run Pipeline with Synthetic Data (Offline/No Internet)
Run the end-to-end pipeline using simulated data:
```bash
python run_pipeline.py --synthetic PLANET_CANDIDATE
```
This runs the light curve generation, detrending, TLS detection, feature extraction, RF classification, MCMC fitting, statistical validation fallback, and generates a diagnostic plot at `outputs/`.

### 3. Run Pipeline on a Real Space Telescope Target (MAST)
Query real light curves from Kepler/TESS (requires internet access):
```bash
python run_pipeline.py --target "TIC 261136679" --mission TESS --validate
```

---

## 🛠️ The 8-Stage Architecture

The pipeline divides exoplanet search and validation into 8 modular stages:

| Stage | Module | Description |
| :--- | :--- | :--- |
| **1. Data Acquisition** | [data_acquisition.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/data_acquisition.py) | Downloads Kepler/TESS flux arrays using `lightkurve`. |
| **2. Detrending** | [detrending.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/detrending.py) | Removes stellar variability via `wotan` (biweight filter). |
| **3. Detection** | [detection.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/detection.py) | Finds periodic transits via Transit Least Squares (TLS). |
| **4. Feature Extraction** | [feature_extraction.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/feature_extraction.py) | Generates ~24 diagnostic features (odd-even, centroid shift, etc.). |
| **5. Classification** | [classification.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/classification.py) | Categorizes candidates into a 6-class Random Forest model. |
| **6. Bayesian MCMC Fit** | [bayesian_fit.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/bayesian_fit.py) | Estimates transit physical properties using `batman` + `emcee`. |
| **7. Validation** | [validation.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/validation.py) | Calculates False Positive Probabilities with `triceratops`. |
| **8. Visualization** | [visualize.py](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/src/visualize.py) | Exports a complete multi-panel report plot to the `outputs/` folder. |

---

For in-depth architectural details, explanations of our ML/modeling decisions (e.g. why Random Forest over a CNN, or `batman`+`emcee` over `starry`), and advanced settings, please read the inner **[Project2_v2/README.md](file:///C:/Users/Lenovo/Desktop/Exoplanet_Transit_detection/Project2_v2/README.md)**.
