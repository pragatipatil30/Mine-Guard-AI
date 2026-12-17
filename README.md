# MineGuard AI

**A research prototype for exploring Ground Penetrating Radar (GPR) signals.**

MineGuard AI presents selected GPR profiles in a browser dashboard. The current demo focuses on one canister-in-sand scenario measured at three antenna heights. It provides signal visualizations and simple statistical summaries to support research and discussion; it does not classify targets or make operational detection decisions.

## Problem and prototype scope

GPR sends electromagnetic pulses into the ground and records returning signals. Soil, antenna position, buried objects, and other scene features can all affect the return. This project makes selected research profiles easier to inspect by displaying their amplitudes across distance and two-way travel time.

The hosted dashboard focuses on three canister-in-sand profiles recorded at different antenna heights. Its primary baseline uses statistical signal features to rank unusual traces. V2 also provides separate experimental PCA and Isolation Forest novelty-ranking analyses. These methods are research comparisons, not trained or validated landmine-detection models. The project does not implement five-category classification or a validated mine detector.

## How this prototype uses GPR data

Each profile is a REFLEXW `.DAT` amplitude file paired with a `.PAR` metadata file. The backend's `gpr_reader.py` reads the profile header and trace records. NumPy then:

1. Calculates the mean signal at each time sample across traces and subtracts it from every trace (background removal).
2. Scales the background-removed matrix by its maximum absolute amplitude for the processed radargram.
3. Calculates per-trace RMS (root mean square), a summary of signal energy across the recorded time window.

The API returns the original and processed matrices for display. To keep JSON responses smaller, it decimates the matrices along the time axis for display only. Matrix dimensions and RMS calculations still refer to the full decoded data. The frontend renders heatmaps and RMS curves in browser canvases.

## Technology stack

- **Python** â€” backend language and GPR file reader.
- **Flask** â€” REST API.
- **Flask-Cors** â€” permits the Vite development frontend to call the API from a separate local origin.
- **NumPy** â€” matrix processing and RMS calculations.
- **React** â€” interactive dashboard UI.
- **Vite** â€” frontend development server and production build.

The Flask API requirements are listed in [`backend/requirements.txt`](backend/requirements.txt). The frontend dependencies and scripts are in [`frontend/package.json`](frontend/package.json). The API uses the existing GPR reader; it does not require a third-party REFLEXW parser.

## Architecture and data flow

```text
REFLEXW .DAT + .PAR files (local, separately obtained)
                    |
                    v
        Flask API: backend/app.py
                    |
       gpr_reader.py decodes profiles
                    |
 NumPy background removal, normalization, RMS
                    |
       JSON response (display matrices + axes)
                    |
                    v
 React dashboard: frontend/src/App.jsx
       heatmaps, RMS chart, profile controls
```

The API resolves profile files from:

```text
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/
```

## Current dashboard features

- Select the canister profile recorded with the antenna at **0 cm**, **7 cm**, or **16 cm**.
- View original and background-removed, normalized radargrams using the distance and time axes returned by the API.
- View original and background-removed per-trace RMS curves.
- Inspect trace count, full stored sample count, profile distance, time window, and processing details.
- See the **0.92â€“1.08 m** experimental signal-anomaly region marked as a research observation.
- See loading, backend connection, and API error states.
- Read an explicit research-prototype disclaimer in the interface.

The anomaly region is a selected interval for comparison. Its highlighting does not confirm an object or represent a detection result.

## What's New in V2

MineGuard AI V2 builds on the original GPR research dashboard with improvements to experimental analysis, research transparency, and usability.

- **Three-method comparison:** compares the robust statistical baseline, PCA-based novelty ranking, and Isolation Forest experimental ranking.
- **Pairwise method comparisons:** includes comparisons between the baseline and PCA, Isolation Forest and baseline, and Isolation Forest and PCA.
- **Spatially blocked evaluation:** the Isolation Forest experiment uses contiguous held-out trace blocks and a two-trace buffer to reduce leakage from neighbouring traces.
- **Seed-sensitivity analysis:** evaluates the Isolation Forest experiment across multiple random seeds to examine ranking stability.
- **Improved dashboard explanations:** adds clearer method descriptions, dataset context, processing details, and responsive comparison panels.

The Isolation Forest results are served from saved experiment reports. They are not evidence of validated landmine detection. All scores and rankings are experimental and must be interpreted within the limitations described below.

## Dataset and attribution

The project uses the Stadler et al. research dataset, which contains measured and simulated GPR data. The full downloaded archive and the rest of the extracted dataset are not part of this deployment. The hosted three-profile dashboard requires only the six canister profile files listed below, kept at the dataset's original paths.

The Zenodo record lists the data under the [Creative Commons Attribution 4.0 International (CC BY 4.0) license](https://creativecommons.org/licenses/by/4.0/). When redistributing the six-file subset, retain this attribution and cite the dataset and associated publication:

Dataset record:

> Stadler, S., Schennen, S., Igel, J. & Hiller, T. (2023). *Dataset for the Publication with the title: â€œRealistic Simulation of GPR for Landmine and IED Detection Including Antenna Models, Soil Dispersion and Heterogeneityâ€ by Stadler et al.* Zenodo. [https://doi.org/10.5281/zenodo.8276600](https://doi.org/10.5281/zenodo.8276600)

Associated publication:

> Stadler, S., Schennen, S., Hiller, T. & Igel, J. (2023). Realistic simulation of GPR for landmine and IED detection including antenna models, soil dispersion and heterogeneity. *Near Surface Geophysics*. [https://doi.org/10.1002/nsg.12282](https://doi.org/10.1002/nsg.12282)

Commit these six files for the current hosted API; keep the rest of the dataset excluded:

```text
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.DAT
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.PAR
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.DAT
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.PAR
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.DAT
dataset/Stadler_et_al_publication_data/Radargram_data/canister_sand/ROHDATA/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.PAR
```

The root `.gitignore` excludes `dataset/`, so these six files must be explicitly force-added when preparing the deployment commit. The remaining dataset files are not needed by the current three-profile API.

## Local setup (Windows PowerShell)

Requirements: Python 3, Node.js with npm, and the dataset files in the location above.

### 1. Install backend dependencies

From the project root:

```powershell
cd C:\Users\Pragati\OneDrive\Desktop\MiniGuard
py -m venv backend\venv
backend\venv\Scripts\python.exe -m pip install --upgrade pip
backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

If the virtual environment already exists, skip the `py -m venv` line.

### 2. Start Flask

In the same PowerShell window, from the project root:

```powershell
backend\venv\Scripts\python.exe backend\app.py
```

The API listens at `http://127.0.0.1:5000`. Keep this window open while using the dashboard.

### 3. Install and start the frontend

Open a second PowerShell window:

```powershell
cd C:\Users\Pragati\OneDrive\Desktop\MiniGuard\frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). The frontend currently uses the backend URL `http://127.0.0.1:5000` directly.

### 4. Verify the endpoints or build

In another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/health
Invoke-RestMethod http://127.0.0.1:5000/api/profiles
Invoke-RestMethod 'http://127.0.0.1:5000/api/analyze?profile=0'
```

Frontend checks, from the `frontend` folder:

```powershell
npm run build
npm run lint
```

## API endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Original simple backend status message. |
| `GET /api/health` | Returns API service status. |
| `GET /api/profiles` | Lists the supported 0 cm, 7 cm, and 16 cm canister profiles and their file identifiers. |
| `GET /api/analyze?profile=0` | Decodes one profile and returns metadata, display axes, original and processed amplitude matrices, per-trace RMS values, and the experimental anomaly-region summary. Use `profile=7` or `profile=16` for the other antenna heights. |
| `GET /api/anomaly?profile=0&components=2` | Returns experimental signal-feature rankings and PCA-based novelty analysis for a supported profile. |
| `GET /api/experiment/isolation-forest?profile=<encoded-profile-id>` | Returns saved Isolation Forest experiment results for a supported experimental profile. The full profile identifier must be supplied in the query parameter. |

The analysis response includes full decoded dimensions. Radargram matrix values are time-decimated for visualization, with the corresponding time axis and sample indices returned. RMS values are calculated from all stored samples. Missing or unsupported profiles return an HTTP error response.

## Limitations and responsible interpretation

- This is an experimental research visualization and signal-summary prototype.
- The highlighted interval is an **experimental signal anomaly**, not a confirmed mine, canister, or other buried-object detection.
- The primary dashboard baseline is a statistical signal-feature method, not a trained classifier.
- PCA and Isolation Forest are included as experimental novelty-ranking methods for research comparison; they do not establish mine-detection accuracy or object identity.
- No five-category classifier or validated mine detector is implemented.
- The display does not establish an object's identity, exact position, depth, or safety status.
- It is not an operational demining system and must not be used to make field-safety decisions.
- Results depend on the selected dataset, its acquisition conditions, the reader assumptions, and the chosen processing steps.

## Project screenshots

Add screenshots of the running dashboard here. These placeholders can be replaced with captured images when available.

| Dashboard overview | Original and processed radargrams |
| --- | --- |
| `docs/screenshots/dashboard-overview.png` | `docs/screenshots/radargram-comparison.png` |

<!-- Example after adding screenshot files:
![MineGuard dashboard overview](docs/screenshots/dashboard-overview.png)
![Original and processed radargrams](docs/screenshots/radargram-comparison.png)
-->
