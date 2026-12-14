# Renal Tumor Subtype Classification

A university research project comparing six histopathology classification architectures through a React interface and Python inference services. The models combine ResNet18 with multiple-instance learning, Macenko normalization, KAN and Vision Mamba.

**Python · PyTorch · FastAPI · React · Vite · pandas · scikit-learn · Matplotlib**

This is a research demonstration. Model outputs and saved experiment reports are for educational analysis rather than clinical diagnosis.

## Start with a CPU model

Use Python 3.12, Node.js 24 and Git. Linux/WSL 2 is recommended. From the repository root:

```bash
git clone https://github.com/imaddaya/renal-tumor-subtype-classification.git
cd renal-tumor-subtype-classification
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r backend_venv/requirements-inference.txt
python -m uvicorn backend_venv.app:app --host 127.0.0.1 --port 8001
```

PowerShell activation: `.\.venv-cpu\Scripts\Activate.ps1`. In another terminal:

```bash
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

PowerShell: `Copy-Item .env.example .env.local`. Open **http://localhost:5173**. The inference backend loads model checkpoints from `Models/`; use the [environment and checkpoint guide](docs/RUNNING.md) for exact paths and the separate CUDA/Macenko setup.

## Use the interface

The animated screen tour shows the actual frontend's workspace and model controls. It demonstrates navigation before inference.

![Research workspace and model selection screen tour](docs/screenshots/walkthrough.gif)

### 1. Select a model and label

Start with **ResNet18** or another CPU-supported model. Select the known correct label for your research sample. Add a note to distinguish the experiment.

![Research input panel and patch preview workspace](docs/screenshots/01-workspace.png)

### 2. Upload one sample's patches

Use **Choose Files** to select 70–500 patches from one whole-slide image/sample. The preview shows selected patches. The backend filters very white patches and deterministically selects 70 usable patches for inference.

![Model and known-label controls](docs/screenshots/02-model-selection.png)

### 3. Run and compare

With the matching checkpoint and backend ready, click **Run inference**. Inspect probabilities and, for supported models, patch importance. Click **Save result** to add the result to the comparison table.

### 4. Review saved research reports

Each model's `results/visuals/` directory includes classification tables, confusion matrices and training plots. These are saved experiment outputs, separate from the frontend navigation captures above.

![Saved ResNet18 classification report](Models/ResNet18/results/visuals/ResNet18_classification_report_table.png)

## Model families

| Model | Main idea |
| --- | --- |
| ResNet18 | CNN baseline |
| ResNet18 + MIL | Attention across a bag of patches |
| ResNet18 + MIL + Macenko | Stain normalization before patch aggregation |
| ResNet18 + MIL + KAN | KAN-based classification head |
| ResNet18 + Vision Mamba | State-space sequence modelling of patches |
| ResNet18 + Vision Mamba + KAN | State-space representation with a KAN head |

## Verify and explore

In the CPU environment:

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
cd frontend
npm run lint
npm run build
```

The software checks cover configuration and API behaviour. The [research guide](docs/RUNNING.md) covers dataset access, patch preparation, training, checkpoint locations, CUDA installation and evaluation.
