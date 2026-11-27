# Potato Disease Classification

**An end-to-end deep-learning app that spots potato leaf disease from a photo — from training to a web app and a cloud API.**

Upload a leaf photo and get back **Early Blight**, **Late Blight** or **Healthy**, with a confidence score. Early detection helps farmers treat crops before a whole field is lost.

## Results

| Model | Test accuracy |
|---|---|
| **CNN (TensorFlow / Keras)** | **98.4 %** |
| TF-Lite (for mobile / serverless) | 97.4 % |
| Quantization-aware TF-Lite (smaller, faster) | 96.5 % |

## Architecture

```mermaid
flowchart LR
    U[React web app<br/>drag-and-drop photo] -->|image| API[FastAPI<br/>/predict]
    API --> M[Keras CNN<br/>or TF Serving]
    M -->|class + confidence| U
    P[Mobile / any client] -->|image| G[Google Cloud Function]
    G --> T[TF-Lite model<br/>from Cloud Storage]
```

- **Model:** CNN on 256×256 leaf images — resize + rescale and data-augmentation layers built into the model, Conv2D / MaxPool blocks, softmax over 3 classes; trained 50 epochs, batch size 32
- **Serving:** FastAPI endpoint (`api/main.py`) or TensorFlow Serving with model versions (`api/main-tf-serving.py`, `models.config.example`)
- **Cloud:** Google Cloud Function that loads a TF-Lite model from Cloud Storage (`gcp/main.py`)
- **Frontend:** React + Material-UI drag-and-drop app (`frontend/`)
- **Data:** PlantVillage potato leaf images

## Project layout

| Folder | What it is |
|---|---|
| `training/` | Training notebooks: CNN, TF-Lite conversion, quantization-aware training |
| `api/` | FastAPI server (direct model or TF Serving) |
| `frontend/` | React web app |
| `gcp/` | Google Cloud Function for serverless predictions |
| `models/`, `tf-lite-models/` | Saved model versions |

## Run it locally

```bash
# 1. API
cd api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend
npm install
npm start          # opens http://localhost:3000
```

---
Built by [Dhanush Manoharan](https://github.com/1303d) · [Portfolio](https://portfolio-1303ds-projects.vercel.app/)
