# Project Flow

```
┌─────────────────────────────────────────────────────────────┐
│          CREDIT DEFAULT — FULL PROJECT FLOW                  │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  SETUP                                                       │
│  ─────                                                       │
│  ├── Git init + push to GitHub                               │
│  ├── Download dataset from UCI (30k x 25)                   │
│  ├── split_data.py → train/val/test (60/20/20)              │
│  ├── Identify target = "default payment next month"         │
│  ├── Generate training.ipynb                                 │
│  ├── Install seaborn / setup dependencies                    │
│  ├── MLflow config (~/.mlflow/config)                        │
│  └── Graphify init → graphify-out/ (40 nodes, 58 edges)     │
│                                                              │
│  NOTEBOOK (training.ipynb)                                    │
│  ────────                                                     │
│  ├── Cell 1: Imports + setup (torch, sklearn, mlflow, etc)   │
│  ├── Cell 2: Load CSV → df.head(), shape (30k, 25)          │
│  ├── Cell 3: Check target distribution (78% / 22%)          │
│  ├── Cell 4: Load splits, drop ID, scale (StandardScaler)   │
│  │           → convert to tensors (23 features)              │
│  ├── Cell 5: MLP class (configurable init, dropout, BN)     │
│  │           Test: 13,441 params, output ~0.5 (random)      │
│  ├── Cell 6: train_model() function                          │
│  │           Train/val loop + early stopping + AUC logging  │
│  │                                                           │
│  ├── EXP 1: Weight Init Comparison        ← WE ARE HERE     │
│  │   ├── default: 81.35% acc, 0.7678 AUC                    │
│  │   ├── xavier:  81.37% acc, 0.7697 AUC  ← WINNER         │
│  │   └── he:      81.35% acc, 0.7683 AUC                    │
│  │   All logged in MLflow → localhost:5000                   │
│  │                                                           │
│  ├── EXP 2: Optimizer Comparison  (NEXT)                    │
│  │   ├── Adam vs SGD vs RMSProp vs AdamW                    │
│  │                                                           │
│  ├── EXP 3: Regularization         (NEXT)                   │
│  │   ├── Dropout / BatchNorm / Weight Decay                 │
│  │                                                           │
│  ├── EXP 4: Hyperparameter Tuning   (NEXT)                  │
│  │   ├── lr / batch_size / hidden layers                    │
│  │                                                           │
│  ├── Best model → save model.pth + scaler.pkl               │
│  └── Evaluate on test set (AUC, F1, confusion matrix)       │
│                                                              │
│  DEPLOY (after all experiments)                               │
│  ──────                                                       │
│  ├── model.pth / scaler.pkl / model_config.json             │
│  ├── app.py (FastAPI) → POST /predict                       │
│  ├── dashboard.py (Streamlit) → form → API → result         │
│  ├── Dockerfile.fastapi + Dockerfile.streamlit              │
│  └── docker-compose.yml (MLflow + FastAPI + Streamlit)      │
│                                                              │
└─────────────────────────────────────────────────────────────┘


SAVED FILES:
────────────
  📁 docs/
      ├── ARCH.md            → Full architecture chart
      ├── BASICS.md          → 9 core concepts (short)
      ├── FLOW.md            ← This file
      └── exp1-flowchart.md  → Exp 1 visual flowchart
  📁 graphify-out/
      ├── graph.html         → Interactive knowledge graph
      ├── GRAPH_REPORT.md    → Graph analysis report
      └── graph.json         → Raw graph data
  📄 docker-compose.yml      → MLflow + FastAPI + Streamlit
  📄 app.py                  → FastAPI (needs model.pth)
  📄 dashboard.py            → Streamlit (needs API running)
  📄 requirements.txt        → Python deps for Docker
  📄 training.ipynb          → All experiments (in progress)
```
