import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

df = pd.read_csv("credit_card_default.csv")
X_train = pd.read_csv("X_train.csv").drop(columns=["ID"])
X_val = pd.read_csv("X_val.csv").drop(columns=["ID"])
X_test = pd.read_csv("X_test.csv").drop(columns=["ID"])
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_val = pd.read_csv("y_val.csv").squeeze("columns")
y_test = pd.read_csv("y_test.csv").squeeze("columns")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
X_val_t = torch.tensor(X_val_s, dtype=torch.float32)
X_test_t = torch.tensor(X_test_s, dtype=torch.float32)
y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
y_val_t = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

INPUT_SIZE = X_train_t.shape[1]
print(f"Input size: {INPUT_SIZE}")

class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers=None, dropout=0.0, use_batchnorm=False, init_method="xavier"):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [128, 64, 32]
        layers = []
        prev = input_size
        for units in hidden_layers:
            layers.append(nn.Linear(prev, units))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(units))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = units
        layers.append(nn.Linear(prev, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)
        self._init_weights(init_method)

    def _init_weights(self, method):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if method == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif method == "he":
                    nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)

def train_model(model, X_train, y_train, X_val, y_val,
                lr=0.001, batch_size=256, epochs=100,
                weight_decay=0.0, patience=10, optimizer_name="adam"):

    loader = DataLoader(TensorDataset(X_train, y_train),
                        batch_size=batch_size, shuffle=True)
    criterion = nn.BCELoss()

    optimizers = {
        "adam": optim.Adam,
        "sgd": lambda p, **kw: optim.SGD(p, momentum=0.9, **kw),
        "rmsprop": optim.RMSprop,
        "adamw": optim.AdamW,
    }
    optimizer = optimizers[optimizer_name](model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_loss = float("inf")
    best_epoch = 0
    patience_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for Xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val)
            val_loss = criterion(val_preds, y_val).item()
            val_auc = roc_auc_score(y_val.numpy(), val_preds.numpy().flatten())

        history["train_loss"].append(np.mean(losses))
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            patience_count = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"  Early stop at epoch {epoch} (best: {best_epoch})")
                break

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {np.mean(losses):.4f} | Val: {val_loss:.4f} | AUC: {val_auc:.4f}")

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history

def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        y_prob = model(X).cpu().numpy().flatten()
        y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "auc": roc_auc_score(y, y_prob),
    }

# ====== EXP 3: Regularization Techniques ======
print("\n" + "="*50)
print("EXP 3: Regularization Techniques")
print("="*50)

mlflow.set_experiment("credit-default-regularization")

reg_configs = [
    {"name": "reg-baseline", "dropout": 0.0, "batchnorm": False, "weight_decay": 0.0},
    {"name": "reg-dropout02", "dropout": 0.2, "batchnorm": True, "weight_decay": 0.0},
    {"name": "reg-dropout05", "dropout": 0.5, "batchnorm": True, "weight_decay": 0.0},
    {"name": "reg-nobatchnorm", "dropout": 0.2, "batchnorm": False, "weight_decay": 0.0},
    {"name": "reg-wd1e4", "dropout": 0.2, "batchnorm": True, "weight_decay": 1e-4},
    {"name": "reg-wd1e3", "dropout": 0.2, "batchnorm": True, "weight_decay": 1e-3},
]

reg_results = []
for cfg in reg_configs:
    print(f"\n--- {cfg['name']} ---")
    with mlflow.start_run(run_name=cfg['name']):
        model = MLP(INPUT_SIZE, dropout=cfg['dropout'], use_batchnorm=cfg['batchnorm'], init_method="xavier")
        model, history = train_model(
            model, X_train_t, y_train_t, X_val_t, y_val_t,
            lr=0.001, batch_size=256, epochs=100, patience=10,
            weight_decay=cfg['weight_decay']
        )
        metrics = evaluate(model, X_val_t, y_val_t)
        mlflow.log_params({
            "optimizer": "adam", "init_method": "xavier",
            "dropout": cfg['dropout'], "use_batchnorm": cfg['batchnorm'],
            "weight_decay": cfg['weight_decay'], "lr": 0.001, "batch_size": 256,
            "hidden_layers": "[128,64,32]"
        })
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        mlflow.log_metric("best_epoch", history["best_epoch"])
        reg_results.append({**cfg, **metrics})
        print(f">> Acc: {metrics['accuracy']:.4f}, AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}, Best epoch: {history['best_epoch']}")

print("\n" + "="*50)
print("EXP 3 SUMMARY")
print("="*50)
reg_df = pd.DataFrame(reg_results)
print(reg_df.to_string(index=False))

# ====== EXP 4: Hyperparameter Tuning ======
print("\n" + "="*50)
print("EXP 4: Hyperparameter Tuning")
print("="*50)

mlflow.set_experiment("credit-default-hyperparam-tuning")

hp_configs = [
    {"name": "hp-lr001-b128-h3", "lr": 0.01, "batch_size": 128, "hidden_layers": [128, 64, 32]},
    {"name": "hp-lr0001-b128-h3", "lr": 0.001, "batch_size": 128, "hidden_layers": [128, 64, 32]},
    {"name": "hp-lr001-b256-h3", "lr": 0.01, "batch_size": 256, "hidden_layers": [128, 64, 32]},
    {"name": "hp-lr0001-b256-h3", "lr": 0.001, "batch_size": 256, "hidden_layers": [128, 64, 32]},
    {"name": "hp-lr001-b128-h2", "lr": 0.01, "batch_size": 128, "hidden_layers": [256, 128]},
    {"name": "hp-lr0001-b128-h2", "lr": 0.001, "batch_size": 128, "hidden_layers": [256, 128]},
    {"name": "hp-lr001-b256-h2", "lr": 0.01, "batch_size": 256, "hidden_layers": [256, 128]},
    {"name": "hp-lr0001-b256-h2", "lr": 0.001, "batch_size": 256, "hidden_layers": [256, 128]},
]

hp_results = []
for cfg in hp_configs:
    print(f"\n--- {cfg['name']} ---")
    with mlflow.start_run(run_name=cfg['name']):
        model = MLP(INPUT_SIZE, hidden_layers=cfg['hidden_layers'], dropout=0.2, use_batchnorm=True, init_method="xavier")
        model, history = train_model(
            model, X_train_t, y_train_t, X_val_t, y_val_t,
            lr=cfg['lr'], batch_size=cfg['batch_size'], epochs=100, patience=10
        )
        metrics = evaluate(model, X_val_t, y_val_t)
        mlflow.log_params({
            "optimizer": "adam", "init_method": "xavier", "dropout": 0.2, "use_batchnorm": True,
            "lr": cfg['lr'], "batch_size": cfg['batch_size'],
            "hidden_layers": str(cfg['hidden_layers'])
        })
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        mlflow.log_metric("best_epoch", history["best_epoch"])
        hp_results.append({**cfg, **metrics})
        print(f">> Acc: {metrics['accuracy']:.4f}, AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}, Best epoch: {history['best_epoch']}")

print("\n" + "="*50)
print("EXP 4 SUMMARY")
print("="*50)
hp_df = pd.DataFrame(hp_results)
print(hp_df.to_string(index=False))

# Save best model from all experiments
best_model = MLP(INPUT_SIZE, dropout=0.2, use_batchnorm=True, init_method="xavier")
best_model, _ = train_model(
    best_model, X_train_t, y_train_t, X_val_t, y_val_t,
    lr=0.001, batch_size=256, epochs=100, patience=10
)
torch.save(best_model.state_dict(), "model.pth")
torch.save(scaler, "scaler.pkl")
print("\nBest model saved: model.pth, scaler.pkl")
