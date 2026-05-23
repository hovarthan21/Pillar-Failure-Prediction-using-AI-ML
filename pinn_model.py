import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

FEATURES = [
    "axial_load_kN", "lateral_load_kN", "vibration_hz",
    "temperature_c", "strain_microstrain", "displacement_mm", "load_ratio"
]
TARGET = "safety_factor"


# ─────────────────────────────────────────────
# PINN ARCHITECTURE
# ─────────────────────────────────────────────
class PINNModel(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 64, n_layers: int = 4):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())  # Tanh preferred for PINNs (smooth derivatives)
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# PINN TRAINER
# ─────────────────────────────────────────────
class PINNTrainer:
    def __init__(self, pillar_type: str, physics_weight: float = 0.3):
        self.pillar_type = pillar_type
        self.physics_weight = physics_weight
        self.model = PINNModel()
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.history = {"train_loss": [], "val_loss": [], "physics_loss": [], "data_loss": []}
        self.trained = False

    def prepare_data(self, df: pd.DataFrame):
        X = df[FEATURES].values
        y = df[TARGET].values.reshape(-1, 1)
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y_scaled, test_size=0.2, random_state=42
        )
        self.X_train = torch.tensor(X_train, dtype=torch.float32)
        self.X_val   = torch.tensor(X_val,   dtype=torch.float32)
        self.y_train = torch.tensor(y_train, dtype=torch.float32)
        self.y_val   = torch.tensor(y_val,   dtype=torch.float32)

    def physics_loss(self, X_tensor: torch.Tensor) -> torch.Tensor:
        """
        Physics residual: safety factor should decrease as load_ratio increases.
        dSF/d(load_ratio) < 0  → enforced via gradient penalty
        """
        X_req = X_tensor.clone().requires_grad_(True)
        sf_pred = self.model(X_req)
        grad = torch.autograd.grad(
            sf_pred, X_req,
            grad_outputs=torch.ones_like(sf_pred),
            create_graph=True
        )[0]
        # load_ratio is index 6 — gradient should be negative (safety decreases as load rises)
        load_ratio_grad = grad[:, 6]
        residual = torch.relu(load_ratio_grad)  # penalize positive gradients
        return torch.mean(residual ** 2)

    def train(self, df: pd.DataFrame, epochs: int = 200,
              lr: float = 1e-3, progress_callback=None):
        self.prepare_data(df)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.7)
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()

            # Data loss
            y_pred_train = self.model(self.X_train)
            data_loss = criterion(y_pred_train, self.y_train)

            # Physics loss
            phys_loss = self.physics_loss(self.X_train)

            # Combined PINN loss
            total_loss = (1 - self.physics_weight) * data_loss + \
                          self.physics_weight * phys_loss

            total_loss.backward()
            optimizer.step()
            scheduler.step()

            # Validation
            self.model.eval()
            with torch.no_grad():
                y_pred_val = self.model(self.X_val)
                val_loss = criterion(y_pred_val, self.y_val).item()

            self.history["train_loss"].append(total_loss.item())
            self.history["val_loss"].append(val_loss)
            self.history["physics_loss"].append(phys_loss.item())
            self.history["data_loss"].append(data_loss.item())

            if progress_callback and epoch % 10 == 0:
                progress_callback(epoch, epochs, total_loss.item(), val_loss)

        self.trained = True

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler_X.transform(df[FEATURES].values)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            y_scaled = self.model(X_tensor).numpy()
        return self.scaler_y.inverse_transform(y_scaled).flatten()

    def evaluate(self, df: pd.DataFrame) -> dict:
        y_true = df[TARGET].values
        y_pred = self.predict(df)
        return {
            "MAE": round(mean_absolute_error(y_true, y_pred), 4),
            "R2": round(r2_score(y_true, y_pred), 4),
            "RMSE": round(np.sqrt(np.mean((y_true - y_pred) ** 2)), 4),
            "y_true": y_true,
            "y_pred": y_pred
        }

    def predict_single(self, input_dict: dict) -> dict:
        """
        Predict safety factor for a single set of sensor readings.
        Returns safety factor, risk level, and failure probability.
        """
        row = pd.DataFrame([input_dict])
        sf = float(self.predict(row)[0])
        sf = max(0.1, min(3.5, sf))

        if sf >= 2.0:
            risk = "Safe"
            color = "green"
            failure_prob = max(0, (2.5 - sf) / 2.5 * 20)
        elif sf >= 1.5:
            risk = "Monitor"
            color = "blue"
            failure_prob = max(0, (2.0 - sf) / 1.0 * 40)
        elif sf >= 1.0:
            risk = "Warning"
            color = "orange"
            failure_prob = max(0, (1.5 - sf) / 0.5 * 60 + 20)
        else:
            risk = "Critical"
            color = "red"
            failure_prob = min(99, 80 + (1.0 - sf) * 30)

        return {
            "safety_factor": round(sf, 3),
            "risk_level": risk,
            "risk_color": color,
            "failure_probability_pct": round(failure_prob, 1)
        }
