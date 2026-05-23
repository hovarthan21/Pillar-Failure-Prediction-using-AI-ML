# 🏗️ Pillar Failure Prediction — PINN App

A Physics-Informed Neural Network (PINN) app for predicting structural pillar failure across 5 pillar types.

---

## 📁 Project Structure

```
pillar_failure_app/
├── app.py               ← Streamlit dashboard (main entry point)
├── pinn_model.py        ← PINN architecture + training logic
├── data_generator.py    ← Synthetic time-series data generator
├── physics_module.py    ← Physics equations per pillar type
├── requirements.txt     ← Python dependencies
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in browser
```
http://localhost:8501
```

---

## 🏗️ Supported Pillar Types

| Type | Material | Physics Equation |
|---|---|---|
| Metro Rail | Reinforced Concrete | Miner's Rule (Fatigue) |
| Bridge | Prestressed Concrete | HEC-18 Scour Formula |
| Building Column | Steel / RC | Euler Buckling |
| Mining Pillar | Coal / Rock | Mohr-Coulomb Failure |
| Offshore | Marine Steel | Morison Wave Equation |

---

## 🧠 How PINN Works

The model combines two loss signals during training:

```
Total Loss = (1 - α) × Data Loss + α × Physics Loss
```

- **Data Loss** — MSE between predicted and actual safety factors
- **Physics Loss** — Penalizes violations of: safety factor must decrease as load ratio increases (∂SF/∂load_ratio < 0)
- **α** — Physics weight (tunable in the sidebar, default 0.3)

---

## 📊 App Features

1. **Data Overview** — Time-series plots, risk distribution, correlation heatmap
2. **Model Training** — Loss curves, predicted vs actual, residual distribution
3. **Live Prediction** — Enter sensor readings → get safety factor + risk gauge
4. **Physics Reference** — Equations used per pillar type

---

## 🔧 Extending to New Pillar Types

1. Add config to `PILLAR_CONFIGS` in `data_generator.py`
2. Add physics equation to `physics_module.py`
3. Map it in `PHYSICS_RESIDUAL_MAP`
4. Done — the rest is automatic

---

## 📐 Output Labels

| Safety Factor | Risk Level |
|---|---|
| ≥ 2.0 | Safe ✅ |
| 1.5 – 2.0 | Monitor 🔵 |
| 1.0 – 1.5 | Warning ⚠️ |
| < 1.0 | Critical 🔴 |
