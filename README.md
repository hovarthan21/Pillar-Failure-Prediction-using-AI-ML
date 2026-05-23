<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

<br/>

#  Pillar Failure Prediction System
### Physics-Informed Neural Network (PINN) for Structural Health Monitoring

<br/>

> *Combining the laws of physics with the power of deep learning to predict structural failure — before it happens.*

<br/>

![Structural Health Monitoring](https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=900&h=300&fit=crop&crop=center)

</div>

---

##  Overview

Traditional machine learning models learn purely from historical data — they have no understanding of physical laws. When applied to structural engineering problems, this leads to predictions that may be statistically accurate but physically impossible.

This project solves that problem by implementing a **Physics-Informed Neural Network (PINN)** — a deep learning model that learns from sensor data *and* enforces real structural engineering equations as hard constraints during training.

The result is a model that predicts pillar failure risk in a way that is both **data-driven** and **physically consistent**.

---

##  Key Capabilities

| Capability | Description |
|---|---|
|  Multi-Pillar Support | Metro Rail, Bridge, Building Column, Mining, Offshore |
|  Physics-Constrained Training | Real engineering equations enforced during model training |
|  Real-Time Prediction | Live safety factor and failure probability from sensor inputs |
|  Statistical Analysis | Good vs bad pillar comparison using T-Test, KS-Test, Cohen's D |
|  Interactive Dashboard | Full Streamlit UI with risk gauges, time-series, and heatmaps |
|  Extensible Architecture | Add new pillar types by defining config + physics only |

---

## 🏛️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                              │
│   Axial Load │ Lateral Load │ Vibration │ Strain │ Temperature  │
│              Displacement │ Load Ratio                          │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   PILLAR TYPE SELECTOR                          │
│   Metro Rail │ Bridge │ Building Column │ Mining │ Offshore     │
└────────────────────────────┬────────────────────────────────────┘
                             │
               ┌─────────────┴─────────────┐
               ▼                           ▼
┌──────────────────────┐     ┌─────────────────────────────────┐
│   PHYSICS MODULE     │     │        PINN CORE (Neural Net)   │
│                      │     │                                 │
│ • Miner's Rule       │     │  Input(7) → Dense(64) → Tanh   │
│ • Euler Buckling     │◄────│  Dense(64) → Tanh              │
│ • Mohr-Coulomb       │     │  Dense(64) → Tanh              │
│ • HEC-18 Scour       │     │  Dense(64) → Tanh              │
│ • Morison Equation   │     │  Dense(64) → Output(1)         │
└──────────┬───────────┘     └──────────────┬──────────────────┘
           │                                │
           └──────────────┬─────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PINN LOSS FUNCTION                          │
│                                                                 │
│   Total Loss = (1-α) × Data Loss  +  α × Physics Loss          │
│                                                                 │
│   Data Loss    = MSE(predicted SF, actual SF)                   │
│   Physics Loss = Penalty when ∂SF/∂load_ratio > 0              │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                        OUTPUT LAYER                             │
│                                                                 │
│   Safety Factor │ Risk Level │ Failure Probability %           │
│                                                                 │
│   SF ≥ 2.0  →  ✅ Safe                                         │
│   SF ≥ 1.5  →  🔵 Monitor                                      │
│   SF ≥ 1.0  →  ⚠️  Warning                                     │
│   SF < 1.0  →  🔴 Critical                                     │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD                          │
│   Data Overview │ Training Curves │ Live Predict │ Physics Ref  │
└─────────────────────────────────────────────────────────────────┘
```

---

##  How PINN Works

![AI Neural Network](https://images.unsplash.com/photo-1677442136019-21780ecad995?w=900&h=250&fit=crop&crop=center)

A standard neural network optimizes only one objective — minimize prediction error against training data. A PINN optimizes **two objectives simultaneously**:

### 1. Data Loss — Learn From Sensor Readings
```
L_data = (1/n) × Σ ( SF_predicted - SF_actual )²
```
The model learns the relationship between sensor readings and safety factor from historical data.

### 2. Physics Loss — Respect Engineering Laws
```
L_physics = mean( relu( ∂SF / ∂load_ratio ) )²
```
The model is penalized whenever it predicts safety factor *increasing* as load ratio increases — which violates the fundamental law of structural mechanics.

### 3. Combined PINN Loss
```
L_total = (1 - α) × L_data  +  α × L_physics

Where:
  α = physics weight (default 0.3)
  Higher α = more physics enforcement
  Lower α  = more data-driven
```

This forces the model to find a solution that is **statistically accurate AND physically valid** at the same time.

---

##  Physics Equations Per Pillar Type

![Structural Engineering](https://images.unsplash.com/photo-1486325212027-8081e485255e?w=900&h=250&fit=crop&crop=center)

###  Metro Rail — Miner's Rule (Fatigue Damage)

```
D = Σ ( n / N )

Where:
  D = cumulative fatigue damage
  n = actual number of load cycles applied
  N = cycles to failure = ( S_limit / S_amplitude ) ^ m
  m = material slope constant (3.0 for concrete)

Failure Condition:  D ≥ 1.0
```

**Physical meaning:** Every train passing over a metro pillar uses up a fraction of its total fatigue life. When the cumulative damage reaches 100%, structural failure occurs.

---

###  Bridge Pier — HEC-18 Scour Formula

```
y_s = K × y₁ × Fr ^ 0.43

Where:
  y_s = scour depth around pier base
  K   = pier shape coefficient
  y₁  = upstream flow depth
  Fr  = Froude number = V / √(g × y₁)
  V   = mean flow velocity

Failure Condition:  y_s > 3 × pier width
```

**Physical meaning:** Fast flowing water excavates soil from around the bridge pier base. When the scour depth exceeds a critical value, the pier loses foundation support and topples.

---

###  Building Column — Euler Buckling

```
P_cr = π² × E × I / (K × L)²

Where:
  P_cr = critical buckling load (kN)
  E    = elastic modulus of material (Pa)
  I    = second moment of area (m⁴)
  K    = effective length factor (end conditions)
  L    = unsupported column height (m)

Failure Condition:  Applied Load > P_cr
```

**Physical meaning:** Every slender column has a critical axial load above which it suddenly deflects sideways and collapses — even if the material stress is below yield strength.

---

###  Mining Pillar — Mohr-Coulomb Failure Criterion

```
τ_f = c + σ_n × tan(φ)

Where:
  τ_f = shear stress at failure
  c   = cohesion of rock/coal (MPa)
  σ_n = normal stress on failure plane (MPa)
  φ   = internal angle of friction (degrees)

Failure Condition:  τ_applied > τ_f
```

**Physical meaning:** Underground rock and coal pillars fail when the shear forces from overburden pressure overcome the material's internal friction and bonding strength.

---

###  Offshore Pillar — Morison Wave Equation

```
F = ½ × Cd × ρ × D × u|u|  +  Cm × ρ × (πD²/4) × (du/dt)
    ──────────────────────     ────────────────────────────
         Drag Force                   Inertia Force

Where:
  Cd  = drag coefficient (1.0)
  Cm  = inertia coefficient (2.0)
  ρ   = seawater density (1025 kg/m³)
  D   = pillar diameter (m)
  u   = wave particle velocity (m/s)

Failure Condition:  F_total > Structural Capacity
```

**Physical meaning:** Ocean waves exert two simultaneous forces on offshore pillars — drag from water moving sideways, and inertia from water accelerating. Their combined effect can exceed the structural capacity and cause catastrophic failure.

---

##  How the AI Predicts Failure

![AI Prediction System](https://images.unsplash.com/photo-1620712943543-bcc4688e7485?w=900&h=250&fit=crop&crop=center)

The prediction pipeline follows these steps:

```
Step 1 — SENSOR INPUT
        Collect 7 real-time readings from pillar sensors
        [axial_load, lateral_load, vibration, temperature,
         strain, displacement, load_ratio]

Step 2 — NORMALIZATION
        Scale all inputs to [0, 1] range using MinMax scaling
        Ensures equal weight for all features during prediction

Step 3 — FORWARD PASS
        Pass normalized inputs through 4 hidden layers
        Each layer applies: output = Tanh(W × input + b)
        Physics constraints were baked in during training

Step 4 — SAFETY FACTOR OUTPUT
        Model outputs a single value: Safety Factor (SF)
        Inverse transform scaling to get real SF value

Step 5 — RISK CLASSIFICATION
        SF ≥ 2.0  →  Safe             (failure prob < 20%)
        SF ≥ 1.5  →  Monitor          (failure prob 20-40%)
        SF ≥ 1.0  →  Warning          (failure prob 40-80%)
        SF < 1.0  →  Critical         (failure prob > 80%)

Step 6 — ALERT OUTPUT
        Return safety factor + risk level + failure probability
        Display on real-time dashboard gauge
```

---

##  Statistical Data Analysis

The project includes a rigorous statistical comparison between **good pillars** (SF ≥ 1.5) and **bad pillars** (SF < 1.5) to identify which sensor features differ significantly between the two groups.

### Tests Applied

| Statistical Test | Purpose | Threshold |
|---|---|---|
| **Welch's T-Test** | Compare means of two groups | p < 0.05 = significant |
| **Mann-Whitney U** | Non-parametric mean comparison | p < 0.05 = significant |
| **Kolmogorov-Smirnov** | Compare full distributions | p < 0.05 = significant |
| **Levene's Test** | Compare variance/spread | p < 0.05 = significant |
| **Cohen's D** | Measure effect size | > 0.8 = large difference |

### What the Analysis Reveals

```
Feature with high Cohen's D  →  Most critical failure driver
Features with p < 0.05       →  Statistically different behavior
Different correlation pattern →  Fundamentally different structural state
Wider spread in bad pillar   →  Unstable and unpredictable behavior
```

---

##  Project Structure

```
pillar_failure_app/
│
├── app.py                  ← Streamlit dashboard (main entry point)
├── pinn_model.py           ← PINN neural network architecture + training
├── data_generator.py       ← Synthetic time-series sensor data generator
├── physics_module.py       ← Physics equations for all pillar types
├── requirements.txt        ← Python package dependencies
└── README.md               ← Project documentation
```

---

##  Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1 — Clone the Repository
```bash
git clone https://github.com/yourusername/pillar-failure-prediction.git
cd pillar-failure-prediction
```

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Launch the App
```bash
streamlit run app.py
```

### Step 4 — Open in Browser
```
http://localhost:8501
```

---

##  Dashboard Walkthrough

| Tab | What It Shows |
|---|---|
|  Data Overview | Time-series sensor plots, risk distribution, correlation heatmap |
|  Model Training | Loss curves (data + physics + total), predicted vs actual, residuals |
|  Live Predict | Enter sensor readings → safety factor gauge + failure probability |
|  Physics | All equations used per pillar type with explanations |

---

## 🔧 Adding a New Pillar Type

The system is designed to be fully extensible. Adding a new pillar type requires only 3 steps:

**Step 1** — Add config in `data_generator.py`
```python
PILLAR_CONFIGS["New Type"] = {
    "material": "Material Name",
    "axial_load_range": (min, max),
    "capacity_kN": 6000,
    ...
}
```

**Step 2** — Add physics equation in `physics_module.py`
```python
def new_failure_criterion(self, ...):
    # Your physics equation here
    return residual
```

**Step 3** — Map it in `PHYSICS_RESIDUAL_MAP`
```python
PHYSICS_RESIDUAL_MAP["New Type"] = "new_criterion"
```

Everything else — data generation, training, dashboard — works automatically.

---

##  Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Deep Learning | PyTorch | PINN model, autograd for physics loss |
| Dashboard | Streamlit | Interactive web application |
| Visualization | Plotly | Real-time charts and gauges |
| Data Processing | Pandas + NumPy | Data generation and manipulation |
| Statistics | SciPy | T-Test, KS-Test, Mann-Whitney |
| ML Utilities | Scikit-learn | Normalization, train/test split, metrics |

---

##  Future Roadmap

- [ ] LSTM layer for time-series memory (past 30 days context)
- [ ] Real sensor data integration via CSV upload
- [ ] Automated alert system (SMS + Email)
- [ ] Model save/load — no retraining on restart
- [ ] REST API via FastAPI for IoT integration
- [ ] Anomaly detection using Isolation Forest
- [ ] Docker containerization for cloud deployment
- [ ] Multi-output prediction (failure type + time to failure)

---

<div align="center">

![Footer Banner](https://images.unsplash.com/photo-1504307651254-35680f356dfd?w=900&h=200&fit=crop&crop=center)

<br/>

##  Developer

<br/>

[![LinkedIn](https://img.shields.io/badge/Hovarthan-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/hovarthan)
[![Gmail](https://img.shields.io/badge/hovarthan042@gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:hovarthan042@gmail.com)
[![Phone](https://img.shields.io/badge/+91_9363793810-25D366?style=for-the-badge&logo=whatsapp&logoColor=white)](tel:+919363793810)

<br/>

### **HOVARTHAN**
*AI & ML Developer · Data Scientist*

<br/>

---

<br/>

> *"The goal of structural health monitoring is not to react to failure — it is to predict it, prevent it, and protect the lives that depend on it."*

<br/>

---

<sub>Built with ❤️ using Physics-Informed Deep Learning · PyTorch · Streamlit</sub>

</div>
