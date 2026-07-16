# A QoS-Aware Optimization-Assisted Machine Learning Framework for Dynamic Resource Allocation in 5G Network Slicing

> Mathematical Optimization + Machine Learning + Power BI for Intelligent 5G Resource Allocation

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-ML-green)
![SQL](https://img.shields.io/badge/SQL-Database-orange)
![PowerBI](https://img.shields.io/badge/PowerBI-Dashboard-yellow)
![License](https://img.shields.io/badge/License-MIT-red)

---

## Overview

Modern 5G networks support multiple services with vastly different Quality of Service (QoS) requirements, including:

- Enhanced Mobile Broadband (eMBB)
- Ultra-Reliable Low Latency Communications (URLLC)
- Massive Machine-Type Communications (mMTC)

Traditional static resource allocation strategies cannot efficiently adapt to dynamic traffic conditions, resulting in increased packet delay, packet loss, and inefficient spectrum utilization.

This project presents an **Optimization-Assisted Machine Learning Framework** that combines mathematical optimization with supervised learning to enable intelligent, real-time resource allocation for 5G network slicing.

Instead of solving a computationally expensive optimization problem for every network state, the proposed framework first generates optimal resource allocations using constrained nonlinear optimization and then trains a MultiOutput LightGBM model to approximate these decisions with low-latency inference.

---

# Project Objectives

The project aims to:

- Develop a QoS-aware resource allocation framework for 5G network slicing.
- Generate mathematically optimized resource allocations under network constraints.
- Train a machine learning model capable of predicting optimization-quality allocations.
- Compare Traditional, Optimization, and ML-based approaches.
- Visualize network performance using Power BI dashboards.
- Demonstrate practical deployment feasibility through real-time inference.

---

# System Architecture

```
Historical Network Dataset
            │
            ▼
    Data Preprocessing
            │
            ▼
Mathematical Optimization
(SLSQP Constrained Solver)
            │
            ▼
Optimized Resource Allocation
            │
            ▼
Supervised Training Dataset
            │
            ▼
MultiOutput LightGBM
            │
            ▼
Real-Time Resource Allocation
            │
            ▼
QoS Evaluation
            │
            ▼
Power BI Dashboard
```

---

# Project Workflow

## Phase 1 — Data Collection & Preprocessing

The historical 5G network dataset contains traffic statistics collected across multiple sectors and time intervals.

Dataset includes:

- Packet Delay
- Packet Loss Rate
- GBR Traffic
- Non-GBR Traffic
- IoT Devices
- LTE / 5G Users
- AR/VR Gaming
- Healthcare
- Industry 4.0
- Smart Transportation
- Public Safety
- Smart City
- Network Generation
- Slice Type
- Sector
- Hour Category

Data preprocessing performs:

- Missing value handling
- Feature validation
- Feature normalization
- Sector-wise aggregation
- Time-wise aggregation

---

## Phase 2 — Mathematical Optimization

Instead of directly applying machine learning, the framework first computes optimal resource allocations using constrained nonlinear optimization.

Optimization objective:

- Maximize proportional fairness
- Satisfy network capacity constraints
- Respect minimum QoS guarantees
- Dynamically prioritize network slices

The optimization problem is solved using:

- Sequential Least Squares Programming (SLSQP)
- SciPy Optimization Library

Outputs generated:

- Optimized Resource Allocation
- Optimized Packet Delay
- Optimized Packet Loss
- SLA Satisfaction

---

## Phase 3 — Machine Learning

The optimization outputs become supervisory labels.

Features:

- Historical traffic statistics
- Network utilization
- QoS indicators
- Slice demand

Target:

Predicted resource allocation for

- eMBB
- URLLC
- mMTC

Model:

MultiOutput LightGBM Regressor

Advantages:

- Fast inference
- Low computational overhead
- Learns optimization policies
- Real-time deployment ready

---

## Phase 4 — Performance Evaluation

Three approaches are compared.

### Traditional

Static resource allocation.

### Optimization

QoS-aware constrained optimization.

### Proposed ML

Optimization-assisted supervised learning.

Performance metrics include:

- Packet Delay
- Packet Loss
- QoS Score
- SLA Compliance
- Resource Utilization

---

# Experimental Results

The proposed framework demonstrates significant improvements over traditional resource allocation.

| Metric | Traditional | Proposed ML |
|---------|------------:|------------:|
| Packet Delay | 114.13 ms | **90.97 ms** |
| Packet Loss | 0.0031 | **0.0022** |
| QoS Score | — | **43.74** |
| SLA Compliance | — | **45.97%** |

Performance Improvements

- 20.29% reduction in Packet Delay
- 30.00% reduction in Packet Loss
- Real-time prediction using LightGBM
- Optimization-quality allocation without repeated optimization

---

# Power BI Dashboard

The project includes an interactive Power BI dashboard providing:

## Traditional Dashboard

- QoS KPIs
- Traffic Distribution
- Slice Utilization
- Sector Performance
- Network Heatmaps

## Optimization Dashboard

- Optimized Resource Allocation
- QoS Improvements
- SLA Monitoring
- Resource Utilization

## AI Dashboard

- ML Predicted Allocation
- QoS Prediction
- Delay Reduction
- Packet Loss Reduction
- AI Performance Indicators

---

# Technologies Used

Programming

- Python
- SQL

Machine Learning

- LightGBM
- Scikit-learn

Optimization

- SciPy
- SLSQP

Data Processing

- Pandas
- NumPy

Visualization

- Power BI

Database

- SQL Server

Development

- VS Code
- Git
- GitHub

---

# Repository Structure

```
5G-Network-QoS-Optimization/

│
├── data/
│   ├── download_data.py
│   ├── network_dataset.csv
│   ├── optimization_network_dataset.csv
│   └── final_ai_results.csv
│
├── src/
│   ├── optimization.py
│   ├── train_model.py
│   ├── predict.py
│   ├── results.py
│   └── utils.py
│
├── dashboard/
│   └── PowerBI.pbix
│
├── models/
│   └── lightgbm_model.pkl
│
├── paper/
│   ├── main.tex
│   ├── references.bib
│   └── figures/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/<username>/5G-Network-QoS-Optimization.git

cd 5G-Network-QoS-Optimization
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

Export datasets

```bash
python -m data.download_data
```

Run optimization

```bash
python -m src.optimization
```

Train the model

```bash
python -m src.train_model
```

Generate predictions

```bash
python -m src.predict
```

Generate evaluation results

```bash
python -m src.results
```

---

# Research Contribution

This work proposes an optimization-assisted machine learning framework that bridges mathematical optimization and supervised learning for intelligent 5G network slicing.

Key contributions include:

- QoS-aware constrained optimization
- Optimization-generated supervisory learning
- MultiOutput LightGBM regression
- Real-time resource allocation
- Comprehensive comparative evaluation
- Interactive Power BI analytics

---

# Future Work

Future extensions include:

- Reinforcement Learning
- Online Learning
- Deep Reinforcement Resource Allocation
- Multi-cell Optimization
- Digital Twin Integration
- Beyond-5G (B5G)
- 6G Network Slicing

---

# License

This project is released under the MIT License.

---

# Author

**Ishaan Sinha**

Bachelor of Technology (Computer Science)

Research Interests

- Machine Learning
- Network Optimization
- 5G/6G Communication
- Artificial Intelligence
- Data Analytics
