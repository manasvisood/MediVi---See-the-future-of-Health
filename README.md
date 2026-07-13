# MediVi- See-the-future-of-Health
# Costed Patient Pathway

## Overview

The Costed Patient Pathway (CPP) is an AI-powered healthcare analytics solution that combines predictive modeling, long-term healthcare cost forecasting, and interactive Power BI dashboards to support strategic decision-making and payer negotiations.

The project uses machine learning to predict future healthcare costs, identify high-cost patients, and provide actionable business insights through interactive visualizations.

---

## Problem Statement

Healthcare organizations often rely on historical data and static cost models to estimate future expenditures. These traditional approaches limit strategic planning, cost optimization, and proactive patient management.

This project addresses these challenges by integrating Artificial Intelligence into a Costed Patient Pathway framework capable of:

- Predicting future healthcare costs
- Identifying high-cost patients
- Simulating long-term financial impact
- Supporting data-driven payer negotiations
- Providing business intelligence through Power BI dashboards

---

## Solution

The solution consists of two machine learning models working together.

### Model 1 – Long-Term Cost Forecasting

Predicts annual healthcare costs for individual patients over a 20-year period while generating aggregated projections across patient demographics.

**Capabilities**

- Individual patient cost forecasting
- Long-term financial projections
- Population-level trend analysis
- Cost projections by age, gender, race, and medical condition

---

### Model 2 – Cost Driver Prediction

Identifies patients who are likely to become high-cost across multiple healthcare service categories.

**Prediction Categories**

- Inpatient
- Outpatient
- Emergency
- Pharmacy

The model also identifies the key features contributing to higher healthcare costs.

---

## Features

- AI-powered healthcare cost prediction
- High-cost patient identification
- Long-term healthcare expenditure forecasting
- Cost driver analysis
- Interactive Power BI dashboards
- Patient segmentation
- Business-ready analytics
- Exportable prediction datasets

---

## Technology Stack

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- Gradient Boosting Regressor
- SGDClassifier
- MultiOutputClassifier

### Data Processing

- Pandas
- NumPy

### Feature Engineering

- StandardScaler
- OneHotEncoder
- LabelEncoder

### Model Persistence

- Joblib

### Business Intelligence

- Microsoft Power BI

---

## Project Structure

```
Costed-Patient-Pathway/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── cost_model_pipeline.joblib
│   ├── multioutput_model.joblib
│   └── multioutput_scaler.joblib
│
├── outputs/
│   ├── projection_per_patient.csv
│   ├── projection_aggregated.csv
│   ├── patient_predictions.csv
│   └── feature_coefficients.csv
│
├── powerbi/
│   └── CPP_Dashboard.pbix
│
├── src/
│   ├── preprocessing.py
│   ├── forecasting_model.py
│   ├── cost_driver_model.py
│   └── visualization.py
│
├── requirements.txt
└── README.md
```

---

## Workflow

```
Patient Data
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ├──────────────┐
      ▼              ▼
Long-Term        Cost Driver
Forecasting      Prediction
Model            Model
      │              │
      └──────┬───────┘
             ▼
      Prediction Outputs
             ▼
       Power BI Dashboard
             ▼
 Business Intelligence
```

---

## Machine Learning Models

### Long-Term Cost Forecasting

**Objective**

Predict healthcare expenditure for each patient over the next twenty years.

**Algorithm**

Gradient Boosting Regressor

**Outputs**

- Patient-level forecasts
- Annual cost projections
- Aggregated demographic trends

---

### Cost Driver Prediction

**Objective**

Identify patients at high risk of generating significant healthcare costs.

**Algorithm**

SGDClassifier with MultiOutputClassifier

**Outputs**

- High-cost patient predictions
- Feature importance
- Classification metrics
- Power BI datasets

---

## Dashboard

The Power BI dashboard consists of three pages.

### Executive Overview

- Total Patients
- Average 5-Year Cost
- Average 20-Year Cost
- High-Cost Patient Percentage
- Annual Healthcare Cost
- Cost Trend Analysis

### Projections and Drivers

- Long-term cost evolution
- Cost category breakdown
- Cumulative expenditure analysis

### Segment Analysis

- Cost by Age
- Cost by Gender
- Cost by Race
- Cost by Medical Condition

---

## Business Value

- Supports evidence-based payer negotiations
- Enables long-term financial planning
- Identifies high-risk patients early
- Improves healthcare resource allocation
- Reduces manual reporting efforts
- Delivers explainable AI-driven insights
- Provides scalable analytics for healthcare organizations

---

## Future Enhancements

- Explainable AI using SHAP
- Deep learning-based forecasting
- Cloud deployment on Microsoft Azure
- REST API integration
- Real-time prediction pipeline
- Advanced scenario simulation

---

## License

This project is intended for academic and research purposes.

---

## Contributors

Developed as an AI-enabled healthcare analytics solution that combines Machine Learning, Predictive Analytics, and Business Intelligence to improve healthcare cost forecasting and payer decision support.
