# Medicine Stock-out Predictor

## Project Overview
Medicine Stock-out Predictor is a machine learning-based application designed to help pharmacies estimate future medicine demand and identify medicines that may run out of stock before the next supply arrives.

The system will analyze historical medicine sales, available inventory, and supplier delivery information to support better inventory planning.

## Problem Statement
Pharmacies may experience medicine shortages because of unexpected demand, seasonal changes, and supplier delivery delays. Poor inventory planning can make it difficult to maintain sufficient stock.

This project aims to address this problem through data analysis, machine learning, and inventory risk assessment.

## Main Objectives
- Analyze historical medicine sales.
- Predict future medicine demand.
- Monitor available medicine inventory.
- Identify potential stock-out risks.
- Estimate medicine shortages.
- Generate useful inventory reports.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- SQLite
- Git and GitHub

## Machine Learning
The project will train its own machine learning model using prepared historical sales data. Different regression algorithms will be evaluated to select a suitable demand prediction model.

## Planned Application Features
1. Dashboard
2. Medicine Inventory Management
3. Sales Management
4. Supplier and Delivery Management
5. Medicine Demand Prediction
6. Stock-out Risk Analysis
7. Reports and Model Evaluation

## Project Structure
```text
Medicine-Stockout-Predictor/
│
├── data/
├── models/
├── src/
├── database/
├── outputs/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Status
Currently in development.

## Installation
Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Medicine-Stockout-Predictor
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Note
This project is intended as an academic machine learning and inventory management system. Predictions are decision-support estimates and should not replace professional inventory management decisions