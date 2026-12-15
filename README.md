# Medicine Stock-out Predictor

A machine learning-based inventory management prototype that predicts medicine demand and identifies potential stock-out risks using historical sales, current inventory, and supplier delivery information.

## Problem Statement

Pharmacies need to maintain sufficient medicine inventory while avoiding shortages and poor stock planning. Changes in demand and supplier delivery times can make inventory management difficult.

This project uses data analysis and machine learning to estimate future medicine demand and help identify medicines that may run out of stock.

## Project Objectives

- Analyze historical medicine sales.
- Predict next-day medicine demand.
- Monitor current medicine inventory.
- Identify potential stock-out risks.
- Consider supplier lead times in risk assessment.
- Maintain sales and delivery records.
- Generate downloadable inventory and model evaluation reports.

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

## Application Features

The Streamlit application includes seven main sections:

1. **Dashboard** – Overview of inventory and project information.
2. **Medicine Inventory** – View and manage medicine stock.
3. **Sales Management** – Record medicine sales and update inventory.
4. **Supplier & Deliveries** – Manage supplier and delivery records.
5. **Demand Prediction** – Estimate next-day medicine demand.
6. **Stock-out Risk Analysis** – Assess potential stock-out risks.
7. **Reports & Model Evaluation** – Review model performance and download CSV reports.

## Machine Learning

The project uses regression algorithms to predict medicine demand.

Models evaluated include:

- Linear Regression
- Random Forest Regressor

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The selected model is used to generate demand predictions.

## Project Structure

```text
Medicine-Stockout-Predictor/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- database/
|-- models/
|-- outputs/
|-- src/
|   |-- database.py
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/QandeelDev/Medicine-Stockout-Predictor.git
```

### 2. Open the project folder

```bash
cd Medicine-Stockout-Predictor
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Project Status

The main application features have been implemented and functionally tested. The project is an educational machine learning and inventory management prototype.

## Dataset and Limitations

- The project uses synthetic data for demonstration and testing.
- Predictions are estimates based on the available historical data.
- Stock-out risk calculations use assumptions about demand and supplier lead time.
- New sales records do not automatically retrain the machine learning model.
- Model performance on synthetic data does not establish real-world pharmacy accuracy.

This application is not clinically validated and should not be used as the sole basis for real pharmacy inventory or healthcare decisions.

## Author

**Qandeel Tahir**

GitHub: [QandeelDev](https://github.com/QandeelDev)