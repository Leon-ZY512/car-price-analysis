# Toyota Corolla Car Price Analysis

## Project Description

This project performs data analysis and exploratory research on Toyota Corolla car prices. Through data cleaning, outlier handling, feature engineering, and data visualization, we gain insights into the key factors that influence car prices.

## Project Structure

```
assignment1/
├── car_price_analysis.py          # Main analysis script
├── ToyotaCorolla.csv              # Dataset
├── Corolla_Car_Price_Analysis.pdf # Analysis report
└── README.md                      # Project documentation
```

## Features

- **Data Cleaning**: Handle missing values using median imputation
- **Outlier Detection**: Identify outliers using boxplots
- **Outlier Treatment**: Apply percentile clipping method (5th-95th percentile)
- **Feature Engineering**: Encode categorical variables using One-Hot Encoding
- **Data Standardization**: Z-score standardization and Min-Max normalization
- **Data Splitting**: Train set (70%), validation set (15%), test set (15%)
- **Data Visualization**:
  - Histograms (price distribution)
  - Boxplots (grouped by fuel type)
  - Scatter plots (price vs. various features)
  - Pair plots (multivariate relationships)

## Dataset

The dataset contains the following features for Toyota Corolla cars:
- **Price**: Car price (target variable)
- **Age_08_04**: Car age in months
- **KM**: Mileage
- **Fuel_Type**: Fuel type (Diesel/Petrol/CNG)
- **HP**: Horsepower
- **CC**: Engine displacement
- **Doors**: Number of doors
- **Weight**: Car weight
- **Quarterly_Tax**: Quarterly tax
- Other features (color, automatic transmission, configurations, etc.)

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Installation

Install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

1. Ensure the `ToyotaCorolla.csv` file is in the project directory
2. Run the analysis script:

```bash
python car_price_analysis.py
```

## Analysis Workflow

1. **Data Loading and Exploration**: Examine data shape, data types, and missing values
2. **Missing Value Treatment**: Fill missing values in Price and KM columns using median
3. **Outlier Detection**: Visualize outliers in numerical features using boxplots
4. **Outlier Treatment**: Apply percentile clipping to Price, KM, HP, and CC columns
5. **Feature Encoding**: Convert categorical variables to numerical format
6. **Data Standardization**: Apply Z-score standardization using StandardScaler
7. **Data Splitting**: Divide data into training, validation, and test sets
8. **Statistical Analysis**: Calculate descriptive statistics
9. **Data Visualization**: Generate various plots to explore data distribution and relationships

## Author

yizhen

## License

This project is for educational and research purposes only.

