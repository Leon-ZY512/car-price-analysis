#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 24 14:01:40 2024

@author: yizhen
""" 

import pandas as pd
car_df = pd.read_csv('/Users/yizhen/Desktop/6105hw/assignment1/ToyotaCorolla.csv')
original_car_df = pd.read_csv('/Users/yizhen/Desktop/6105hw/assignment1/ToyotaCorolla.csv')
car_df.shape
car_df.head()
print(car_df)
print(car_df.shape)
print(car_df.dtypes)
print(car_df.head())
#car_df.iloc[0:5:]


print(car_df.isnull().sum())

#since only 7 rows in KM and 8 rows in price data missing, and these two columns are quite important for
#us, then i want to do imputation with the median

medianPrice = car_df['Price'].median()
medianKM = car_df['KM'].median()

car_df.Price = car_df.Price.fillna(value=medianPrice)
car_df.KM = car_df.KM.fillna(value=medianKM)
print('Number of rows with valid Price values after filling NA values: ',car_df['Price'].count())
print('Number of rows with valid KM values after filling NA values: ',car_df['KM'].count())
print(car_df.isnull().sum())


import matplotlib.pyplot as plt
import seaborn as sns

# Numerical columns to check for outliers
outlier_cols = ['Price', 'Age_08_04', 'KM', 'HP', 'CC', 'Doors', 'Weight', 'Quarterly_Tax']

for col in outlier_cols:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=car_df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()

# # outlier removal if you want to remove based on IQD
# def clip_outliers_iqr(df, column):
#     Q1 = df[column].quantile(0.25)
#     Q3 = df[column].quantile(0.75)
#     IQR = Q3 - Q1
#     lower_bound = Q1 - 1.5 * IQR
#     upper_bound = Q3 + 1.5 * IQR
#     df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)

# # outlier removal for the columns you want 
# columns = ['Price', 'KM', 'HP', 'CC']
# for col in columns:
#     clip_outliers_iqr(car_df, col)

#based on the graph of CC, i decided to cap the values at the 5th and 95th percentiles. 16000 CC is extremely high
car_df['Price'] = car_df['Price'].clip(lower=car_df['Price'].quantile(0.05), upper=car_df['Price'].quantile(0.95))
car_df['KM'] = car_df['KM'].clip(lower=car_df['KM'].quantile(0.05), upper=car_df['KM'].quantile(0.95))

car_df['HP'] = car_df['HP'].clip(lower=car_df['HP'].quantile(0.05), upper=car_df['HP'].quantile(0.95))
car_df['CC'] = car_df['CC'].clip(lower=car_df['CC'].quantile(0.05), upper=car_df['CC'].quantile(0.95))


#Im not going to categorize the color and model, so i will only convert Fuel_type column to numberic format
useful_cols = ['Price','Age_08_04', 'KM', 'Fuel_Type', 'HP','Met_Color' ,'Automatic','Doors','Quarterly_Tax', 'Weight', 'CC']
car_df = pd.get_dummies(car_df[useful_cols], drop_first=True, dtype=int)

#Data transformation
from sklearn.preprocessing import MinMaxScaler, StandardScaler
#back up car_df
df = car_df.copy()

norm_df = (car_df - car_df.mean()) / car_df.std()
# scikit-learn: 
scaler = StandardScaler()
norm_df = pd.DataFrame(scaler.fit_transform(car_df), 
   index=car_df.index, 
   columns=car_df.columns)
# the result of the transformation is a numpy array, we convert it into a dataframe


# Rescaling a data frame using min-max

# pandas:
maxminnorm_df = (car_df - car_df.min()) / (car_df.max() - car_df.min())

# scikit-learn:
scaler = MinMaxScaler()
maxminnorm_df = pd.DataFrame(scaler.fit_transform(car_df), 
   index=car_df.index, 
   columns=car_df.columns)


##Im going to use the data frame after zscore transformation
#70% 15% 15%

from sklearn.model_selection import train_test_split

train_data, temp_data = train_test_split(norm_df, test_size=0.30, random_state=1)
val_data, test_data = train_test_split(temp_data, test_size=0.50, random_state=1)

print("Training set size:", train_data.shape)
print("Validation set size:", val_data.shape)
print("Test set size:", test_data.shape)
#Part3

#import numpy as np
original_car_df = pd.get_dummies(original_car_df[useful_cols], drop_first=True, dtype=int)
summary_stats = original_car_df.describe()
mode_data = original_car_df.mode().iloc[0]
summary_stats.loc['mode'] = mode_data

updated_summary_stats = df.describe()
updated_mode_data = df.mode().iloc[0]
updated_summary_stats.loc['mode'] = updated_mode_data

#if i don't cap the value, i might see 16000 CC here in max value, which shows something wrong with the data

#part3 b
#histplot
plt.figure(figsize=(10, 5))
sns.histplot(original_car_df['Price'], kde=True)
plt.title('Original Distribution of Car Prices')
plt.xlabel('Price')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(10, 5))
sns.histplot(df['Price'], kde=True)
plt.title('Updated Distribution of Car Prices')
plt.xlabel('Price')
plt.ylabel('Frequency')
plt.show()

#box plot
fuel_type_cols = [col for col in df.columns if 'Fuel_Type' in col]
df_melted = df[['Price'] + fuel_type_cols].melt(id_vars='Price', var_name='Fuel_Type', value_name='Value')
df_filtered = df_melted[df_melted['Value'] == 1]

plt.figure(figsize=(10, 5))
sns.boxplot(x='Fuel_Type', y='Price', data=df_filtered)
plt.title('Price Distribution by Fuel Type')
plt.xlabel('Fuel Type')
plt.ylabel('Price')
plt.show()



#Scatterplot
plt.figure(figsize=(10, 5))
sns.scatterplot(x='Age_08_04', y='Price', data=df)
plt.title('Price vs. Age')
plt.xlabel('Age (months)')
plt.ylabel('Price')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x='KM', y='Price', data=df)
plt.title('Price vs. Distance')
plt.xlabel('Distance (KM)')
plt.ylabel('Price')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x='CC', y='Price', data=df)
plt.title('Price vs. CC')
plt.xlabel('CC')
plt.ylabel('Price')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x='HP', y='Price', data=df)
plt.title('Price vs. HP')
plt.xlabel('HP')
plt.ylabel('Price')
plt.show()

#pairplots
sns.pairplot(df, vars=['Price', 'Age_08_04', 'KM', 'HP'])
plt.show()

