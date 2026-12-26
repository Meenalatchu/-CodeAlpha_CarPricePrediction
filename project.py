# -*- coding: utf-8 -*-

# %% [markdown]
# # Task 3 — Car Price Prediction with Machine Learning
# **CodeAlpha Data Science Internship | Supervised regression**
# 
# ## Objective
# Predict a passenger car's selling price from model name, manufacturing year, present price, distance driven, fuel type, seller type, transmission and owner count.
# 
# The supplied file includes both passenger cars and motorbikes/scooters. To match the assignment, the model will use only passenger-car records. The file has no separate horsepower, fuel economy (mileage), or brand-goodwill score columns; we will not fabricate them. Distance driven is available, and manufacturer is derived from the model names as a simple categorical feature, not a quantitative goodwill score.
# 
# **Units:** The CSV does not explicitly define the currency scale. In the common interpretation of these values, prices are in INR lakh (1 lakh = 100,000 rupees). Treat all numerical price errors and predictions in the original dataset's price units unless the source confirms the scale.
# 
# **Run:** Extract the ZIP and open this notebook from the project folder. In Colab, upload the notebook and car data.csv. Run all cells in order.

# %% [markdown]
# ## Step 1 — Import libraries\nPandas and NumPy enable analysis and feature engineering. Scikit-learn provides train/test splitting, preprocessing, validation, and regression models. Matplotlib is used for visual evaluation.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Make charts readable and reproducible.
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 110, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'font.size': 10})
DATA = Path('data')
OUT = Path('outputs')
OUT.mkdir(exist_ok=True)

def load_csv(filename):
    # The ZIP contains a data folder. Colab users may upload CSV files
    # into the notebook's working folder instead.
    path = DATA / filename
    return pd.read_csv(path if path.exists() else Path(filename))

def finish_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160, bbox_inches='tight')
    plt.show()
    plt.close(fig)

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
SEED=42

# %% [markdown]
# ## Step 2 — Load and inspect the data\nCheck available columns, summary statistics, missing values and duplicates. Selling_Price is the numerical target; everything used as an input must be known without knowing the sale outcome.

# %%
raw=load_csv('car data.csv')
raw.columns=raw.columns.str.strip()
print('Original data shape:',raw.shape)
print(raw.head().to_string(index=False))
print('Missing values:')
print(raw.isna().sum().to_string())
print('Exact duplicate rows:',raw.duplicated().sum())
print(raw.describe().round(2).to_string())

# %% [markdown]
# ## Step 3 — Clean and filter passenger cars
# Normalize model names and manually map the passenger-car models present in the supplied dataset to their manufacturer. Records not in this explicit mapping are excluded because they are two-wheelers. This mapping is based on the names in this particular file, not row positions. Update the mapping if adding new car models.
# 
# Convert numeric fields, remove unusable targets and impossible values, and remove exact duplicates before splitting. Predictor imputation later is performed inside the ML pipeline.

# %%
manufacturer_models={
    'Maruti Suzuki': ['ritz','sx4','ciaz','wagon r','swift','vitara brezza',
                      's cross','alto 800','ertiga','dzire','alto k10','ignis',
                      '800','baleno','omni'],
    'Toyota': ['fortuner','innova','corolla altis','etios cross','etios g',
               'etios liva','corolla','etios gd','camry','land cruiser'],
    'Hyundai': ['i20','grand i10','i10','eon','xcent','elantra','creta','verna'],
    'Honda': ['city','brio','amaze','jazz']
}
brand_map={model:brand for brand,model_list in manufacturer_models.items() for model in model_list}

def normalize_names(s):
    return s.astype('string').str.lower().str.strip().str.replace(r'\s+',' ',regex=True)

df=raw.copy()
df['Car_Name']=normalize_names(df['Car_Name'])
for c in ['Fuel_Type','Selling_type','Transmission']:
    df[c]=df[c].astype('string').str.strip()
nums=['Year','Selling_Price','Present_Price','Driven_kms','Owner']
df[nums]=df[nums].apply(pd.to_numeric,errors='coerce')
is_car=df['Car_Name'].isin(brand_map)
print('Excluded non-passenger-car rows:',int((~is_car).sum()))
df=df.loc[is_car].copy()
before=len(df)
df=df.dropna(subset=['Selling_Price'])
df=df[df['Selling_Price'].gt(0) &
      (df['Present_Price'].gt(0)|df['Present_Price'].isna()) &
      (df['Driven_kms'].ge(0)|df['Driven_kms'].isna()) &
      (df['Owner'].ge(0)|df['Owner'].isna())]
df=df.drop_duplicates().reset_index(drop=True)
print('Other invalid or duplicate passenger-car rows removed:',before-len(df))
print('Clean passenger-car rows:',len(df))
print('Model names:',df['Car_Name'].nunique())
print(df.head().to_string(index=False))

# %% [markdown]
# ## Step 4 — Explore relationships
# Use a histogram for the selling-price distribution, a scatter plot for the relationship between present and selling price, and charts for model year and fuel type. Correlation describes a linear association, not causation. These plots help us understand which available features may be informative.

# %%
fig,axes=plt.subplots(2,2,figsize=(10.5,8))
axes[0,0].hist(df['Selling_Price'],bins=15,color='#337b9e',edgecolor='white')
axes[0,0].set(title='Distribution of selling price',xlabel='Selling price (dataset units)',ylabel='Cars')
axes[0,1].scatter(df['Present_Price'],df['Selling_Price'],color='#307d77',alpha=.72)
axes[0,1].set(title='Present price vs. selling price',xlabel='Present price (dataset units)',ylabel='Selling price (dataset units)')
axes[1,0].scatter(df['Year'],df['Selling_Price'],color='#b46b35',alpha=.65)
axes[1,0].set(title='Manufacturing year vs. selling price',xlabel='Manufacturing year',ylabel='Selling price (dataset units)')
fuel_order=sorted(df['Fuel_Type'].dropna().unique())
boxes=axes[1,1].boxplot([df.loc[df['Fuel_Type']==f,'Selling_Price'] for f in fuel_order],
                         tick_labels=fuel_order,patch_artist=True)
for patch in boxes['boxes']: patch.set_facecolor('#83b4ca')
axes[1,1].set(title='Selling price by fuel type',ylabel='Selling price (dataset units)')
finish_plot(fig,'vehicle_eda.png')
corr=df[nums].corr()['Selling_Price'].sort_values(ascending=False)
print('Numerical correlations with selling price:')
print(corr.round(3).to_string())

# %% [markdown]
# ## Step 5 — Engineer features and split the data
# Derive Brand from Car_Name and use log(1 + Driven_kms) to compress a right-skewed mileage scale (kilometres driven, not fuel economy). Keep the manufacturing year as a predictor: the CSV does not supply an observation/listing year, so actual vehicle age cannot be derived reliably. Do not use Selling_Price in feature engineering.
# 
# Split the passenger-car records into 80% training and 20% testing. The test data are reserved for evaluation after selecting a model.

# %%
numeric_features=['Year','Present_Price','Log_Driven_kms','Owner']
categorical_features=['Car_Name','Brand','Fuel_Type','Selling_type','Transmission']
input_features=['Car_Name','Brand','Year','Present_Price','Log_Driven_kms',
                'Fuel_Type','Selling_type','Transmission','Owner']

def engineer_features(table):
    t=table.copy()
    t['Car_Name']=normalize_names(t['Car_Name'])
    t['Brand']=t['Car_Name'].map(brand_map).fillna('Unknown')
    t['Log_Driven_kms']=np.log1p(t['Driven_kms'])
    return t[input_features]

X=engineer_features(df)
y=df['Selling_Price']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=SEED)
print('Features used:',input_features)
print('Training rows:',len(X_train),'| Test rows:',len(X_test))
print('Cars per manufacturer:')
print(X['Brand'].value_counts().to_string())

# %% [markdown]
# ## Step 6 — Build preprocessing and regression pipelines
# For numeric variables, use median imputation and standardization. For categorical variables, use the most frequent value for missing data and one-hot encoding. One-hot encoding turns categories into indicator columns instead of imposing an arbitrary order. Unknown categories are ignored safely, though they can reduce reliability.
# 
# The ColumnTransformer is fitted within each pipeline, which prevents information from the validation or test set leaking into preprocessing. Compare a median-price baseline, Ridge (regularized linear regression), Random Forest (ensemble of trees) and Gradient Boosting (sequential trees). Evaluate them with five-fold cross-validation on the training data. Select the candidate with the lowest mean validation MAE.

# %%
def make_preprocessor():
    numeric_pipe=Pipeline([('impute',SimpleImputer(strategy='median')),
                           ('scale',StandardScaler())])
    category_pipe=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                            ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    return ColumnTransformer([('numeric',numeric_pipe,numeric_features),
                              ('categorical',category_pipe,categorical_features)])

estimators={
    'Median baseline':DummyRegressor(strategy='median'),
    'Ridge regression':Ridge(alpha=1.0),
    'Random forest':RandomForestRegressor(n_estimators=200,min_samples_leaf=2,random_state=SEED),
    'Gradient boosting':GradientBoostingRegressor(n_estimators=150,learning_rate=.05,
                                                   max_depth=2,random_state=SEED)
}
models={name:Pipeline([('prepare',make_preprocessor()),('regressor',est)])
        for name,est in estimators.items()}
cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
cv_rows=[]
for name,model in models.items():
    mae=-cross_val_score(model,X_train,y_train,cv=cv,scoring='neg_mean_absolute_error')
    cv_rows.append({'Model':name,'Mean CV MAE':mae.mean(),'CV std':mae.std()})
comparison=pd.DataFrame(cv_rows).sort_values('Mean CV MAE',kind='stable')
print(comparison.round(3).to_string(index=False))
comparison.to_csv(OUT/'validation_results.csv',index=False)
best_name=comparison.iloc[0]['Model']
best_model=models[best_name].fit(X_train,y_train)
print('Selected model:',best_name)

# %% [markdown]
# ## Step 7 — Evaluate on the held-out test set
# - **MAE (Mean Absolute Error):** average absolute error in the dataset's price units; smaller is better.
# - **RMSE (Root Mean Squared Error):** penalizes large mistakes more strongly; smaller is better.
# - **R² (coefficient of determination):** how much better the predictions are than a constant test-mean predictor, on the squared-error scale. 1 is perfect; 0 is the constant test-mean benchmark; negative values are possible.
# 
# Compare against a simple training-median baseline. Absolute error is not a classification error, and R² is not an accuracy percentage. Do not use these test scores to select the model.

# %%
pred=best_model.predict(X_test)
baseline=models['Median baseline'].fit(X_train,y_train).predict(X_test)

def metrics(actual,predicted):
    return {'MAE':mean_absolute_error(actual,predicted),
            'RMSE':np.sqrt(mean_squared_error(actual,predicted)),
            'R2':r2_score(actual,predicted)}

test_metrics=metrics(y_test,pred)
evaluation=pd.DataFrame([{'Model':best_name,**test_metrics},
                         {'Model':'Median baseline',**metrics(y_test,baseline)}])
print(evaluation.round(3).to_string(index=False))
evaluation.to_csv(OUT/'test_metrics.csv',index=False)
results=pd.DataFrame({'Car_Name':X_test['Car_Name'].to_numpy(),
                      'Actual':y_test.to_numpy(),'Predicted':pred})
results['Absolute_Error']=(results['Actual']-results['Predicted']).abs()
results.to_csv(OUT/'test_predictions.csv',index=False)
print('Largest held-out errors:')
print(results.nlargest(5,'Absolute_Error').round(2).to_string(index=False))

# %% [markdown]
# ## Step 8 — Visualize prediction performance
# An ideal actual-versus-predicted chart places observations on the dashed 45-degree line. A residual is actual minus predicted price; positive residuals indicate underprediction. Inspect variation around zero rather than relying on one metric.

# %%
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
low=min(y_test.min(),pred.min())
high=max(y_test.max(),pred.max())
axes[0].scatter(y_test,pred,color='#287e9a',alpha=.8)
axes[0].plot([low,high],[low,high],'--',color='#925c45',label='Perfect prediction')
axes[0].set(title='Actual vs. predicted',xlabel='Actual price (dataset units)',
            ylabel='Predicted price (dataset units)')
axes[0].legend()
axes[1].scatter(pred,y_test.to_numpy()-pred,color='#387d70',alpha=.8)
axes[1].axhline(0,color='#925c45',linestyle='--')
axes[1].set(title='Prediction residuals',xlabel='Predicted price (dataset units)',
            ylabel='Actual − predicted (dataset units)')
finish_plot(fig,'prediction_performance.png')

# %% [markdown]
# ## Step 9 — Predict the price of an example car
# Enter values consistent with the dataset. The example is a hypothetical historical-style Ciaz with a 2017 manufacturing year. Transform the model name and driven kilometres exactly as for the training data, then use the selected fitted pipeline. The price from this old dataset is not a current market valuation.

# %%
new_car=pd.DataFrame([{'Car_Name':'ciaz','Year':2017,'Present_Price':9.85,
                       'Driven_kms':20000,'Fuel_Type':'Petrol','Selling_type':'Dealer',
                       'Transmission':'Manual','Owner':0}])
example_price=float(best_model.predict(engineer_features(new_car))[0])
print(new_car.to_string(index=False))
print(f'Predicted selling price: {example_price:.2f} dataset price units')
print('If the original price scale is INR lakh, this corresponds to about INR',
      f'{example_price*100000:,.0f}.')

# %% [markdown]
# ## Step 10 — Conclusion and limitations
# The chosen ML model uses available characteristics to estimate a car's historical sale price. Evaluate it relative to the median-price baseline and inspect large errors. Present price, model year, manufacturer/model and usage information can help with estimation. The relationship between these predictors and price is predictive, not proof of causation.
# 
# Because this dataset is small and old, results may not generalize to other brands, locations, vehicle conditions or today's market. Missing predictors include horsepower, fuel economy, condition, location, and sale date. A production valuation system would need more recent, representative, verified market data and validation across time and new models.
# 
# **What to explain in a viva:** Classification vs. regression; one-hot encoding; why data leakage must be avoided; how MAE, RMSE and R² differ; why price predictions from historical data should not be treated as current valuations.

# %%
print(f'Selected model: {best_name}')
print(f'Held-out MAE: {test_metrics["MAE"]:.3f}; RMSE: {test_metrics["RMSE"]:.3f}; R²: {test_metrics["R2"]:.3f}')
print(f'Sample predicted price: {example_price:.2f} original units.')
print('Saved charts, validation and held-out prediction tables in outputs/.')
