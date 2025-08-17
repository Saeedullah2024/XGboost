import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV , train_test_split , cross_val_score 
from xgboost import XGBRegressor , plot_importance
import seaborn as sns
import warnings
from sklearn.metrics import accuracy_score , r2_score , mean_squared_log_error
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt 
warnings.filterwarnings('ignore')

data = fetch_openml(name="house_prices" , as_frame=True)
df = data.frame

df = pd.DataFrame(df)

# print(df.isnull().sum())
# print(df.describe())
#print(df.info())
df = df.drop("LotFrontage" , axis=1)
df_data = df.select_dtypes(include=["int64" , "float64"])
#print(df_data.info())

X = df_data.drop("SalePrice" , axis=1) #Feature
y = df_data["SalePrice"] #Target

# print(X.shape)
# print(y.shape)

X_train , X_test , y_train , y_test = train_test_split(X , y , train_size=0.80 , random_state=42)

#----------------This is How we calculate Best Cross-Validation---------------
cv_value = [2,3,4,5,6,7,8,9,10]
best_cv = 4
best_score = 0.87
# for cv in cv_value:
#     scores = cross_val_score(XGBRegressor(use_label_encoder=False, eval_metric='logloss') , X , y , cv=cv)
#     mean_score = np.mean(scores)
#     print(f"Cv={cv} Accuracy={mean_score:.2f}")
    
#     if mean_score > best_score:
#         best_score = mean_score
#         best_cv = cv
# print(f"Best CV is {best_cv} , Its Score is {best_score:.2f}")

#---------------HYPER PARAMETER TUNNING---------------------------------------
params = {
    "max_depth":    [4, 5, 6],
    "n_estimators": [500, 600, 700],
    "learning_rate": [0.01, 0.015]
}
Grid = GridSearchCV(
    XGBRegressor(eval_metric='rmsle'),
    cv=best_cv,
    param_grid=params,
    scoring="neg_mean_squared_log_error"
)
Grid.fit(X_train , y_train)
best_model = Grid.best_estimator_
score = Grid.best_score_
y_predict = best_model.predict(X_test)
accscore = r2_score(y_predict , y_test)
# print(f"Grid Score is {score:.2f}")
print(f"Best Model Score is {accscore*100:.2f}%")

msle = mean_squared_log_error(y_predict , y_test)
rmse = np.sqrt(msle)
print(f"MEAN SQARED LOG ERROR IS {rmse:.2f}")
#-------------PLOT FOR FEATURES SIGNIFINCANCE-------------
plt.style.use('fivethirtyeight')
plt.rcParams.update({'font.size': 16})

fig, ax = plt.subplots(figsize=(12,6))
plot_importance(best_model, max_num_features=8, ax=ax)
plt.show()
