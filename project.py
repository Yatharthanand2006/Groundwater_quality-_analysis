import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("C:/Users/admin/Downloads/pythongroundwaterqty_dataset.csv",low_memory=False)
print(df.shape)
print(df.head())
print(df.info())
print(df.describe())

df = df.sample(100000, random_state=42)

# Step 3: Handle missing values
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].median(), inplace=True)
missing_percent=df.isnull().sum()/len(df)*100
print(missing_percent.sort_values(ascending=False))

df = df.dropna(subset=['District'])


#select useful columns
num_cols = df.select_dtypes(include=np.number).columns
print(num_cols)

print(df[num_cols].describe())

#Renaming my columns
df.rename(columns={
    'Amount Of Calcium (UOM:), Scaling Factor:1': 'Calcium',
    'Amount Of Magnesium (UOM:), Scaling Factor:1': 'Magnesium',
    'Amount Of Chloride (UOM:), Scaling Factor:1': 'Chloride',
    'Amount Of Nitrate (UOM:), Scaling Factor:1': 'Nitrate',
    'Amount Of Fluorine (UOM:), Scaling Factor:1': 'Fluorine',
    'Amount Of Hardness Total (UOM:MgCaCO3/L(calciumhardness)), Scaling Factor:1': 'Hardness',
    'Amount Of Potential Of Hydrogen (UOM:pH), Scaling Factor:1': 'pH',
    'Amount Of Electrical Conductivity (UOM:), Scaling Factor:1': 'Conductivity'
}, inplace=True)

selected_cols = [
    'Calcium',
    'Magnesium',
    'Chloride',
    'Nitrate',
    'Fluorine',
    'Hardness',
    'pH',
    'Conductivity'
]


#Variation in pH levels across different states was analyzed
state_ph = df.groupby('State')['pH'].mean().sort_values(ascending=False)
print(state_ph.head())
state_ph.head(10).plot(kind='bar', title="Top States by Average pH")
plt.show()

#Pairwise relationships between variables were visualized.
sns.pairplot(df[['Calcium','Magnesium','Hardness','pH']])
plt.show()


#heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[selected_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Clean Correlation Heatmap")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.show()


#Correlation insights
corr = df[['Calcium','Magnesium','Hardness','pH','Conductivity']].corr()
print(corr['pH'].sort_values())
#pH shows weak correlation with most variables, indicating independence



#Histoggram (pH distribution)
#(The sharp peak indicates low variance in pH values, meaning most samples have similar pH levels.)
df = df[(df['pH'] >= 0) & (df['pH'] <= 14)]
plt.figure()
df['pH'].hist(bins=30)
plt.title("pH Distribution (Cleaned)")
plt.xlabel("pH")
plt.ylabel("Frequency")
plt.show()


#Log transformation was applied to handle skewness and improve visualization of highly spread data.
#data was highly skewed with extreme values, log transformation helped in normalizing the distribution.
plt.figure()
sns.boxplot(x=np.log1p(df['Hardness']))
plt.title("Hardness Distribution (Log Scale)")
plt.xlabel("Log(Hardness)")
plt.show()


#scatterplot
plt.figure()
sns.scatterplot(x=df['Calcium'], y=df['Magnesium'], alpha=0.7)
plt.title("Calcium vs Magnesium")
plt.xlabel("Calcium")
plt.ylabel("Magnesium")
plt.show()

#Outlier detection
Q1 = df[selected_cols].quantile(0.25)
Q3 = df[selected_cols].quantile(0.75)
IQR = Q3 - Q1

outliers = ((df[selected_cols] < (Q1 - 1.5 * IQR)) | (df[selected_cols] > (Q3 + 1.5 * IQR)))
print(outliers.sum())

#machine learning model
# ================================
# MACHINE LEARNING (LINEAR REGRESSION)
# ================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Select Features & Target
X = df[['Calcium', 'Magnesium', 'Chloride', 'Nitrate']]
y = df['pH']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("R2 Score:", r2_score(y_test, pred))

# --------------------------------
# REGRESSION PLOT (IMPORTANT)
# --------------------------------
plt.figure(figsize=(6,6))

# Scatter (Actual vs Predicted)
plt.scatter(y_test, pred, alpha=0.5)

# Ideal line (perfect prediction)
plt.plot([0,14], [0,14], color='red')

plt.xlabel("Actual pH")
plt.ylabel("Predicted pH")
plt.title("Linear Regression (Actual vs Predicted)")
plt.show()
