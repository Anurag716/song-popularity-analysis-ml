import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ====================================================
# 1. LOAD DATA
# ====================================================
df = pd.read_csv("C:/Users/DELL/OneDrive/Desktop/Analytics project/spotify.csv")

print("\n--- DATA PREVIEW ---")
print(df.head())

print("\n--- DATASET INFO ---")
df.info()

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE COUNT ---")
print(df.duplicated().sum())

# ====================================================
# 2. BASIC CLEANING
# ====================================================
df = df.drop(columns=['Unnamed: 0'])
df = df.drop_duplicates()

df['explicit'] = df['explicit'].astype(int)

print("\n--- UNIQUE COUNTS ---")
print("Genres  :", df['track_genre'].nunique())
print("Artists :", df['artists'].nunique())
print("Albums  :", df['album_name'].nunique())
print("Tracks  :", df['track_name'].nunique())

# ====================================================
# 3. HANDLE MISSING VALUES
# ====================================================
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after treatment:")
print(df.isnull().sum())

# ====================================================
# 4. OUTLIER REMOVAL (IQR METHOD)
# ====================================================
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

# Visualization 
plt.figure(figsize=(12,6))
sns.boxplot(data=df[num_cols])
plt.title("Outlier Detection Using Boxplot")
plt.xlabel("Numerical Features")
plt.ylabel("Value")
plt.xticks(rotation=45)
plt.show()


print("\nShape after outlier removal:", df.shape)

# ====================================================
# 5. DROP HIGH-CARDINALITY & ID COLUMNS
# ====================================================
df = df.drop(columns=['artists', 'album_name', 'track_name', 'track_id'], errors='ignore')

# ====================================================
# 6. ENCODING
# ====================================================
df_encoded = pd.get_dummies(df, columns=['track_genre'], drop_first=True)
print("\nEncoded dataset shape:", df_encoded.shape)

# ====================================================
# 7. FEATURE SCALING
# ====================================================
num_cols_encoded = df_encoded.select_dtypes(include=np.number).columns

scaler = StandardScaler()
df_encoded[num_cols_encoded] = scaler.fit_transform(df_encoded[num_cols_encoded])

# ====================================================
# 8. MODEL DEVELOPMENT
# ====================================================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

X = df_encoded.drop('popularity', axis=1)
y = df_encoded['popularity']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_lr = lr.predict(X_test)

# ---- Decision Tree Regressor
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_dt = dt.predict(X_test)

# ---- KNN Regressor
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
y_knn = knn.predict(X_test)


print("\n--- MODEL PERFORMANCE (R2 SCORE) ---")
print("Linear Regression :", r2_score(y_test, y_lr))
print("Decision Tree    :", r2_score(y_test, y_dt))
print("KNN Regressor    :", r2_score(y_test, y_knn))

# ====================================================
# 9. VISUALIZATION
# ====================================================

# Popularity Distribution
plt.figure(figsize=(8,5))
plt.hist(df['popularity'], bins=30, color='skyblue', edgecolor='black')
plt.title("Distribution of Song Popularity")
plt.xlabel("Popularity")
plt.ylabel("Number of Songs")
plt.show()

# Top 10 Genres
plt.figure(figsize=(10,6))
sns.countplot(
    y='track_genre',
    data=df,
    order=df['track_genre'].value_counts().head(10).index,
    palette='viridis'
)
plt.title("Top 10 Genres by Number of Songs")
plt.xlabel("Count")
plt.ylabel("Genre")
plt.show()

# Energy vs Popularity
plt.figure(figsize=(8,5))
sns.scatterplot(x='energy', y='popularity', data=df, color='orange')
plt.title("Energy vs Popularity")
plt.xlabel("Energy")
plt.ylabel("Popularity")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df[num_cols].corr(), cmap='coolwarm')
plt.title("Correlation Between Audio Features")
plt.show()

# ====================================================
# COLUMN + LINE CHART (ACTUAL vs PREDICTED)
# ====================================================

sample_size = 30

sample_df = pd.DataFrame({
    'Actual Popularity': y_test[:sample_size].values,
    'Predicted Popularity': y_knn[:sample_size]})

plt.figure(figsize=(12,6))

plt.bar(
    range(sample_size),
    sample_df['Actual Popularity'],
    color='skyblue',
    label='Actual Popularity')

plt.plot(
    range(sample_size),
    sample_df['Predicted Popularity'],
    color='red',
    marker='o',
    linewidth=2,
    label='Predicted Popularity (KNN)'
)

plt.title("Actual vs Predicted Popularity (KNN Regressor)")
plt.xlabel("Sample Index")
plt.ylabel("Popularity")
plt.legend()
plt.show()
