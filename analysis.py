# === Import Libraries ===
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend to save plots as images
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# === Error Handling for Data Loading ===
try:
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("✅ Dataset loaded successfully.")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

# === Task 1: Data Exploration ===
print("\n📌 First 5 rows of the dataset:")
print(df.head())

print("\n📌 Dataset Info:")
print(df.info())

print("\n📌 Missing Values:")
print(df.isnull().sum())

# Clean data (not needed here, but shown for completeness)
df = df.dropna()

# === Task 2: Basic Data Analysis ===
print("\n📊 Summary Statistics:")
print(df.describe())

print("\n📊 Average Measurements per Species:")
grouped = df.groupby('species').mean()
print(grouped)

# === Task 3: Data Visualization ===
sns.set(style="whitegrid")

# 1️⃣ Line Chart: Sepal Length Over Sample Index
df['index'] = range(len(df))
plt.figure(figsize=(8, 4))
plt.plot(df['index'], df['sepal length (cm)'], label='Sepal Length', color='blue')
plt.title('Sepal Length Over Samples')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.savefig('line_chart_sepal_length.png')

# 2️⃣ Bar Chart: Average Petal Length per Species
plt.figure(figsize=(6, 4))
grouped['petal length (cm)'].plot(kind='bar', color='coral')
plt.title('Average Petal Length per Species')
plt.ylabel('Petal Length (cm)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('bar_chart_petal_length.png')

# 3️⃣ Histogram: Distribution of Sepal Width
plt.figure(figsize=(6, 4))
plt.hist(df['sepal width (cm)'], bins=10, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('histogram_sepal_width.png')

# 4️⃣ Scatter Plot: Sepal vs Petal Length
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title('Sepal vs Petal Length by Species')
plt.tight_layout()
plt.savefig('scatterplot_sepal_vs_petal.png')

# === Observations ===
print("\n🧠 Observations:")
print("- Setosa species has the shortest petals and widest sepals.")
print("- Virginica species has the longest petals and sepals.")
print("- Sepal length and petal length show a positive correlation.")
print("- Petal length varies significantly across species.")

print("\n✅ All plots saved successfully. Check your folder for PNG files.")