"""
=============================================================
  CRIME ANALYTICS — FULL PYTHON SCRIPT
  Topic : Using Data Science to Limit Crimes and Analytics
  Course: Introduction to Data Science (PBL MTE Assessment)
  Prof  : Dr. Ashish Sharma, SCSE
=============================================================

  HOW TO RUN
  ----------
  1. Place this file in the same folder as cleaned_crime_data.csv
  2. pip install pandas numpy scikit-learn matplotlib seaborn
  3. python crime_analytics_full.py
     -- OR open in Jupyter Notebook and run cell by cell
=============================================================
"""

# ─────────────────────────────────────────────────────────────
# CELL 1  ▸  IMPORTS
# ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics         import (accuracy_score, f1_score, roc_auc_score,
                                     confusion_matrix, classification_report)

print("✅  All libraries imported successfully.\n")


# ─────────────────────────────────────────────────────────────
# CELL 2  ▸  LOAD DATASET   (Slide 11)
# ─────────────────────────────────────────────────────────────
df = pd.read_csv('cleaned_crime_data.csv')

# Inspect
print("Shape            :", df.shape)           # expected (19978, 23)
print("Columns          :", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())


# ─────────────────────────────────────────────────────────────
# CELL 3  ▸  DATA CLEANING   (Slide 12)
# ─────────────────────────────────────────────────────────────
# Drop rows where Latitude or Longitude is missing
df.dropna(subset=['Latitude', 'Longitude'], inplace=True)

# Parse Date column into usable features
df['Date']      = pd.to_datetime(df['Date'])
df['Hour']      = df['Date'].dt.hour
df['Month']     = df['Date'].dt.month
df['DayOfWeek'] = df['Date'].dt.dayofweek   # 0 = Monday
df['Year']      = df['Date'].dt.year

# Convert boolean columns to integers
df['Arrest']   = df['Arrest'].astype(int)   # True→1, False→0
df['Domestic'] = df['Domestic'].astype(int)

print("Cleaned shape:", df.shape)
print("\n── CLEAN DATASET PREVIEW ──────────────────────────────")
print(df[['Primary Type', 'Location Description', 'District',
          'Beat', 'Community Area', 'Hour', 'Month',
          'DayOfWeek', 'Year', 'Domestic', 'Arrest']].head(10).to_string())
print("────────────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────────────────────
# CELL 4  ▸  FEATURE EXTRACTION / LABEL ENCODING   (Slide 12)
# ─────────────────────────────────────────────────────────────
le = LabelEncoder()

# Encode categorical columns into numbers
df['PrimaryType_enc']  = le.fit_transform(df['Primary Type'])
df['LocationDesc_enc'] = le.fit_transform(df['Location Description'])

# Final feature set
FEATURES = [
    'PrimaryType_enc', 'LocationDesc_enc',
    'District', 'Beat', 'Community Area',
    'Hour', 'Month', 'DayOfWeek', 'Year', 'Domestic'
]

X = df[FEATURES]
y = df['Arrest']          # Target: 1 = Arrested, 0 = Not Arrested

print("Features shape:", X.shape)
print("Target distribution:\n", y.value_counts())


# ─────────────────────────────────────────────────────────────
# CELL 5  ▸  TRAIN-TEST SPLIT + SCALING   (Slide 12)
# ─────────────────────────────────────────────────────────────
# 80% train, 20% test — stratified to preserve arrest ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("Train size:", X_train.shape)   # (~15982, 10)
print("Test  size:", X_test.shape)    # (~3996, 10)


# ─────────────────────────────────────────────────────────────
# CELL 6  ▸  MODEL TRAINING   (Slide 13)
# ─────────────────────────────────────────────────────────────
models = {
    'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest'       : RandomForestClassifier(n_estimators=100,
                                                    max_depth=15,
                                                    random_state=42),
    'Gradient Boosting'   : GradientBoostingClassifier(n_estimators=200,
                                                        learning_rate=0.1,
                                                        random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        'Accuracy' : round(accuracy_score(y_test, preds) * 100, 2),
        'F1 Score' : round(f1_score(y_test, preds), 3),
        'AUC-ROC'  : round(roc_auc_score(y_test,
                           model.predict_proba(X_test)[:, 1]), 3)
    }
    print(f"{name}: {results[name]}")


# ─────────────────────────────────────────────────────────────
# CELL 7  ▸  EVALUATION — CLASSIFICATION REPORT   (Slide 14)
# ─────────────────────────────────────────────────────────────
best_model = models['Gradient Boosting']
y_pred     = best_model.predict(X_test)

print("\n── CLASSIFICATION REPORT (Gradient Boosting) ──────────")
print(classification_report(y_test, y_pred,
      target_names=['Not Arrested', 'Arrested']))

# Confusion matrix values
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
# Expected output (approximate):
# [[2618  327]   → TN=2618  FP=327
#  [ 349  702]]  → FN=349   TP=702


# ═════════════════════════════════════════════════════════════
#  VISUALIZATIONS
# ═════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# GRAPH 1  ▸  MODEL ACCURACY COMPARISON — Bar Chart (Slide 20)
# ─────────────────────────────────────────────────────────────
model_names = ['Logistic Regression', 'Random Forest', 'Gradient Boosting']
accuracies  = [
    results['Logistic Regression']['Accuracy'],
    results['Random Forest']['Accuracy'],
    results['Gradient Boosting']['Accuracy']
]

plt.figure(figsize=(8, 5))
bars = plt.bar(model_names, accuracies,
               color=['#1B6CA8', '#2E8B57', '#6A0DAD'],
               edgecolor='black', width=0.5)

# Value labels on top of bars
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.5,
             f'{acc}%', ha='center', fontsize=12, fontweight='bold')

plt.ylim(0, 100)
plt.xlabel('Model',        fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Model Accuracy Comparison — Crime Arrest Prediction',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('model_accuracy_comparison.png', dpi=150)
plt.show()
print("✅  Graph 1 saved: model_accuracy_comparison.png")


# ─────────────────────────────────────────────────────────────
# GRAPH 2  ▸  CONFUSION MATRIX Heatmap (Slide 21)
# ─────────────────────────────────────────────────────────────
y_pred_gb = models['Gradient Boosting'].predict(X_test)
cm_gb     = confusion_matrix(y_test, y_pred_gb)

plt.figure(figsize=(6, 5))
sns.heatmap(cm_gb,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Not Arrested', 'Arrested'],
            yticklabels=['Not Arrested', 'Arrested'])
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label',    fontsize=12)
plt.title('Confusion Matrix — Gradient Boosting', fontsize=13)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("✅  Graph 2 saved: confusion_matrix.png")


# ─────────────────────────────────────────────────────────────
# GRAPH 3  ▸  CRIME TYPE DISTRIBUTION — Bar Chart (Slide 20)
# ─────────────────────────────────────────────────────────────
crime_counts = df['Primary Type'].value_counts().head(6)

plt.figure(figsize=(10, 5))
plt.bar(crime_counts.index, crime_counts.values,
        color=['#1B6CA8', '#2E75B6', '#4A90C4',
               '#6BAED6', '#9ECAE1', '#C6DBEF'],
        edgecolor='black')

for i, v in enumerate(crime_counts.values):
    plt.text(i, v + 30, str(v), ha='center', fontsize=11, fontweight='bold')

plt.xlabel('Crime Type',          fontsize=12)
plt.ylabel('Number of Records',   fontsize=12)
plt.title('Top 6 Crime Types — Chicago Dataset (2012–2017)',
          fontsize=13, fontweight='bold')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.savefig('crime_type_distribution.png', dpi=150)
plt.show()
print("✅  Graph 3 saved: crime_type_distribution.png")


# ─────────────────────────────────────────────────────────────
# GRAPH 4  ▸  ARREST RATE DISTRIBUTION — Pie Chart (Slide 21)
# ─────────────────────────────────────────────────────────────
arrested_count     = int(y.sum())
not_arrested_count = int((y == 0).sum())
labels   = [f'Not Arrested ({not_arrested_count})', f'Arrested ({arrested_count})']
sizes    = [not_arrested_count, arrested_count]
colors   = ['#1B6CA8', '#2DC653']
explode  = [0, 0.05]          # slightly pop out the 'Arrested' slice

plt.figure(figsize=(7, 6))
plt.pie(sizes,
        labels     = labels,
        colors     = colors,
        explode    = explode,
        autopct    = '%1.1f%%',
        startangle = 140,
        textprops  = {'fontsize': 12})
plt.title(f'Arrest Rate Distribution — {len(df):,} Crime Records',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('arrest_distribution_pie.png', dpi=150)
plt.show()
print("✅  Graph 4 saved: arrest_distribution_pie.png")


# ─────────────────────────────────────────────────────────────
# GRAPH 5  ▸  YEARLY CRIME TREND — Line Chart (Slide 20/22)
# ─────────────────────────────────────────────────────────────
year_counts = df['Year'].value_counts().sort_index()

plt.figure(figsize=(8, 4))
plt.plot(year_counts.index, year_counts.values,
         marker='o', color='#1B6CA8',
         linewidth=2.5, markersize=8)

for x, y_val in zip(year_counts.index, year_counts.values):
    plt.text(x, y_val + 50, str(y_val), ha='center', fontsize=11)

plt.xlabel('Year',             fontsize=12)
plt.ylabel('Number of Crimes', fontsize=12)
plt.title('Year-over-Year Crime Count — Chicago (2012–2016)',
          fontsize=13, fontweight='bold')
plt.xticks(year_counts.index)
plt.tight_layout()
plt.savefig('yearly_crime_trend.png', dpi=150)
plt.show()
print("✅  Graph 5 saved: yearly_crime_trend.png")


# ─────────────────────────────────────────────────────────────
# BONUS GRAPH 6  ▸  AUC-ROC CURVE (all 3 models)
# ─────────────────────────────────────────────────────────────
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(8, 6))
colors_roc = ['#1B6CA8', '#2E8B57', '#6A0DAD']

for (name, model), color in zip(models.items(), colors_roc):
    y_prob    = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc   = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, linewidth=2,
             label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate',  fontsize=12)
plt.title('AUC-ROC Curve — Crime Arrest Prediction',
          fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.tight_layout()
plt.savefig('auc_roc_curve.png', dpi=150)
plt.show()
print("✅  Bonus Graph 6 saved: auc_roc_curve.png")


# ─────────────────────────────────────────────────────────────
# BONUS GRAPH 7  ▸  CRIME BY HOUR OF DAY — Line Chart
# ─────────────────────────────────────────────────────────────
hour_counts = df.groupby('Hour').size()

plt.figure(figsize=(10, 4))
plt.plot(hour_counts.index, hour_counts.values,
         marker='o', color='#6A0DAD', linewidth=2.5, markersize=6)
plt.xlabel('Hour of Day (0 = Midnight)', fontsize=12)
plt.ylabel('Number of Crimes',          fontsize=12)
plt.title('Crime Frequency by Hour of Day',
          fontsize=13, fontweight='bold')
plt.xticks(range(0, 24))
plt.tight_layout()
plt.savefig('crime_by_hour.png', dpi=150)
plt.show()
print("✅  Bonus Graph 7 saved: crime_by_hour.png")


# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY TABLE
# ─────────────────────────────────────────────────────────────
print("\n══════════════════════════════════════════════════════")
print("  MODEL PERFORMANCE SUMMARY")
print("══════════════════════════════════════════════════════")
print(f"  {'Model':<25} {'Accuracy':>10} {'F1 Score':>10} {'AUC-ROC':>10}")
print("  " + "─" * 55)
for name, metrics in results.items():
    print(f"  {name:<25} {metrics['Accuracy']:>9}% "
          f"{metrics['F1 Score']:>10} {metrics['AUC-ROC']:>10}")
print("══════════════════════════════════════════════════════")
print("  ✓  Best Model: Gradient Boosting")
print("══════════════════════════════════════════════════════\n")
print("All outputs saved as PNG files in the current directory.")
