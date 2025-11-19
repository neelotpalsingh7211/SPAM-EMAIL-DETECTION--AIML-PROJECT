#1. Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

#2. Load the Dataset
mail_df = pd.read_csv('mail_data.csv', encoding='latin-1')

#3. Data Preprocessing
# Rename columns if needed
mail_df = mail_df.rename(columns={mail_df.columns[0]: 'Category', mail_df.columns[1]: 'Message'})

# Encode target: spam=1, ham=0
mail_df['Category'] = mail_df['Category'].map({'ham': 0, 'spam': 1})
mail_df = mail_df.dropna(subset=['Message', 'Category'])

# Split features and labels
X = mail_df['Message']
y = mail_df['Category']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

#4. Model Training and Results
# SVM model with linear kernel
model = SVC(kernel='linear')
model.fit(X_train_features, y_train)

# Prediction and Evaluation
y_pred = model.predict(X_test_features)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))

#5. Visualization
#Confusion matrix and performance plot:
# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.tight_layout()
plt.show()

# Extract metrics from classification report
report = classification_report(y_test, y_pred, output_dict=True)
metrics = ['precision', 'recall', 'f1-score']
categories = ['0', '1']  # 0: ham, 1: spam

plt.figure(figsize=(8,4))
for metric in metrics:
    plt.bar(metric, report['1'][metric], color='blue', alpha=0.6, label='Spam' if metric=='precision' else "")
    plt.bar(metric, report['0'][metric], color='green', alpha=0.6, label='Ham' if metric=='precision' else "")
plt.title('Spam Detection Performance (SVM)')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.legend(['Spam', 'Ham'])
plt.tight_layout()
plt.show()