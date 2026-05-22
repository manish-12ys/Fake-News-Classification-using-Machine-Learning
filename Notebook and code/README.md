# code breakdown

### 1. Installing Dependencies

First, some dependencies are installed, including specific models and the spaCy library for NLP tasks.

```python
#!pip install https://github.com/explosion/spacy-models/releases/download/de_core_news_lg-3.2.0/de_core_news_lg-3.2.0-py3-none-any.whl
#!pip install spacy
#!python -m spacy download en_core_web_lg
```

### 2. Importing Libraries

Necessary libraries for machine learning, data manipulation, visualization, and NLP are imported.

```python
import gensim.downloader as api
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from matplotlib import pyplot as plt
import seaborn as sn
import spacy
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import time
```

### 3. Loading Models

Pre-trained word embeddings and a spaCy model are loaded.

```python
wv = api.load('word2vec-google-news-300')
nlp = spacy.load("en_core_web_lg")
```

### 4. Reading and Preprocessing Data

The dataset is read, and NaN values are removed. The text data is vectorized using Word2Vec and spaCy.

```python
df = pd.read_csv("/content/Fake News Classification using Machine Learning/Training Dataset/Training.csv")
df['label_num'] = df['label'].map({'Fake': 0, 'Real': 1})
df = df.dropna()
df.to_csv('Training2.csv', index=False)

def preprocess_and_vectorize(text):
    doc = nlp(text)
    filtered_tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return wv.get_mean_vector(filtered_tokens)

df['vector'] = df['Text'].apply(preprocess_and_vectorize)
```

### 5. Splitting Data

The dataset is split into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    df.vector.values, df.label_num, test_size=0.1, random_state=2022, stratify=df.label_num
)
X_train_2d = np.stack(X_train)
X_test_2d = np.stack(X_test)
```

### 6. Training and Evaluating Models

Various machine learning models are trained and evaluated, and their performance metrics are displayed.

```python
def evaluate_and_save_model(model, model_name):
    model.fit(X_train_2d, y_train)
    y_pred = model.predict(X_test_2d)
    acc = accuracy_score(y_test, y_pred)
    print(f"{model_name} classification report")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 7))
    sn.heatmap(cm, annot=True, fmt='d')
    plt.xlabel('Prediction')
    plt.ylabel('Truth')
    plt.title(f"{model_name} Confusion Matrix")
    plt.show()
    with open(f'{model_name}_model.pkl', 'wb') as file:
        pickle.dump(model, file)
    return acc

models = {
    "K-NeighborsClassifier": KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
    "GradientBoostingClassifier": GradientBoostingClassifier(),
    "RandomForestClassifier": RandomForestClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "XGBClassifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "SupportVectorClassifier": SVC(),
    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "AdaBoostClassifier": AdaBoostClassifier(),
}

accuracies = {model_name: evaluate_and_save_model(model, model_name) for model_name, model in models.items()}
```

### 7. Neural Network with TensorFlow

A neural network is created, trained, and evaluated using TensorFlow/Keras.

```python
def create_keras_model(input_dim):
    model = Sequential()
    model.add(Dense(128, activation='relu', input_dim=input_dim))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

input_dim = X_train_2d.shape[1]
keras_model = create_keras_model(input_dim)
keras_model.fit(X_train_2d, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=1)
keras_y_pred = (keras_model.predict(X_test_2d) > 0.5).astype("int32")
keras_acc = accuracy_score(y_test, keras_y_pred)
print("Keras Neural Network classification report")
print(classification_report(y_test, keras_y_pred))
cm = confusion_matrix(y_test, keras_y_pred)
plt.figure(figsize=(10, 7))
sn.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Prediction')
plt.ylabel('Truth')
plt.title("Keras Neural Network Confusion Matrix")
plt.show()
keras_model.save('keras_model.h5')
accuracies["Keras Neural Network"] = keras_acc
```

### 8. Model Comparison

The performance of all models is compared, and the best model is identified.

```python
model_comparison_table = pd.DataFrame(list(accuracies.items()), columns=['Model', 'Accuracy'])
model_comparison_table['Accuracy'] = model_comparison_table['Accuracy'] * 100
print(model_comparison_table)

fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(accuracies.keys(), accuracies.values())
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Model Accuracy Comparison', fontsize=14)
plt.xticks(rotation=45, fontweight='bold')
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f"{yval:.2f}", ha='center', va='bottom', fontsize=10)
plt.show()

best_model_name = max(accuracies, key=accuracies.get)
print(f"The best model is {best_model_name} with an accuracy of {accuracies[best_model_name]:.2f}")
```

### 9. Making Predictions

The best model is used to make predictions on new articles.

```python
model_path = "/content/XGBClassifier_model.pkl"
with open(model_path, 'rb') as file:
    loaded_model = pickle.load(file)

test_news = [
    "Michigan governor denies misleading U.S. House on Flint water...",
    "WATCH: Fox News Host Loses Her Sh*t...",
    "Sarah Palin Celebrates After White Man Who Pulled Gun..."
]

test_news_vectors = [preprocess_and_vectorize(n) for n in test_news]
clf.predict(test_news_vectors)

news_article = input("Please input the news:- ")
news_vector = preprocess_and_vectorize(news_article)
prediction = clf.predict([news_vector])
prediction = int(prediction[0])

if prediction == 1:
    print("The news article is real.")
elif prediction == 0:
    print("The news article is fake.")
```

### 10. Performance and Resource Utilization Analysis

The code measures the performance and resource utilization of the models.

```python
import os
import time
import psutil
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score
import pickle
import numpy as np

def measure_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss

def load_model(file_path):
    with open(file_path, 'rb') as file:
        return pickle.load(file)

def binarize_predictions(predictions, threshold=0.5):
    if predictions.ndim == 2 and predictions.shape[1] == 1:
        return (predictions >= threshold).astype(int).flatten()
    elif predictions.ndim == 2 and predictions.shape[1] > 1:
        return np.argmax(predictions, axis=1)
    else:
        return (predictions >= threshold).astype(int)

def measure_prediction(model, X_test_2d, y_test):
    memory_usage_start = measure_memory_usage()
    cpu_usage_start = psutil.cpu_percent(interval=None)
    start_time = time.time()
    predictions = model.predict(X_test_2d)
    prediction_time = time.time() - start_time
    cpu_usage_end = psutil.cpu_percent(interval=None)
    memory_usage_end = measure_memory_usage()
    binary_predictions = binarize_predictions(predictions)
    accuracy = accuracy_score(y_test, binary_predictions)
    report = classification_report(y_test, binary_predictions, output_dict=True)
    prediction_data = {
        "Prediction Time (s)": prediction_time,
        "Prediction CPU Usage (%)": cpu_usage_end - cpu_usage_start,
        "Prediction Memory Usage (MB)": (memory_usage

_end - memory_usage_start) / (1024 * 1024),
        "Accuracy": accuracy,
        "Report": report
    }
    return prediction_data

models_to_evaluate = {
    "KNeighborsClassifier": "KNeighborsClassifier_model.pkl",
    "GradientBoostingClassifier": "GradientBoostingClassifier_model.pkl",
    "RandomForestClassifier": "RandomForestClassifier_model.pkl",
    "LogisticRegression": "LogisticRegression_model.pkl",
    "XGBClassifier": "XGBClassifier_model.pkl",
    "SupportVectorClassifier": "SupportVectorClassifier_model.pkl",
    "DecisionTreeClassifier": "DecisionTreeClassifier_model.pkl",
    "AdaBoostClassifier": "AdaBoostClassifier_model.pkl"
}

model_performance = []

for model_name, model_file in models_to_evaluate.items():
    print(f"Evaluating {model_name}...")
    model = load_model(model_file)
    performance = measure_prediction(model, X_test_2d, y_test)
    model_performance.append({"Model": model_name, **performance})

keras_model = tf.keras.models.load_model("keras_model.h5")
keras_performance = measure_prediction(keras_model, X_test_2d, y_test)
model_performance.append({"Model": "Keras Neural Network", **keras_performance})

performance_df = pd.DataFrame(model_performance)
print(performance_df)

performance_df.to_csv("model_performance.csv", index=False)
```




Here's a comprehensive analysis of machine learning models based on performance and resource utilization metrics. The analysis includes visual comparisons, correlation analysis, and model ranking.

#### Comprehensive Analysis and Ranking of Machine Learning Models Based on Performance and Resource Utilization Metrics

#### 1. Load the Performance Data
We start by loading the performance data from the CSV file.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the model performance data
file_path = '/content/model_performance_cpu.csv'
df = pd.read_csv(file_path)
```

#### 2. Define Plotting Functions
We define functions to plot bar charts, box plots, and heatmaps for the performance and resource utilization metrics.

```python
# Function to plot bar charts for different metrics
def plot_bar_chart(metric):
    plt.figure(figsize=(12, 6))
    sns.barplot(x=metric, y='Model', data=df, palette='viridis')
    plt.title(f'Model Comparison by {metric}')
    plt.show()

# Function to plot box plots for different metrics
def plot_box_plot(metric):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=metric, data=df, palette='viridis')
    plt.title(f'Distribution of {metric} across Models')
    plt.show()

# Function to plot heatmaps for correlations
def plot_heatmap(corr_matrix, title):
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title(title)
    plt.show()
```

#### 3. Plot Bar Charts for Performance Metrics
We visualize the performance metrics for each model using bar charts.

```python
# Plot bar charts for accuracy, precision, recall, and F1-score
metrics = ['Accuracy', 'Fake Precision', 'Real Precision', 'Fake Recall', 'Real Recall', 'Fake F1-Score', 'Real F1-Score']
for metric in metrics:
    plot_bar_chart(metric)
```

#### 4. Plot Box Plots for Resource Utilization Metrics
We visualize the resource utilization metrics using box plots.

```python
# Plot box plots for load time, CPU usage, and memory usage
resource_metrics = ['Load Time (s)', 'Load CPU Usage (%)', 'Load Memory Usage (MB)',
                    'Prediction Time (s)', 'Prediction CPU Usage (%)', 'Prediction Memory Usage (MB)']
for metric in resource_metrics:
    plot_box_plot(metric)
```

#### 5. Correlation Analysis
We compute and plot correlation heatmaps for performance and resource utilization metrics.

```python
# Compute and plot correlation heatmap for performance metrics
performance_corr = df[metrics].corr()
plot_heatmap(performance_corr, 'Correlation Matrix of Performance Metrics')

# Compute and plot correlation heatmap for resource metrics
resource_corr = df[resource_metrics].corr()
plot_heatmap(resource_corr, 'Correlation Matrix of Resource Utilization Metrics')
```

#### 6. Model Ranking Based on Multiple Criteria
We define a scoring function to rank models based on multiple criteria and normalize the metrics.

```python
# Define a scoring function to rank models based on multiple criteria
def rank_models(df):
    criteria = {
        'Accuracy': 2,
        'Fake Precision': 0.5,
        'Real Precision': 0.5,
        'Fake Recall': 0.5,
        'Real Recall': 0.5,
        'Fake F1-Score': 1,
        'Real F1-Score': 1,
        'Load Time (s)': -0.2,
        'Load CPU Usage (%)': -0.1,
        'Load Memory Usage (MB)': -0.3,
        'Prediction Time (s)': -0.2,
        'Prediction CPU Usage (%)': -0.1,
        'Prediction Memory Usage (MB)': -0.3
    }

    # Normalize metrics to be between 0 and 1
    for metric in criteria:
        if criteria[metric] > 0:
            df[metric + '_normalized'] = df[metric] / df[metric].max()
        else:
            df[metric + '_normalized'] = 1 - (df[metric] / df[metric].max())

    # Calculate the score for each model
    df['Score'] = sum(df[metric + '_normalized'] * weight for metric, weight in criteria.items())

    return df.sort_values(by='Score', ascending=False)

# Rank the models
ranked_models = rank_models(df)

# Create a DataFrame with Model names and Scores
ranking_df = ranked_models[['Model', 'Score']]

# Plot the scores
plt.figure(figsize=(12, 6))
sns.barplot(x='Score', y='Model', data=ranked_models, palette='viridis')
plt.title('Model Scores Based on Performance Metrics')
plt.show()
```

#### 7. Display the Ranking Table
We display the ranking table with model names and their scores.

```python
# Plot the score table using Matplotlib
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')
table_data = ranking_df.values
columns = ['Model', 'Score']
table = ax.table(cellText=table_data, colLabels=columns, cellLoc='center', loc='center', cellColours=[['lightgray' if i%2==0 else 'white' for j in range(len(columns))] for i in range(len(table_data))])
table.scale(1, 2)

# Set font size and make model names bold
table.auto_set_font_size(False)
table.set_fontsize(14)
for (i, j), cell in table.get_celld().items():
    if i == 0:
        cell.set_fontsize(16)
        cell.set_text_props(weight='bold')

plt.title('Model Performance Scores', fontsize=20, weight='bold')
plt.show()
```

#### 8. Identify the Best Models
We identify the best overall model and models with the highest accuracy, F1-score, fastest load time, and fastest prediction time.

```python
# Output the best model
best_model = ranked_models.iloc[0]
print(f"The best model is: {best_model['Model']} with a score of {best_model['Score']:.2f}")

# Output the most efficient models
best_accuracy_model = df.loc[df['Accuracy'].idxmax()]
best_f1_model = df.loc[df['Macro Avg F1-Score'].idxmax()]
best_load_time_model = df.loc[df['Load Time (s)'].idxmin()]
best_prediction_time_model = df.loc[df['Prediction Time (s)'].idxmin()]

print(f"Model with the highest accuracy: {best_accuracy_model['Model']} with accuracy {best_accuracy_model['Accuracy']}")
print(f"Model with the highest F1-score: {best_f1_model['Model']} with F1-score {best_f1_model['Macro Avg F1-Score']}")
print(f"Model with the fastest load time: {best_load_time_model['Model']} with load time {best_load_time_model['Load Time (s)']}")
print(f"Model with the fastest prediction time: {best_prediction_time_model['Model']} with prediction time {best_prediction_time_model['Prediction Time (s)']}")
```

#### 9. Final Decision
We make a final decision based on accuracy, F1-score, and efficiency metrics.

```python
# Final decision
final_decision = f"""
Final Decision:
Therefore, based on accuracy and F1-score, the {best_model['Model']} is the best overall model.
If speed and efficiency are more critical, the DecisionTreeClassifier_model.pkl would be preferable.

Model with the highest accuracy: {best_accuracy_model['Model']} with accuracy {best_accuracy_model['Accuracy']}
Model with the highest F1-score: {best_f1_model['Model']} with F1-score {best_f1_model['Macro Avg F1-Score']}
Model with the fastest load time: {best_load_time_model['Model']} with load time {best_load_time_model['Load Time (s)']}
Model with the fastest prediction time: {best_prediction_time_model['Model']} with prediction time {best_prediction_time_model['Prediction Time (s)']}
"""

# Display the final decision using Matplotlib
plt.figure(figsize=(14, 8))
plt.text(0.5, 0.5, final_decision, horizontalalignment='center', verticalalignment='center', fontsize=20, weight='bold', wrap=True)
plt.axis('off')
plt.show()
```

