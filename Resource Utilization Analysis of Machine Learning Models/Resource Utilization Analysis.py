import pickle
import os
import time
import psutil
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score
import pickle
import numpy as np

vector_file_path ="C:\\Users\\user\\Desktop\\mahi's work\\python\\Data Science projects\\Fake News Classification using Machine Learning\\Resource Utilization Analysis of Machine Learning Models\\test_vector_data.pkl"
# Load the vector data
with open(vector_file_path, 'rb') as f:
    vector_data = pickle.load(f)

X_test_2d = vector_data['vectors']
y_test = vector_data['labels']


print("Loaded vector data:")
print(f"X_test_2d shape: {X_test_2d.shape}")
print(f"y_test shape: {y_test.shape}")

# Utility function to measure memory usage (in bytes)
def measure_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss

# Utility function to load the model
def load_model(file_path):
    with open(file_path, 'rb') as file:
        return pickle.load(file)

# Utility function to binarize predictions if necessary
def binarize_predictions(predictions, threshold=0.5):
    if predictions.ndim == 2 and predictions.shape[1] == 1:
        return (predictions >= threshold).astype(int).flatten()
    elif predictions.ndim == 2 and predictions.shape[1] > 1:
        return np.argmax(predictions, axis=1)
    else:
        return (predictions >= threshold).astype(int)

# Utility function to measure prediction performance and resource usage
def measure_prediction(model, X_test_2d, y_test):
    memory_usage_start = measure_memory_usage()
    cpu_usage_start = psutil.cpu_percent(interval=None)
    start_time = time.time()

    predictions = model.predict(X_test_2d)
    prediction_time = time.time() - start_time
    cpu_usage_end = psutil.cpu_percent(interval=None)
    memory_usage_end = measure_memory_usage()

    # Binarize predictions if they are continuous
    binary_predictions = binarize_predictions(predictions)

    accuracy = accuracy_score(y_test, binary_predictions)
    report = classification_report(y_test, binary_predictions, output_dict=True)

    prediction_data = {
        "Prediction Time (s)": prediction_time,
        "Prediction CPU Usage (%)": cpu_usage_end - cpu_usage_start,
        "Prediction Memory Usage (MB)": (memory_usage_end - memory_usage_start) / (1024 * 1024),
        "Accuracy": accuracy,
        "Fake Precision": report['0']['precision'],
        "Real Precision": report['1']['precision'],
        "Macro Avg Precision": report['macro avg']['precision'],
        "Weighted Avg Precision": report['weighted avg']['precision'],
        "Fake Recall": report['0']['recall'],
        "Real Recall": report['1']['recall'],
        "Macro Avg Recall": report['macro avg']['recall'],
        "Weighted Avg Recall": report['weighted avg']['recall'],
        "Fake F1-Score": report['0']['f1-score'],
        "Real F1-Score": report['1']['f1-score'],
        "Macro Avg F1-Score": report['macro avg']['f1-score'],
        "Weighted Avg F1-Score": report['weighted avg']['f1-score'],
        "Fake Support": report['0']['support'],
        "Real Support": report['1']['support'],
        "Macro Avg Support": report['macro avg']['support'],
        "Weighted Avg Support": report['weighted avg']['support']
    }

    return binary_predictions, prediction_data

# Main function to test all models in the specified folder
def test_models_with_dataset(folder_path, X_test_2d, y_test):
    # DataFrame to store results
    columns = ["Model", "Load Time (s)", "Load CPU Usage (%)", "Load Memory Usage (MB)",
               "Prediction Time (s)", "Prediction CPU Usage (%)", "Prediction Memory Usage (MB)",
               "Accuracy",
               "Fake Precision", "Real Precision", "Macro Avg Precision", "Weighted Avg Precision",
               "Fake Recall", "Real Recall", "Macro Avg Recall", "Weighted Avg Recall",
               "Fake F1-Score", "Real F1-Score", "Macro Avg F1-Score", "Weighted Avg F1-Score",
               "Fake Support", "Real Support", "Macro Avg Support", "Weighted Avg Support"]
    results = pd.DataFrame(columns=columns)

    # Iterate through files in the directory
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and (file_path.endswith(".pkl") or file_path.endswith(".h5")):
            print(f"Testing model: {file_name}")

            # Load the model and measure resource usage
            memory_usage_start = measure_memory_usage()
            cpu_usage_start = psutil.cpu_percent(interval=None)
            start_time = time.time()

            if file_path.endswith(".pkl"):
                model = load_model(file_path)
            else:
                model = tf.keras.models.load_model(file_path)

            load_time = time.time() - start_time
            cpu_usage_end = psutil.cpu_percent(interval=None)
            memory_usage_end = measure_memory_usage()

            model_data = {
                "Model": file_name,
                "Load Time (s)": load_time,
                "Load CPU Usage (%)": cpu_usage_end - cpu_usage_start,
                "Load Memory Usage (MB)": (memory_usage_end - memory_usage_start) / (1024 * 1024)
            }

            # Make predictions and measure resource usage
            predictions, prediction_data = measure_prediction(model, X_test_2d, y_test)

            if predictions is not None:
                row = {**model_data, **prediction_data}
                results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

    # Save results to a CSV file
    results.to_csv("model_performance_cpu.csv", index=False)

    return results

# Define the folder path
folder_path = "C:\\Users\\user\\Desktop\\mahi's work\\python\\Data Science projects\\Fake News Classification using Machine Learning\\Models"

# Run the test and print results
results = test_models_with_dataset(folder_path, X_test_2d, y_test)
print(results)