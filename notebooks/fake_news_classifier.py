
"""**Importing the Libraries**"""

import gensim.downloader as api
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier, HistGradientBoostingClassifier, VotingClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, PassiveAggressiveClassifier, Perceptron, SGDClassifier, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from matplotlib import pyplot as plt
import seaborn as sn
import spacy
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import time
import joblib
import os
import shutil
from pathlib import Path

from sklearn.ensemble import (
    ExtraTreesClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import (
    RidgeClassifier,
    PassiveAggressiveClassifier,
    Perceptron,
    SGDClassifier,
    LogisticRegression
)
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "data" / "training"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_FILE = PROJECT_ROOT / "notebooks" / "model_performance_cpu.csv"

"""**loading the models**"""

wv = api.load('word2vec-google-news-300')
nlp = spacy.load("en_core_web_lg") # if this fails then run "python -m spacy download en_core_web_lg" to download that model

"""### **Fake News Classification Using Word2Vec Embeddings**"""

import pandas as pd

# Read the dataset
df = pd.read_csv(TRAINING_DIR / "Training.csv")

# Map 'label' to numerical values
df['label_num'] = df['label'].map({'Fake': 0, 'Real': 1})

# Remove all NaN values
df = df.dropna()

# Print the shape of the dataframe after removing NaN values
print("Shape of the dataframe after removing NaN values:", df.shape)


# Check the distribution of labels
print("Distribution of labels:")
print(df['label'].value_counts())

#print top 5 rows
df.head(5)

#Saving The vector
df.to_csv('Training2.csv', index=False)

#check the distribution of labels
df['label'].value_counts()

"""**Preprocessing and Vectorization**"""

def preprocess_and_vectorize(text):
    # remove stop words and lemmatize the text
    doc = nlp(text)
    filtered_tokens = []
    for token in doc:
        if token.is_stop or token.is_punct:
            continue
        filtered_tokens.append(token.lemma_)

    return wv.get_mean_vector(filtered_tokens)

"""# **Converting Text to Vector**

small test

# Take 30% of the data
sampled_df = df.sample(frac=0.3, random_state=42)

# Print the shape of the sampled dataframe
print("Shape of the sampled dataframe:", sampled_df.shape)

# Check the distribution of labels in the sampled dataframe
print("Distribution of labels in the sampled dataframe:")
print(sampled_df['label'].value_counts())
small_test_df =sampled_df
# Measuring the time taken to convert the text to vectors
start_time = time.time()

# Converting Text to Vector
small_test_df['vector'] = small_test_df['Text'].apply(lambda text: preprocess_and_vectorize(text))
end_time = time.time()
elapsed_time = end_time - start_time
# Convert elapsed time to hours, minutes, and seconds
hours, rem = divmod(elapsed_time, 3600)
minutes, seconds = divmod(rem, 60)

print(f"Time taken to convert text to vectors: {int(hours)} hours, {int(minutes)} minutes, and {seconds:.2f} seconds")

def create_test_data(df, text_column, vector_column, label_column):


    # Create X_test_2d and y_test
    X_test_2d = np.stack(df[vector_column].values)
    y_test = df[label_column].values

    print("Shape of X_test after reshaping: ", X_test_2d.shape)
    print("Shape of y_test: ", y_test.shape)

    return X_test_2d, y_test

X_test_2d, y_test = create_test_data(small_test_df, 'Text', 'vector', 'label_num')
print(X_test_2d)
print(y_test)

small_test_df.to_csv('vector.csv', index=False)


"

**Vector of df**
"""

# Measuring the time taken to convert the text to vectors
start_time = time.time()

# Converting Text to Vector
df['vector'] = df['Text'].apply(lambda text: preprocess_and_vectorize(text))
end_time = time.time()
elapsed_time = end_time - start_time
# Convert elapsed time to hours, minutes, and seconds
hours, rem = divmod(elapsed_time, 3600)
minutes, seconds = divmod(rem, 60)

print(f"Time taken to convert text to vectors: {int(hours)} hours, {int(minutes)} minutes, and {seconds:.2f} seconds")

def create_test_data(df, text_column, vector_column, label_column):


    # Create X_test_2d and y_test
    X_test_2d = np.stack(df[vector_column].values)
    y_test = df[label_column].values

    print("Shape of X_test after reshaping: ", X_test_2d.shape)
    print("Shape of y_test: ", y_test.shape)

    return X_test_2d, y_test

X_DF_2d, y_DF = create_test_data(df, 'Text', 'vector', 'label_num')
print(X_DF_2d)
print(y_DF)

#small_test_df.to_csv('vector.csv', index=False)

import pickle

# Create a dictionary to save the vectors and labels
vector_data = {
    'vector': X_DF_2d,
    'label_num': y_DF
}

# Save the dictionary as a pickle file
with open('vector_data.pkl', 'wb') as f:
    pickle.dump(vector_data, f)

print("Vector data saved as 'vector_data.pkl'")

"""

import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the vector data
vector_file_path = TRAINING_DIR / "Training_Db_vector.pkl"

with open(vector_file_path, 'rb') as f:
    vector_data = pickle.load(f)

X_DF_2d = vector_data['vector']
y_DF = vector_data['label_num']

# Create a pandas DataFrame
loaded_vector_df = pd.DataFrame(X_DF_2d)
loaded_vector_df['label_num'] = y_DF

#df = loaded_vector_df

# Display the first few rows of the DataFrame
print(loaded_vector_df.head())

# Create the X (features) and y (label) for train-test split
X = loaded_vector_df.drop(columns=['label_num']).values
y = loaded_vector_df['label_num'].values

# Perform the train-test split with test size of 20% with random state of 2022 and stratified sampling
X_train_2d, X_test_2d, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,  # 10% samples will go to test dataset
    random_state=2022,
    stratify=y
)

print("Train and test data shapes:")
print("X_train_2d shape:", X_train_2d.shape)
print("X_test_2d shape:", X_test_2d.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

"""

df

"""## evaluate with confusion matrix and classification and save model report function"""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sn
import matplotlib.pyplot as plt
import numpy as np
import pickle

# Assign all data to the test set
X_test = df.vector.values
y_test = df.label_num

X_test_2d =  np.stack(X_test)

# No need to reshape the data since all data is now in the test set

# Function to evaluate and save models
def evaluate_and_save_model(model, model_name):
    y_pred = model.predict(X_test)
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

df.head()

"""**Saving The vector**"""

#Saving The vector
df.to_csv('vector.csv', index=False)

"""**Train-Test splitting**"""

#Do the 'train-test' splitting with test size of 20% with random state of 2022 and stratify sampling too
X_train, X_test, y_train, y_test = train_test_split(
    df.vector.values,
    df.label_num,
    test_size=0.1, # 10% samples will go to test dataset
    random_state=2022,
    stratify=df.label_num
)

"""**Reshaping the X_train and X_test**"""

print("Shape of X_train before reshaping: ", X_train.shape)
print("Shape of X_test before reshaping: ", X_test.shape)


X_train_2d = np.stack(X_train)
X_test_2d =  np.stack(X_test)

print("Shape of X_train after reshaping: ", X_train_2d.shape)
print("Shape of X_test after reshaping: ", X_test_2d.shape)

"""# **Function to Evaluate and Save models**"""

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

    # Save the model
    model_path = os.path.join('all_models', f'{model_name}_model.pkl')
    with open(model_path, 'wb') as file:
        pickle.dump(model, file)

    return acc

"""# **Train Models**

### 1. K-Neighbors Classifier (KNN)

**Description**:
The k-nearest neighbors (KNN) algorithm is a non-parametric, supervised learning classifier, which uses proximity to make classifications or predictions about the grouping of an individual data point.

**Key Features**:

- Lazy learning algorithm (no explicit training phase)
- Distance-based classification (e.g., Euclidean, Manhattan)
- Simple implementation

**Advantages**:

- Easy to understand and implement
- No assumptions about data distribution
- Adaptable to various types of data

**Disadvantages**:

- Computationally expensive during prediction
- Requires a lot of memory for storing the dataset
- Sensitive to irrelevant features and the scale of the data

### 2. Gradient Boosting Classifier (GBC)

**Description**:
Gradient Boosting is a functional gradient algorithm that repeatedly selects a function that leads in the direction of a weak hypothesis or negative gradient so that it can minimize a loss function. Gradient boosting classifier combines several weak learning models to produce a powerful predicting model.

**Key Features**:

- Sequential model building
- Combines weak learners to form a strong learner
- Regularization techniques to reduce overfitting

**Advantages**:

- High predictive accuracy
- Flexible to various loss functions
- Effective with structured data

**Disadvantages**:

- Computationally intensive to train
- Sensitive to noisy data
- Requires careful tuning of hyperparameters

### 3. Random Forest Classifier (RFC)

**Description**:
Random Forest Classifier is an ensemble learning method using multiple decision trees for classification tasks, improving accuracy. It excels in handling complex data, mitigating overfitting, and providing robust predictions with feature importance.

**Key Features**:

- Ensemble method
- Feature importance
- Robustness against overfitting

**Advantages**:

- Handles missing values well
- Effective with large datasets
- Suitable for both categorical and continuous data

**Disadvantages**:

- Can be biased towards the majority class
- Requires more computational resources
- Less interpretable than a single decision tree

### 4. Logistic Regression (LR)

**Description**:
Logistic regression is a simple and more efficient method for binary and linear classification problems. It is a classification model, which is very easy to realize and achieves very good performance with linearly separable classes. It is an extensively employed algorithm for classification in industry.

**Key Features**:

- Sigmoid function for probability mapping
- Clear feature significance through coefficients
- Simplicity and interpretability

**Advantages**:

- Easy to implement
- Effective with linearly separable data
- Probabilistic interpretation of predictions

**Disadvantages**:

- Assumes linearity between independent variables and log-odds
- Not suitable for complex relationships
- Can be prone to overfitting with high-dimensional data

### 5. XGBoost (Extreme Gradient Boosting)

**Description**:
XGBoost, which stands for Extreme Gradient Boosting, is a scalable, distributed gradient-boosted decision tree (GBDT) machine learning library. It provides parallel tree boosting and is the leading machine learning library for regression, classification, and ranking problems.

**Key Features**:

- Regularization to avoid overfitting
- Sparsity-aware handling of data
- Parallel computing capabilities

**Advantages**:

- Robust and efficient for large datasets
- Built-in cross-validation
- Extensive hyperparameter tuning options

**Disadvantages**:

- Requires careful tuning
- Can be computationally intensive
- Less interpretable than simpler models

### 6. Support Vector Classifier (SVC)

**Description**:
A support vector machine (SVM) is a type of supervised learning algorithm used in machine learning to solve classification and regression tasks; SVMs are particularly good at solving binary classification problems, which require classifying the elements of a data set into two groups.

**Key Features**:

- Hyperplane for data separation
- Various kernel functions (linear, polynomial, RBF)
- Margin optimization

**Advantages**:

- Effective in high-dimensional spaces
- Efficient with few support vectors
- Suitable for non-linear boundaries

**Disadvantages**:

- Not suitable for large datasets
- Sensitive to the choice of kernel and regularization parameter
- Requires feature scaling

### 7. Decision Tree Classifier (DTC)

**Description**:
Decision tree classifier (DTC) is one of the well-known methods for data classification. The most significant feature of DTC is its ability to change the complicated decision making problems into simple processes, thus finding a solution which is understandable and easier to interpret.

**Key Features**:

- Tree structure representation
- Splitting based on feature values
- Pruning to avoid overfitting

**Advantages**:

- Simple to understand and interpret
- Requires little data preprocessing
- Can handle both numerical and categorical data

**Disadvantages**:

- Prone to overfitting without proper pruning
- Can be biased towards dominant classes
- High variance with small datasets

### 8. AdaBoost Classifier (ABC)

**Description**:
AdaBoost refers to a particular method of training a boosted classifier. A boosted classifier is a classifier of the form. where each is a weak learner that takes an object as input and returns a value indicating the class of the object.

**Key Features**:

- Sequential boosting process
- Weight adjustment for misclassified instances
- Combines weak learners

**Advantages**:

- Improves classification performance
- Robust to overfitting with proper tuning
- Effective with various base learners

**Disadvantages**:

- Sensitive to noisy data and outliers
- Requires careful tuning of hyperparameters
- Can be computationally intensive

### 9. Neural Network (TensorFlow/Keras)

**Description**:
The architecture consists of various layers like the convolutional layer, max pooling layer, and dense layer. Each has their own significance. TensorFlow itself is a popular open-source library developed to construct neural networks.

**Key Features**:

- Non-linear activation functions
- Multiple hidden layers for deep learning


- Backpropagation for weight adjustment

**Advantages**:

- High flexibility and capability to model complex patterns
- Suitable for large datasets
- Capable of learning from raw data

**Disadvantages**:

- Requires substantial computational resources
- Prone to overfitting without proper regularization
- Requires large amounts of labeled data for training
"""

# Train and evaluate various models
models = {
    "ExtraTreesClassifier": ExtraTreesClassifier(),
    "LinearDiscriminantAnalysis": LinearDiscriminantAnalysis(),
    "QuadraticDiscriminantAnalysis": QuadraticDiscriminantAnalysis(),
    "RidgeClassifier": RidgeClassifier(),
    "PassiveAggressiveClassifier": PassiveAggressiveClassifier(),
    "Perceptron": Perceptron(),
    "BaggingClassifier": BaggingClassifier(),
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
    "SGDClassifier": SGDClassifier(),
    "NearestCentroid": NearestCentroid(),

    "K-NeighborsClassifier": KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
    "GradientBoostingClassifier": GradientBoostingClassifier(),
    "RandomForestClassifier": RandomForestClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "XGBClassifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "SupportVectorClassifier": SVC(),
    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "AdaBoostClassifier": AdaBoostClassifier(),
    "LGBMClassifier": LGBMClassifier(),
    "CatBoostClassifier": CatBoostClassifier(verbose=0),
    "ExtraTreeClassifier": ExtraTreeClassifier(),
    "VotingClassifier": VotingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('svc', SVC())
    ], voting='hard'),
    "StackingClassifier": StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier()),
            ('svc', SVC())
        ], final_estimator=LogisticRegression()
    ),
    "BaggingClassifier_SVC": BaggingClassifier(base_estimator=SVC(), n_estimators=10),
    "MLPClassifier": MLPClassifier(max_iter=1000),
}

# Create directory if it does not exist
if not os.path.exists('all_models'):
    os.makedirs('all_models')

# Evaluate and save all models
accuracies = {}
for model_name, model in models.items():
    acc = evaluate_and_save_model(model, model_name)
    accuracies[model_name] = acc

"""# **Neural Network with TensorFlow**"""

# Neural Network with TensorFlow/Keras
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
keras_model.fit(X_train_2d, y_train, epochs=40, batch_size=32, validation_split=0.1, verbose=1)

"""**Evaluate Keras model**"""

# Evaluate Keras model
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

"""**Save the Keras model**"""

# Save the Keras model
keras_model.save('/content/all_models/keras_model.h5')

# Add Keras model accuracy to the dictionary
accuracies["Keras Neural Network"] = keras_acc

# Create a zip file of the all_models folder
shutil.make_archive('all_models', 'zip', 'all_models')

# Print out the accuracies for reference
for model_name, acc in accuracies.items():
    print(f"{model_name}: {acc}")

"""# **Model Accuracies: Visualized and Tabulated Summary**"""

# Create a DataFrame for the model comparison
model_comparison_table = pd.DataFrame(list(accuracies.items()), columns=['Model', 'Accuracy'])
model_comparison_table['Accuracy'] = model_comparison_table['Accuracy'] * 100
print(model_comparison_table)

# Plotting the vertical bar chart with larger height and bold model names
fig, ax = plt.subplots(figsize=(10, 15))
bars = ax.barh(list(accuracies.keys()), list(accuracies.values()), color='skyblue', edgecolor='skyblue')
ax.set_xlabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_ylabel('Model', fontsize=14, fontweight='bold')
ax.set_title('Model Accuracy Comparison', fontsize=16)

# Display accuracies on the bars
for bar in bars:
    width = bar.get_width()
    ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f"{width*100:.2f}%", ha='left', va='center', fontsize=12)

plt.show()

# Plotting the table separately with larger size
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('off')
table_data = model_comparison_table.values
table = ax.table(cellText=table_data, colLabels=model_comparison_table.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

plt.show()

"""# **Decision making**"""

# Determine the best model
best_model_name = max(accuracies, key=accuracies.get)
print(f"The best model is {best_model_name} with an accuracy of {accuracies[best_model_name]:.2f}")

"""# **Testing with  Article**

**Load the model from the file**
"""

# Load the model from the file
model_path = "/content/XGBClassifier_model.pkl"
with open(model_path, 'rb') as file:
    loaded_model = pickle.load(file)

    #clf = loaded_model

"""**Make some predictions**"""

test_news = [
    "Michigan governor denies misleading U.S. House on Flint water (Reuters) - Michigan Governor Rick Snyder denied Thursday that he had misled a U.S. House of Representatives committee last year over testimony on Flintâ€™s water crisis after lawmakers asked if his testimony had been contradicted by a witness in a court hearing. The House Oversight and Government Reform Committee wrote Snyder earlier Thursday asking him about published reports that one of his aides, Harvey Hollins, testified in a court hearing last week in Michigan that he had notified Snyder of an outbreak of Legionnairesâ€™ disease linked to the Flint water crisis in December 2015, rather than 2016 as Snyder had testified. â€œMy testimony was truthful and I stand by it,â€ Snyder told the committee in a letter, adding that his office has provided tens of thousands of pages of records to the committee and would continue to cooperate fully.  Last week, prosecutors in Michigan said Dr. Eden Wells, the stateâ€™s chief medical executive who already faced lesser charges, would become the sixth current or former official to face involuntary manslaughter charges in connection with the crisis. The charges stem from more than 80 cases of Legionnairesâ€™ disease and at least 12 deaths that were believed to be linked to the water in Flint after the city switched its source from Lake Huron to the Flint River in April 2014. Wells was among six current and former Michigan and Flint officials charged in June. The other five, including Michigan Health and Human Services Director Nick Lyon, were charged at the time with involuntary manslaughter",
    " WATCH: Fox News Host Loses Her Sh*t, Says Investigating Russia For Hacking Our Election Is Unpatriotic This woman is insane.In an incredibly disrespectful rant against President Obama and anyone else who supports investigating Russian interference in our election, Fox News host Jeanine Pirro said that anybody who is against Donald Trump is anti-American. Look, it s time to take sides,  she began.",
    " Sarah Palin Celebrates After White Man Who Pulled Gun On Black Protesters Goes Unpunished (VIDEO) Sarah Palin, one of the nigh-innumerable  deplorables  in Donald Trump s  basket,  almost outdid herself in terms of horribleness on Friday."
]

test_news_vectors = [preprocess_and_vectorize(n) for n in test_news]
clf.predict(test_news_vectors)

"""**Testing it with a news**"""

news_article = input("Please input the news:- ")
news_vector = preprocess_and_vectorize(news_article)
#print(type(news_vector))
prediction = clf.predict([news_vector])
prediction = int(prediction[0])

if prediction == 1:
    print("The news article is real.")
elif prediction == 0:
    print("The news article is fake.")

news_article = " ((This Dec. 9 story corrects year in 2nd paragraph to 2011 from 2012)) By Jane Chung and Michelle Nichols SEOUL/UNITED NATIONS (Reuters) - The United Nations political affairs chief told senior North Korean officials during a visit to Pyongyang this week that there was an  urgent need to prevent miscalculations and open channels to reduce the risks of conflict,  the world body said. Jeffrey Feltman, the highest-level U.N. official to visit North Korea since 2011, met with Foreign Minister Ri Yong Ho and Vice Minister Pak Myong Guk, the United Nations said in a statement on Saturday after Feltman arrived back in Beijing. Feltman emphasized the need for the full implementation of U.N. Security Council resolutions and that the international community was committed to achieving a peaceful solution.   He also said there can only be a diplomatic solution to the situation, achieved through a process of sincere dialogue. Time is of the essence,  the United Nations said.  They ... agreed that the current situation was the most tense and dangerous peace and security issue in the world today.  North Korea is pursuing nuclear and missile weapons programs in defiance of U.N. sanctions and international condemnation. On Nov. 29, it test-fired an intercontinental ballistic missile which it said was its most advanced yet, capable of reaching the mainland United States. North Korea said in a statement carried by its official KCNA news agency that expressed willingness to ease tension on the Korean peninsula and acknowledged the negative impact of sanctions on humanitarian aid to North Korea.  The United Nations expressed concerns over the heightened situation on the Korean peninsula and expressed willingness to work on easing tensions on the Korean peninsula in accordance with the U.N. Charter which is based on international peace and security,  KCNA said. KCNA said North Korean officials and Feltman agreed that his visit helped deepen understanding and that they agreed to communicate regularly.  Feltman did not speak to reporters upon arriving back from Pyongyang at Beijing airport on Saturday morning after spending four days in North Korea.  Chinese Foreign Minister Wang Yi said the situation on the Korean peninsula had entered a vicious circle of shows of strength and confrontation, and the outlook was not optimistic, China s Foreign Ministry said in a statement.  But at the same time it can be seen that hopes for peace have yet to extinguished. The prospects for negotiations still exist, and the option of resorting to force cannot be accepted,  Wang was quoted as saying.  The United States and South Korea conducted large-scale military drills this week, which the North said have made the outbreak of war  an established fact . Last month s missile test prompted a U.S. warning that North Korea s leadership would be  utterly destroyed  if war were to break out. The Pentagon has mounted repeated shows of force after North Korean tests.  North Korea regularly threatens to destroy South Korea and the United States and says its weapons programs are necessary to counter U.S. aggression. The United States stations 28,500 troops in the South, a legacy of the 1950-53 Korean War. "

news_vector = preprocess_and_vectorize(news_article)
#print(type(news_vector))
prediction = clf.predict([news_vector])
prediction = int(prediction[0])

if prediction == 1:
    print("The news article is real.")
elif prediction == 0:
    print("The news article is fake.")

"""# **Evaluating Machine Learning Models: Performance and Resource Utilization Analysis**"""

import os
import time
import psutil
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score
import pickle
import numpy as np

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
folder_path = MODELS_DIR

# Run the test and print results
results = test_models_with_dataset(folder_path, X_test_2d, y_test)
print(results)

"""**Comprehensive Analysis and Ranking of Machine Learning Models Based on Performance and Resource Utilization Metrics**"""

from google.colab import files
files.upload()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import zipfile

# Load the model performance data
df = pd.read_csv(METRICS_FILE)

# Clean model names by removing '.pkl' and '.h5' extensions
df['Model'] = df['Model'].str.replace('.pkl', '').str.replace('.h5', '')

# Define a function to plot bar charts for different metrics
def plot_bar_chart(metric, save_path):
    plt.figure(figsize=(12, 6))
    sns.barplot(x=metric, y='Model', data=df, palette='viridis')
    title = f'Model Comparison by {metric}'
    plt.title(title)
    plt.savefig(os.path.join(save_path, f"{title}.png"), bbox_inches='tight')
    plt.show()

# Define a function to plot box plots for different metrics
def plot_box_plot(metric, save_path):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=metric, data=df, palette='viridis')
    title = f'Distribution of {metric} across Models'
    plt.title(title)
    plt.savefig(os.path.join(save_path, f"{title}.png"), bbox_inches='tight')
    plt.show()

# Define a function to plot heatmaps for correlations
def plot_heatmap(corr_matrix, title, save_path):
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title(title)
    plt.savefig(os.path.join(save_path, f"{title}.png"), bbox_inches='tight')
    plt.show()

# Create a folder to save the images
save_path = '/content/model_performance_plots'
os.makedirs(save_path, exist_ok=True)

# Plot bar charts for accuracy, precision, recall, and F1-score
metrics = ['Accuracy', 'Fake Precision', 'Real Precision', 'Fake Recall', 'Real Recall', 'Fake F1-Score', 'Real F1-Score']
for metric in metrics:
    plot_bar_chart(metric, save_path)

# Plot box plots for load time, CPU usage, and memory usage
resource_metrics = ['Load Time (s)', 'Load CPU Usage (%)', 'Load Memory Usage (MB)',
                    'Prediction Time (s)', 'Prediction CPU Usage (%)', 'Prediction Memory Usage (MB)']
for metric in resource_metrics:
    plot_box_plot(metric, save_path)

# Compute and plot correlation heatmap for performance metrics
performance_corr = df[metrics].corr()
plot_heatmap(performance_corr, 'Correlation Matrix of Performance Metrics', save_path)

# Compute and plot correlation heatmap for resource metrics
resource_corr = df[resource_metrics].corr()
plot_heatmap(resource_corr, 'Correlation Matrix of Resource Utilization Metrics', save_path)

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
title = 'Model Scores Based on Performance Metrics'
plt.title(title)
plt.savefig(os.path.join(save_path, f"{title}.png"), bbox_inches='tight')
plt.show()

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

plt.savefig(os.path.join(save_path, 'Model Performance Scores Table.png'), bbox_inches='tight')
plt.show()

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

# Final decision
final_decision = f"""
Final Decision:
Therefore, based on accuracy and F1-score, the {best_model['Model']} is the best overall model.
If speed and efficiency are more critical, the DecisionTreeClassifier_model would be preferable.

Model with the highest accuracy: {best_accuracy_model['Model']} with accuracy {best_accuracy_model['Accuracy']}
Model with the highest F1-score: {best_f1_model['Model']} with F1-score {best_f1_model['Macro Avg F1-Score']}
Model with the fastest load time: {best_load_time_model['Model']} with load time {best_load_time_model['Load Time (s)']}
Model with the fastest prediction time: {best_prediction_time_model['Model']} with prediction time {best_prediction_time_model['Prediction Time (s)']}
"""

# Display the final decision using Matplotlib
plt.figure(figsize=(14, 8))
plt.text(0.5, 0.5, final_decision, horizontalalignment='center', verticalalignment='center', fontsize=20, weight='bold', wrap=True)
plt.axis('off')
plt.savefig(os.path.join(save_path, 'Final Decision.png'), bbox_inches='tight')
plt.show()

# Create a zip file of the folder
zip_path = '/content/model_performance_plots.zip'
with zipfile.ZipFile(zip_path, 'w') as zipf:
    for root, dirs, files in os.walk(save_path):
        for file in files:
            zipf.write(os.path.join(root, file), arcname=file)

print(f"All images saved and zipped in {zip_path}")
