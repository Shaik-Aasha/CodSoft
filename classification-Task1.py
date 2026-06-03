# ============================================
# MOVIE GENRE CLASSIFICATION PROJECT
# ============================================

# Import Required Libraries
import pandas as pd
import numpy as np

# Text Vectorization
from sklearn.feature_extraction.text import TfidfVectorizer

# Train Test Split
from sklearn.model_selection import train_test_split

# Machine Learning Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Evaluation Metrics
from sklearn.metrics import accuracy_score, classification_report

# ============================================
# SAMPLE MOVIE DATASET
# ============================================

data = {
    "plot": [

        "A group of friends fight ghosts in a haunted house",
        "A young couple falls in love in college",
        "A detective investigates a dangerous murder case",
        "Spaceships battle aliens to save Earth",
        "A funny story about a man and his pet dog",
        "A superhero protects the city from villains",
        "A family struggles during a zombie apocalypse",
        "Two best friends go on a hilarious road trip",
        "A soldier fights enemies during a war mission",
        "A scientist invents a time travel machine",
        "A magical kingdom is threatened by dark forces",
        "A serial killer targets innocent people",
        "A teenager discovers hidden superpowers",
        "A comedy about neighbors constantly fighting",
        "A romantic dinner changes two lives forever"

    ],

    "genre": [

        "Horror",
        "Romance",
        "Thriller",
        "Sci-Fi",
        "Comedy",
        "Action",
        "Horror",
        "Comedy",
        "Action",
        "Sci-Fi",
        "Fantasy",
        "Thriller",
        "Action",
        "Comedy",
        "Romance"

    ]
}

# Convert into DataFrame
df = pd.DataFrame(data)

# ============================================
# INPUT AND OUTPUT
# ============================================

X = df["plot"]      # Movie Plot
y = df["genre"]     # Genre

# ============================================
# TEXT PREPROCESSING USING TF-IDF
# ============================================

vectorizer = TfidfVectorizer(stop_words='english')

X_tfidf = vectorizer.fit_transform(X)

# ============================================
# SPLIT DATASET
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.3,
    random_state=42
)

# ============================================
# MODEL 1 : NAIVE BAYES
# ============================================

print("================================")
print("NAIVE BAYES MODEL")
print("================================")

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_predictions = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, nb_predictions)

print("Accuracy:", nb_accuracy)
print()

# ============================================
# MODEL 2 : LOGISTIC REGRESSION
# ============================================

print("================================")
print("LOGISTIC REGRESSION MODEL")
print("================================")

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_predictions)

print("Accuracy:", lr_accuracy)
print()

# ============================================
# MODEL 3 : SUPPORT VECTOR MACHINE
# ============================================

print("================================")
print("SUPPORT VECTOR MACHINE MODEL")
print("================================")

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_predictions)

print("Accuracy:", svm_accuracy)
print()

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("================================")
print("CLASSIFICATION REPORT")
print("================================")

report = classification_report(
    y_test,
    svm_predictions,
    zero_division=0
)

print(report)

# ============================================
# PREDICT NEW MOVIE GENRE
# ============================================

print("================================")
print("MOVIE GENRE PREDICTION")
print("================================")

new_movie = [
    "A hero fights dangerous aliens to save humanity"
]

# Convert New Plot into TF-IDF
new_movie_tfidf = vectorizer.transform(new_movie)

# Predict Genre
predicted_genre = svm_model.predict(new_movie_tfidf)

print("Movie Plot:")
print(new_movie[0])
print()

print("Predicted Genre:")
print(predicted_genre[0])

# ============================================
# END OF PROJECT
# ============================================