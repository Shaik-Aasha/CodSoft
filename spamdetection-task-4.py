
# ============================================
# SMS SPAM DETECTION PROJECT
# ============================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def build_dataset():
    data = {
        "text": [
            "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/12345 to claim now.",
            "URGENT! Your account has been compromised. Visit https://secure.example.com now to reset your password.",
            "FREE entry into our £250 weekly competition just text WIN to 80086.",
            "Win a brand new car by entering our competition now! Text CAR to 12345.",
            "Your mobile number has been selected for a $500 reward. Reply YES to receive it.",
            "Claim your free ringtone now by texting TONE to 5000.",
            "Lowest prices on travel insurance. Exclusive offer inside!",
            "Get cheap meds with no prescription. Order now and save 70%.",
            "You have won a lottery of $5000. Send your bank details to claim.",
            "Act now to get 50% off your next purchase. Limited time offer.",
            "This is the final notice about your outstanding bill. Pay immediately.",
            "Call this number to speak to your prize advisor and claim your reward.",
            "Your loan application has been approved. Reply YES to get the funds.",
            "Congratulations, you are eligible for a free upgrade. Reply to accept.",
            "Hot singles in your area are waiting to meet you. Click here.",
            "Earn extra cash from home with no experience required.",
            "Your subscription is expiring today. Renew now to avoid interruption.",
            "Important information about your package delivery. Confirm details now.",
            "Final reminder: your service will be disconnected unless payment is received.",
            "Limited offer: get a new phone for only $1 when you sign up today.",
            "Special discount on all products this weekend only.",
            "Update your account details to avoid being charged extra fees.",
            "Congratulations! You have been selected to receive a free gift.",
            "Reply STOP to unsubscribe from future messages.",
            "Win tickets to the game by texting YES to 54321.",
            "Exclusive offer: buy one, get one free when you order today.",
            "Your prize is waiting. Confirm your details now.",
            "Instant approval available for your credit card application.",
            "Get a free consultation with our expert advisor. Call now."
        ],
        "label": [
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam",
            "spam"
        ]
    }

    ham_data = {
        "text": [
            "Hey, are we still meeting for dinner tonight?",
            "Can you call me back when you get a chance?",
            "Don't forget to bring the documents for the meeting tomorrow.",
            "I will be there in 10 minutes, running a little late.",
            "Happy birthday! Hope you have a wonderful day.",
            "Reminder: Your appointment is tomorrow at 3 PM.",
            "Let's catch up this weekend. Are you free on Saturday?",
            "Thanks for your help today, I really appreciate it.",
            "Please send me the invoice by end of day.",
            "Can we reschedule our meeting to next week?",
            "I left the keys on the kitchen counter.",
            "The project update is due by Friday afternoon.",
            "Do you want to join us for lunch tomorrow?",
            "I have emailed the report to your inbox.",
            "Our flight departs at 6:30 AM, please arrive early.",
            "Call me when you finish your shift.",
            "The grocery list includes milk, eggs, and bread.",
            "Are you available for a quick chat at 2 PM?",
            "Please confirm the meeting room has been booked.",
            "I enjoyed our conversation today. Let's speak again soon.",
            "The train is delayed by 15 minutes.",
            "I will bring the presentation to the office tomorrow.",
            "Thanks for picking up the documents on your way.",
            "My mom's birthday dinner is this Saturday.",
            "Let's plan a team outing for next month.",
            "I am on my way and will arrive shortly.",
            "Please share the contact details with the new client.",
            "Our call has been moved to 4 PM.",
            "Just wanted to check in before the meeting tomorrow."
        ],
        "label": [
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham",
            "ham"
        ]
    }

    spam_df = pd.DataFrame(data)
    ham_df = pd.DataFrame(ham_data)
    return pd.concat([spam_df, ham_df], ignore_index=True)


def train_and_evaluate(X_train, X_test, y_train, y_test, classifier, name):
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("================================")
    print(f"{name} RESULTS")
    print("================================")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print()

    return classifier, accuracy


def predict_message(text, vectorizer, model):
    features = vectorizer.transform([text])
    return model.predict(features)[0]


def main():
    df = build_dataset()

    X = df["text"]
    y = df["label"]

    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_df=0.9)
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    nb_model = MultinomialNB()
    lr_model = LogisticRegression(max_iter=2000)
    svm_model = LinearSVC(max_iter=2000)

    _, nb_accuracy = train_and_evaluate(X_train, X_test, y_train, y_test, nb_model, "NAIVE BAYES")
    _, lr_accuracy = train_and_evaluate(X_train, X_test, y_train, y_test, lr_model, "LOGISTIC REGRESSION")
    _, svm_accuracy = train_and_evaluate(X_train, X_test, y_train, y_test, svm_model, "SUPPORT VECTOR MACHINE")

    best_model_name = "Naive Bayes"
    best_accuracy = nb_accuracy
    best_model = nb_model

    if lr_accuracy > best_accuracy:
        best_model_name = "Logistic Regression"
        best_accuracy = lr_accuracy
        best_model = lr_model

    if svm_accuracy > best_accuracy:
        best_model_name = "Support Vector Machine"
        best_accuracy = svm_accuracy
        best_model = svm_model

    print("================================")
    print(f"BEST MODEL: {best_model_name} ({best_accuracy:.4f})")
    print("================================")
    print()

    examples = [
        "Congratulations, your subscription has been activated. Call now to avoid cancellation.",
        "Can we reschedule our meeting to next week?",
        "You have won a free vacation! Reply YES to claim.",
        "Please send me the invoice by end of day."
    ]

    for text in examples:
        label = predict_message(text, vectorizer, best_model)
        print(f"Message: {text}")
        print(f"Predicted: {label}")
        print()


if __name__ == "__main__":
    main()
