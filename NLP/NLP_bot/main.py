import random
import json
import pickle
import re
from pathlib import Path
import numpy as np

BOT_DIR = Path(__file__).resolve().parent
intents_path = BOT_DIR / "Data" / "intents.json"

if not intents_path.exists():
    intents_path = Path("Data/intents.json")

with open(intents_path, "r", encoding="utf-8") as f:
    intents = json.load(f)

words = []
classes = []
documents = []
ignore_letters = ["?", "!", ".", ","]

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        word_list = tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent["tag"]))
        if intent["tag"] not in classes:
            classes.append(intent["tag"])

words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

pickle.dump(words, open(BOT_DIR / "words.pkl", "wb"))
pickle.dump(classes, open(BOT_DIR / "classes.pkl", "wb"))

training = []
output_empty = [0] * len(classes)

for document in documents:
    bag = []
    word_patterns = document[0]
    for word in words:
        bag.append(1) if word in word_patterns else bag.append(0)

    output_row = list(output_empty)
    output_row[classes.index(document[1])] = 1
    training.append(bag + output_row)

random.shuffle(training)
training = np.array(training)

train_x = training[:, : len(words)]
train_y = training[:, len(words) :]

# Try TensorFlow first; if unavailable, use Scikit-Learn MLPClassifier
try:
    import tensorflow as tf
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Dense(128, input_shape=(len(train_x[0]),), activation="relu"))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(64, activation="relu"))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(len(train_y[0]), activation="softmax"))

    sgd = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=sgd, metrics=["accuracy"])

    hist = model.fit(
        np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1
    )
    model.save(BOT_DIR / "chatbot_model.h5", hist)
    print("Saved TensorFlow model to chatbot_model.h5")
except ImportError:
    from sklearn.neural_network import MLPClassifier
    y_labels = [classes.index(doc[1]) for doc in documents]
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=42)
    clf.fit(train_x, y_labels)
    with open(BOT_DIR / "chatbot_model.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved Scikit-Learn Neural Network to chatbot_model.pkl")

print("Done training NLP chatbot.")
