import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report
import io

# Label map
label_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", 
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

st.title("👗 AI Fashion Classifier (CNN + Fashion-MNIST)")

# Load and preprocess data
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Model creation (cached so it won't retrain every time)
@st.cache_resource
def train_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(x_train, y_train_cat, epochs=5, batch_size=64, validation_data=(x_test, y_test_cat), verbose=0)
    return model, history

# Train model and show output
with st.spinner("Training model... (5 epochs)"):
    model, history = train_model()
st.success("Model trained!")

# Accuracy & Loss plots
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(history.history['accuracy'], label='Train Acc')
ax[0].plot(history.history['val_accuracy'], label='Val Acc')
ax[0].legend(); ax[0].set_title('Accuracy')

ax[1].plot(history.history['loss'], label='Train Loss')
ax[1].plot(history.history['val_loss'], label='Val Loss')
ax[1].legend(); ax[1].set_title('Loss')
st.pyplot(fig)

# Preview Prediction
index = st.slider("Select image index to test", 0, 9999, 0)
prediction = model.predict(np.expand_dims(x_test[index], axis=0))
predicted_label = np.argmax(prediction)

st.image(x_test[index].reshape(28, 28), caption=f"True: {label_names[y_test[index]]} | Predicted: {label_names[predicted_label]}", width=150)

# Show Confusion Matrix
if st.button("Show Confusion Matrix"):
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    cm = confusion_matrix(y_test, y_pred_classes)
    fig_cm, ax_cm = plt.subplots(figsize=(10, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_names, yticklabels=label_names, cmap='Blues', ax=ax_cm)
    st.pyplot(fig_cm)
#to run use & "C:/Program Files/Python312/python.exe" -m streamlit run "app.py"
# (Your python saved path and code path)