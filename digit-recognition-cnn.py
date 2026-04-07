# ==============================
# 1️⃣ Basic Libraries
# ==============================
import os
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 2️⃣ TensorFlow / Keras
# ==============================
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.datasets import mnist

# ==============================
# 3️⃣ Load MNIST Data
# ==============================
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# ==============================
# 4️⃣ Show Sample Images
# ==============================
n = 10
plt.figure(figsize=(20, 4))

for i in range(n):
    ax = plt.subplot(2, n, i+1)
    plt.imshow(X_test[i], cmap="gray")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.show()
plt.close()

# ==============================
# 5️⃣ Normalize (0-1 Scaling)
# ==============================
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# ==============================
# 6️⃣ Reshape for CNN (4D Tensor)
# ==============================
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# ==============================
# 7️⃣ One-Hot Encoding Labels
# ==============================
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# ==============================
# 8️⃣ Build CNN Model
# ==============================
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3,3), padding="same", activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), padding="same", activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# ==============================
# 9️⃣ Compile Model
# ==============================
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==============================
# 🔟 Callbacks
# ==============================
os.makedirs("models", exist_ok=True)

checkpoint = ModelCheckpoint(
    "models/best_mnist_cnn.h5",
    save_best_only=True,
    monitor="val_accuracy"
)



# ==============================
# 1️⃣1️⃣ Train Model
# ==============================
history = model.fit(
    X_train,
    y_train,
    validation_split=0.1,
    epochs=10,
    batch_size=128,
    callbacks=[checkpoint],
    verbose=1
)

# ==============================
# 1️⃣2️⃣ Evaluate Model
# ==============================
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

# ==============================
# 1️⃣3️⃣ Save Final Model
# ==============================
model.save("models/final_mnist_cnn.h5")
print("Model saved successfully!")



