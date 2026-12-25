import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 1. Load and Preprocess the Dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# 2. Define Data Augmentation (Only runs during training)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# 3. Design the Improved Algorithm
inputs = layers.Input(shape=(32, 32, 3))

# Apply augmentation to inputs
x = data_augmentation(inputs)

# Conv Block 1
x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.2)(x) # Drop 20% of nodes

# Conv Block 2
x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.3)(x) # Drop 30% of nodes

# Dense Layers
x = layers.Flatten()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(10)(x)

model = models.Model(inputs=inputs, outputs=outputs)
model.summary()

# 4. Compile and Train
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Training might take slightly longer per epoch because the task is harder now, 
# but your GPU will handle it easily.
history = model.fit(x_train, y_train, epochs=25, validation_data=(x_test, y_test))
