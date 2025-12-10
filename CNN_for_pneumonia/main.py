#imports

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf


#evaluation purposes, confusion matrix and graphs with matplotlib
from sklearn.metrics import confusion_matrix, classification_report


from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping



#settings, change path for images as desired
train = "CNN for pneumonia/chest_xray/train"  #training and validation directory
test = "CNN for pneumonia/chest_xray/test"    #testing directory

img_size = (150, 150)     #resize all images to the same size
batch_size = 32           #number of images per batch


#early stopping, used to prevent validation dips
es = EarlyStopping(
    monitor='val_loss',      #watches the validation
    patience=3,              #if the validation worsens over 3 epochs then theres a rollback
    restore_best_weights=True
)

train_datagen = ImageDataGenerator(
    rescale=1./255,         #normalise images 
    rotation_range=8,       
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.15   #take 15% of data for validation purposes
)

#training subset loader
train_gen = train_datagen.flow_from_directory(
    train,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',   #only two classes. Pneumonia or normal
    subset='training'
)

#validation subset loader
val_gen = train_datagen.flow_from_directory(
    train,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    shuffle=False   #keep everything in order for the evaluation
)

#test loader with no augmentation
test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)


#the cnn model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.4),                   #reduce overfitting
    Dense(1, activation='sigmoid')  #output probability for binary class
])

#compiling 
model.compile(
    optimizer = Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy'],
)

model.summary()


#training
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,      #edit for number of epochs  
    callbacks=[es])


#evaluation and figures showing the training curve
plt.figure(figsize=(14,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy")
plt.legend(["Train", "Validation"])

plt.subplot(1,2,2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss")
plt.legend(["Train", "Validation"])

plt.tight_layout()
plt.show()


#model predictions on test data
preds = model.predict(test_gen)           #raw probability
pred_labels = (preds > 0.5).astype(int)   #convert to binary labels


#confusion matrix
cm = confusion_matrix(test_gen.classes, pred_labels)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Pneumonia"],
    yticklabels=["Normal", "Pneumonia"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

#classification report
print("\nClassification Report:\n")
print(classification_report(test_gen.classes, pred_labels,
                            target_names=["Normal", "Pneumonia"]))



#saving the model
model.save("xray_cnn_model.h5")
print("Model saved as xray_cnn_model.h5")