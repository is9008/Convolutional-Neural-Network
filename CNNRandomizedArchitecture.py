import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import random


training_dir = r"C:\Users\ismai\OneDrive - FH Dortmund\Desktop\Projektarbeit1+2\database\fruits-360_dataset_100x100\fruits-360\Training"



def load_images_from_directory(directory_path, img_size=(64, 64), max_images_per_class=None):
    images, labels = [], []
    for folder in os.listdir(directory_path):
        folder_path = os.path.join(directory_path, folder)
        if os.path.isdir(folder_path):
            class_images = []
            for img_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_file)
                if img_file.endswith((".jpg")):
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, img_size)
                        class_images.append(img)
            if max_images_per_class:
                class_images = random.sample(class_images, min(max_images_per_class, len(class_images)))
            images.extend(class_images)
            labels.extend([folder] * len(class_images))
    return np.array(images), labels


train_images, train_labels = load_images_from_directory(training_dir, max_images_per_class=80)
label_encoder = LabelEncoder()
train_labels_encoded = label_encoder.fit_transform(train_labels)
train_labels_categorical = to_categorical(train_labels_encoded)


train_images = train_images.astype('float32') / 255.0


train_images_split, val_images, train_labels_split, val_labels = train_test_split(
    train_images, train_labels_categorical, test_size=0.2, random_state=42
)

# fixed
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    vertical_flip=False
)
datagen.fit(train_images_split)

'''
###
HYPERPARAMETER 2 TUNING
conv1 2 3 dropout and dense layer

###
'''
filter_options = [16, 32, 64, 128]
dropout_options = [0.5, 0.3]
dense_options = [128, 256, 512]


search_iterations = 5
best_accuracy = 0
best_params = None
best_history = None
best_model = None


for i in range(search_iterations):

    filters_1 = random.choice(filter_options)
    filters_2 = random.choice(filter_options)
    filters_3 = random.choice(filter_options)
    dropout_rate = random.choice(dropout_options)
    dense_units = random.choice(dense_options)
    
    print(f"Iteration {i+1}: selected Hyperparameters: Conv1: {filters_1}, Conv2: {filters_2}, Conv3: {filters_3}, Dense: {dense_units}, Dropout: {dropout_rate}")
    
    #here filters and dense and drop out , flatter max pooling acitaviton etc... remain the same
    cnn_model = Sequential([
        Conv2D(filters_1, (3,3), activation='relu', kernel_regularizer=l2(0.001), input_shape=(64, 64, 3)),
        MaxPooling2D((2,2)),
        Conv2D(filters_2, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        MaxPooling2D((2,2)),
        Conv2D(filters_3, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(dense_units, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(dropout_rate),
        Dense(len(label_encoder.classes_), activation='softmax')
    ])
    
  
    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
  
    history = cnn_model.fit(
        datagen.flow(train_images_split, train_labels_split, batch_size=32),
        epochs=10,
        validation_data=(val_images, val_labels),
        verbose=1  
    )
    
  
    current_val_acc = max(history.history['val_accuracy'])
    print(f"Iteration {i+1}: validation Accuracy = {current_val_acc:.4f}")
    

    if current_val_acc > best_accuracy:
        best_accuracy = current_val_acc
        best_params = (filters_1, filters_2, filters_3, dense_units, dropout_rate)
        best_history = history
        best_model = cnn_model


print("\nBest combination:")
print(f"  Conv1 filters: {best_params[0]}, Conv2 filters: {best_params[1]}, Conv3 filters: {best_params[2]},")
print(f"  Dense units: {best_params[3]}, Dropout rate: {best_params[4]}")
print(f"Best validation Accuracy = {best_accuracy:.4f}")


'''
Graph
'''



plt.figure(figsize=(8, 6))
plt.plot(best_history.history['accuracy'], label='training Accuracy')
plt.plot(best_history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('')
plt.show()
