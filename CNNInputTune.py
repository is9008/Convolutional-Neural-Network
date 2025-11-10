import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import random


training_dir = r"C:\Users\ismai\OneDrive - FH Dortmund\Desktop\Projektarbeit1+2\database\fruits-360_dataset_100x100\fruits-360\Training"


'''
Feature extraction with input size tuning
'''
def load_images_from_directory(directory_path, img_size, max_images_per_class=None):
    images, labels = [], []
    for folder in os.listdir(directory_path):
        folder_path = os.path.join(directory_path, folder)
        if os.path.isdir(folder_path):
            class_images = []
            for img_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_file)
                if img_file.endswith(".jpg"):
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, (img_size, img_size))
                        class_images.append(img)
            if max_images_per_class:
                class_images = random.sample(class_images, min(max_images_per_class, len(class_images)))
            images.extend(class_images)
            labels.extend([folder] * len(class_images))
    return np.array(images), labels 

'''
Input size tuning
'''
image_sizes = [84, 64, 32]  
best_accuracy = 0
best_size = None
best_model = None
best_history = None

for img_size in image_sizes:
    print(f"\nTesting Image Size: {img_size}x{img_size}")

  
    train_images, train_labels = load_images_from_directory(training_dir, img_size, max_images_per_class=80)
    label_encoder = LabelEncoder()
    train_labels_encoded = label_encoder.fit_transform(train_labels)
    train_labels_categorical = to_categorical(train_labels_encoded)
    
    train_images = train_images.astype('float32') / 255.0  


    '''
 
    '''
    cnn_model = Sequential([
        Conv2D(32, (3,3), activation='relu', kernel_regularizer=l2(0.001), input_shape=(img_size, img_size, 3)),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        MaxPooling2D((2,2)),
        Conv2D(128, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.5),
        Dense(len(label_encoder.classes_), activation='softmax')
    ])

    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = cnn_model.fit(train_images, train_labels_categorical, epochs=10, batch_size=32, validation_split=0.2)


    current_val_acc = max(history.history['val_accuracy'])
    print(f"Image Size {img_size}x{img_size} - Best validation Accuracy: {current_val_acc:.4f}")

    if current_val_acc > best_accuracy:
        best_accuracy = current_val_acc
        best_size = img_size
        best_model = cnn_model
        best_history = history

print(f"\nBest Image Size: {best_size}x{best_size} with Validation Accuracy: {best_accuracy:.4f}")


