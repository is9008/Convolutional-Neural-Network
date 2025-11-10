import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import random
import matplotlib.pyplot as plt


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

HT 3
'''
search_iterations = 5
best_accuracy = 0
best_params = None
best_history = None
best_model = None  

for i in range(search_iterations):
    lr = 10**random.uniform(-4, -3)  # lr betw 0.0001 and 0.01
    optimizer_choice = random.choice(['adam', 'rmsprop'])
    optimizer = Adam(learning_rate=lr) if optimizer_choice == 'adam' else RMSprop(learning_rate=lr)
    batch_size = random.choice([16, 32, 64, 128])
    
   
    cnn_model = Sequential([
        Conv2D(32, (3,3), activation='relu', kernel_regularizer=l2(0.001), input_shape=(64, 64, 3)),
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
    
    cnn_model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    print(f"Iteration {i+1}: Optimizer={optimizer_choice}, LR={lr:.6f}, Batch Size={batch_size}")
    
    
    history = cnn_model.fit(
        datagen.flow(train_images_split, train_labels_split, batch_size=batch_size),
        epochs=10, 
        validation_data=(val_images, val_labels),
        verbose=1
    )
    
    val_accuracy = max(history.history['val_accuracy'])
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_params = (optimizer_choice, lr, batch_size)
        best_history = history  
        best_model = cnn_model  



print(f"Best combination: Optimizer={best_params[0]}, LR={best_params[1]:.6f}, Batch Size={best_params[2]}, "
      f" Best Validation Accuracy={best_accuracy:.4f}")

'''
Grph

'''


plt.figure(figsize=(8, 6))
plt.plot(best_history.history['accuracy'], label='Training Accuracy')
plt.plot(best_history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('')
plt.show()


