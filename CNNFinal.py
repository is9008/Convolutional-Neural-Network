import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import RMSprop
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, confusion_matrix
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import random
import seaborn as sns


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


cnn_model = Sequential([
    Conv2D(32, (3, 3), activation='relu', kernel_regularizer=l2(0.001), input_shape=(64, 64, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu', kernel_regularizer=l2(0.001)),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu', kernel_regularizer=l2(0.001)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(512, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.5),
    Dense(len(label_encoder.classes_), activation='softmax')
])


cnn_model.compile(optimizer=RMSprop(learning_rate=0.000846), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])


history = cnn_model.fit(
    datagen.flow(train_images_split, train_labels_split, batch_size=32),
    epochs=10,
    validation_data=(val_images, val_labels)
)

#accurasy
plt.figure(figsize=(8, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy')
plt.show()

# loss
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Model Loss')
plt.show()



cnn_model.save("cnn_model.h5")

'''

TESTING


'''
test_dir = r"C:\Users\ismai\OneDrive - FH Dortmund\Desktop\Projektarbeit1+2\database\fruits-360_dataset_100x100\fruits-360\Test"

test_images, test_labels = load_images_from_directory(test_dir, max_images_per_class=20)
test_labels_encoded = label_encoder.transform(test_labels)
test_labels_categorical = to_categorical(test_labels_encoded)
test_images = test_images.astype('float32') / 255.0


test_loss, test_accuracy = cnn_model.evaluate(test_images, test_labels_categorical)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


y_pred = cnn_model.predict(test_images)
y_pred_classes = np.argmax(y_pred, axis=1)  


f1_macro = f1_score(test_labels_encoded, y_pred_classes, average='macro')
print(f"Macro-Averaged F1 score: {f1_macro:.4f}")



'''
confusion Matrix
'''

cm = confusion_matrix(test_labels_encoded, y_pred_classes)

num_classes_per_plot = 25
for start in range(0, len(label_encoder.classes_), num_classes_per_plot):
    subset_cm = cm[start:start + num_classes_per_plot, start:start + num_classes_per_plot]
    subset_classes = label_encoder.classes_[start:start + num_classes_per_plot]
    plt.figure(figsize=(20, 20))
    sns.heatmap(subset_cm, annot=True, fmt='d', cmap='Blues', xticklabels=subset_classes, yticklabels=subset_classes)
    plt.title(f'Confusion Matrix (Classes {start + 1} - {start + len(subset_classes)})')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.show()

'''
examples samples
'''

sample_indexes = [0, 1, 2, 3, 20, 50, 700, 230]
for sampleindex in sample_indexes:
    if sampleindex >= len(test_images):
        continue
    sample_image = test_images[sampleindex]
    sample_truelabel = test_labels[sampleindex]
    sample_predicted_probs = cnn_model.predict(sample_image[np.newaxis, ...])
    sample_predicted_label = label_encoder.inverse_transform([np.argmax(sample_predicted_probs)])

    plt.imshow(cv2.cvtColor((sample_image * 255).astype('uint8'), cv2.COLOR_BGR2RGB))
    plt.title(f"true Label: {sample_truelabel}, Predicted: {sample_predicted_label[0]}")
    plt.axis('off')
    plt.show()

    print(f"Sample {sampleindex + 1}:")
    print(f"  True label: {sample_truelabel}")
    print(f"  Predicted: {sample_predicted_label[0]}")
    print("-" * 40)
