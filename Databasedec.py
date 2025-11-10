import os
import matplotlib.pyplot as plt
from PIL import Image 

# paths
training_dir = r"C:\Users\ismai\OneDrive - FH Dortmund\Desktop\Projektarbeit1+2\database\fruits-360_dataset_100x100\fruits-360\Training"
test_dir = r"C:\Users\ismai\OneDrive - FH Dortmund\Desktop\Projektarbeit1+2\database\fruits-360_dataset_100x100\fruits-360\Test"

'''
Corrupted files
'''
corrupted_files = []
for dataset_dir in [training_dir, test_dir]:
    if not os.path.isdir(dataset_dir):
        continue
    dataset_folder = os.path.basename(dataset_dir)
    for class_name in os.listdir(dataset_dir):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for filename in os.listdir(class_dir):
            file_path = os.path.join(class_dir, filename)
            try:
                with Image.open(file_path) as img:
                    img.verify()
            except Exception:
                rel_path = f"{dataset_folder}/{class_name}/{filename}"
                corrupted_files.append((file_path, rel_path))


if corrupted_files:
    print(f"\nfound {len(corrupted_files)} corrupted image file:")
    for _, rel_path in corrupted_files:
        print(f"  {rel_path}")
else:
    print("\nno corrupted images found.")


for file_path, rel_path in corrupted_files:
    try:
        os.remove(file_path)
        print(f"deleted corrupted file: {rel_path}")
    except Exception as e:
        print(f"error deleting  it file {rel_path}: {e}")





'''
Counting Files & Max+Min
'''




def count_files_in_folders(directory):
    class_counts = {}
    for folder in os.listdir(directory):
        folder_path = os.path.join(directory, folder)
        if os.path.isdir(folder_path):
            num_files = len([f for f in os.listdir(folder_path) if f.endswith('.jpg')])
            class_counts[folder] = num_files
    return class_counts


train_counts = count_files_in_folders(training_dir)
test_counts = count_files_in_folders(test_dir)


train_min, train_max = (min(train_counts.values()), max(train_counts.values())) if train_counts else (0, 0)
num_train_classes = len(train_counts)


test_min, test_max = (min(test_counts.values()), max(test_counts.values())) if test_counts else (0, 0)
num_test_classes = len(test_counts)



'''

Graph

'''



train_classes, train_images_per_class = list(train_counts.keys()), list(train_counts.values())


plt.figure(figsize=(45, 35))
plt.bar(train_classes, train_images_per_class, color='blue')
plt.xlabel("Class", fontsize=40) 
plt.ylabel("Number of Images", fontsize=40) 
plt.title("")  
plt.xticks(rotation=90)  
plt.yticks(fontsize=35) 
plt.show()

test_classes, test_images_per_class = list(test_counts.keys()), list(test_counts.values())

plt.figure(figsize=(45, 35))
plt.bar(test_classes, test_images_per_class, color='green')
plt.xlabel("Class", fontsize=40)
plt.ylabel("Number of Images", fontsize=40)
plt.title("")
plt.xticks(rotation=90)
plt.yticks(fontsize=35)
plt.show()

'''
Results
'''

print("Training Dataset:")
for cls, count in train_counts.items():
    print(f"  {cls}: {count} Images")
print(f"\nMinimum pro class (Training): {train_min}")
print(f"Maximum pro class (Training): {train_max}")
print(f"sum of Training class: {num_train_classes}")


print("\nTest Dataset:")
for cls, count in test_counts.items():
    print(f"  {cls}: {count} Images")
print(f"\nMinimum pro class (Test): {test_min}")
print(f"Maximum pro class (Test): {test_max}")
print(f"sum of Test class: {num_test_classes}")
