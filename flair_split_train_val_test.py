
# https://github.com/Aravinda89/split_train_eval_test/blob/main/split_train_val_test.py

import os
import random
import shutil

DATA_DIR = "F:\kanyamahanga" + '/'


flair_aerial_path = DATA_DIR + "FLAIR/flair_aerial_train/"
flair_sen_path = DATA_DIR +  "FLAIR/flair_sen_train/"
flair_labels_path = DATA_DIR +  "FLAIR/flair_labels_train/"

# path to destination folders
train_folder_aerial = os.path.join(flair_aerial_path, 'flair_aerial_train')
test_folder_aerial = os.path.join(flair_aerial_path, 'flair_aerial_test')

train_folder_sen = os.path.join(flair_sen_path, 'flair_sen_train')
test_folder_sen = os.path.join(flair_sen_path, 'flair_sen_test')

train_folder_labels = os.path.join(flair_labels_path, 'flair_labels_train')
test_folder_labels = os.path.join(flair_labels_path, 'flair_labels_test')

# Create a list of image filenames in 'flair_aerial_path'
imgs_list = [filename for filename in os.listdir(flair_aerial_path)]

# Sets the random seed 
random.seed(42)

# Shuffle the list of image filenames
random.shuffle(imgs_list)

# determine the number of images for each set
train_size = int(len(imgs_list) * 0.7)
val_size = int(len(imgs_list) * 0.15)
test_size = int(len(imgs_list) * 0.15)

# Create destination folders if they don't exist
for folder_path in [train_folder_aerial, test_folder_aerial]:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

for folder_path in [train_folder_sen, test_folder_sen]:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

for folder_path in [train_folder_labels, test_folder_labels]:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

# Copy image files to destination folders
for i, f in enumerate(imgs_list):
    if i < train_size:
        dest_folder_aerial = train_folder_aerial
        dest_folder_sen = train_folder_sen
        dest_folder_labels = train_folder_labels
    else:
        dest_folder_aerial = test_folder_aerial
        dest_folder_sen = test_folder_sen
        dest_folder_labels = test_folder_labels
    
    shutil.copytree(os.path.join(flair_aerial_path, f), os.path.join(dest_folder_aerial, f), dirs_exist_ok=True)
    shutil.copytree(os.path.join(flair_sen_path, f), os.path.join(dest_folder_sen, f), dirs_exist_ok=True)
    shutil.copytree(os.path.join(flair_labels_path, f), os.path.join(dest_folder_labels, f), dirs_exist_ok=True)

