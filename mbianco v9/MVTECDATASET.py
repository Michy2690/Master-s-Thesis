import os
from PIL import Image
from torch.utils.data import Dataset#, DataLoader
import torchvision.transforms as transforms
import torch
import pdb
import pickle
import copy
import numpy as np

class MVTecDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train'):
        """
        Args:
            root_dir (string): Directory with all the dataset.
            category (string): Category to load (e.g., 'bottle', 'carpet').
            transform (callable, optional): Optional transform to be applied
                on a sample.
            mode (string): 'train' or 'test'. Determines which dataset to load.
        """
        self.classes = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper']
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode

        self.data, self.targets = self._load_data_and_targets()

    def _load_data_and_targets(self):
        image_paths = []
        labels = []
        mode_dir = 'train' if self.mode == 'train' else 'test'
        mode = 'TRAIN' if self.mode == 'train' else 'TEST'
        """
        if mode == 'TRAIN':
            for cat_number, cat in enumerate(self.classes):
                print(cat)
                image_paths = []
                #labels = []
                category_dir = os.path.join(self.root_dir, cat, mode_dir, 'good')
                for img_file in os.listdir(category_dir):
                    #if img_file == '210.png':
                        #break
                    if img_file.endswith(('png', 'jpg', 'jpeg')):
                        image_paths.append(os.path.join(category_dir, img_file))
                        #labels.append(cat_number)
                images = [Image.open(img_path).convert("RGB").resize((512, 512)) for img_path in image_paths]
                images = np.array(images)
                #print(type(images))
                print(images.shape)
                
                with open('./DATA/{}/{}_512.pkl'.format(mode, cat), 'wb') as file:
                    pickle.dump(images, file)
        else:
            for cat_number, cat in enumerate(self.classes):
                print(cat)
                image_paths = []
                labels = []
                for c in os.listdir(os.path.join(self.root_dir, cat, mode_dir)):
                    category_dir = os.path.join(self.root_dir, cat, mode_dir, c)
                    if c == 'good':
                        label = 0
                    else:
                        label = 1
                    for img_file in os.listdir(category_dir):
                        if img_file.endswith(('png', 'jpg', 'jpeg')):
                            image_paths.append(os.path.join(category_dir, img_file))
                            labels.append(label)
                images = [Image.open(img_path).convert("RGB").resize((512, 512)) for img_path in image_paths]
                images = np.array(images)
                print(len(images))
                print(len(labels))
                
                with open('./DATA/{}/{}_512.pkl'.format(mode, cat), 'wb') as file:
                    pickle.dump(images, file)
                with open('./DATA/{}/{}_512_labels.pkl'.format(mode, cat), 'wb') as file:
                    pickle.dump(labels, file)
        """

        for cat_number, cat in enumerate(self.classes):
            PATH = '{}/DATA/{}/{}_512.pkl'.format(self.root_dir, mode, cat)
            
            with open(PATH, 'rb') as file:
                read = pickle.load(file)
                #print(read.shape)
                num = read.shape[0]
                if cat_number == 0:
                    images = copy.deepcopy(read)
                else:
                    images = np.concatenate((images, read), axis=0)
            labels.extend([cat_number for i in range(num)])
            #print(labels)
        
        
        # Load all images into a list
        #images = [Image.open(img_path).convert("RGB") for img_path in image_paths]

        return images, labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.targets[idx]

        if self.transform:
            image = self.transform(Image.fromarray(image))

        return image, label


# Example usage
"""
if __name__ == "__main__":
    root_dir = './'
    category = 0 #'bottle'
    transform = transforms.Compose([
        #transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    categories = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper']

    #train_dataset = MVTecDataset(root_dir=root_dir, transform=transform, mode='train')
    train_dataset = MVTecDataset(root_dir=root_dir, transform=transform, mode='train')
    print("--------------")
    test_dataset = MVTecDataset(root_dir=root_dir, transform=transform, mode='test')
    print(test_dataset.data.shape)

    #train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    #test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    #pdb.set_trace()
    # Iterate through the data
    #print(train_dataset.data.shape)
    #print(type(train_dataset.targets))
    #print(len(train_loader))
    #print(len(train_dataset))
    #print(train_dataset.mean(axis=(0,1,2)) / 255)
    #print(train_dataset.std(axis=(0,1,2)) / 255)
"""