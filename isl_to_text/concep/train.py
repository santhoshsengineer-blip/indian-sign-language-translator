import os
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Initialize Mediapipe for hand and pose detection
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
hands = mp_hands.Hands()
pose = mp_pose.Pose()

# Extract keypoints from the image
def extract_keypoints(image):
    keypoints = []
    
    # Hand keypoints
    hand_results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.append([lm.x, lm.y, lm.z])
    
    # Body keypoints
    pose_results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if pose_results.pose_landmarks:
        for lm in pose_results.pose_landmarks.landmark:
            keypoints.append([lm.x, lm.y, lm.z])
    
    return np.array(keypoints).flatten()  # Flatten to a 1D array

# Dataset class to load keypoints and labels
class ISLDataset(Dataset):
    def __init__(self, keypoints, labels):
        self.keypoints = keypoints
        self.labels = labels
    
    def __len__(self):
        return len(self.keypoints)
    
    def __getitem__(self, idx):
        return torch.tensor(self.keypoints[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)

# Neural Network Model
class ISLModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ISLModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Load and preprocess dataset
def load_dataset(dataset_folder):
    keypoints_data = []
    labels_data = []
    
    # Read images and extract labels
    for image_file in os.listdir(dataset_folder):
        if image_file.endswith('.jpg'):
            label = image_file.split('-')[0]  # Extract label from filename
            
            # Load image
            image_path = os.path.join(dataset_folder, image_file)
            image = cv2.imread(image_path)
            
            # Extract keypoints
            keypoints = extract_keypoints(image)
            if keypoints.size > 0:
                keypoints_data.append(keypoints)
                labels_data.append(label)
    
    return np.array(keypoints_data), np.array(labels_data)

# Training function
def train_model(model, dataloader, criterion, optimizer, num_epochs=10):
    for epoch in range(num_epochs):
        running_loss = 0.0
        for keypoints_batch, labels_batch in dataloader:
            optimizer.zero_grad()
            outputs = model(keypoints_batch)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f'Epoch {epoch+1}, Loss: {running_loss/len(dataloader)}')

# Main function
def main():
    # Path to dataset folder containing images
    dataset_folder = '/home/akash/python/sih/Dataset_train1'
    
    # Load dataset
    keypoints, labels = load_dataset(dataset_folder)
    
    # Encode labels as numeric values
    label_encoder = LabelEncoder()
    numeric_labels = label_encoder.fit_transform(labels)
    
    # Split into training and validation sets
    keypoints_train, keypoints_val, labels_train, labels_val = train_test_split(
        keypoints, numeric_labels, test_size=0.2, random_state=42
    )
    
    # Create datasets and dataloaders
    train_dataset = ISLDataset(keypoints_train, labels_train)
    val_dataset = ISLDataset(keypoints_val, labels_val)
    
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize model, loss function, and optimizer
    input_size = keypoints_train.shape[1]  # Number of keypoints
    num_classes = len(np.unique(numeric_labels))  # Number of ISL classes
    model = ISLModel(input_size, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train the model
    train_model(model, train_dataloader, criterion, optimizer, num_epochs=10)
    
    # Save the model
    torch.save(model.state_dict(), 'isl_model.pth')
    torch.save(label_encoder, 'label_encoder.pkl')
    print('Model and label encoder saved.')

if __name__ == '__main__':
    main()
