import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import csv
import logging
from typing import List, Dict, Tuple
import numpy as np
from pathlib import Path

class CustomImageDataset(Dataset):
    """커스텀 이미지 데이터셋"""
    
    def __init__(self, data_dir: str, labels_file: str, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        
        # 라벨 파일 로드
        self._load_labels(labels_file)
        
    def _load_labels(self, labels_file: str):
        """라벨 파일 로드"""
        with open(labels_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    image_path = self.data_dir / row[0]
                    label = row[1]
                    
                    if image_path.exists():
                        self.images.append(str(image_path))
                        self.labels.append(label)
                        
                        # 클래스 인덱스 매핑
                        if label not in self.class_to_idx:
                            self.class_to_idx[label] = len(self.class_to_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]
        
        # 이미지 로드
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # 라벨을 인덱스로 변환
        label_idx = self.class_to_idx[label]
        
        return image, label_idx

class CustomTrainer:
    """커스텀 모델 훈련기"""
    
    def __init__(self, num_classes: int, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.model = None
        self.logger = logging.getLogger(__name__)
        
    def create_model(self, model_type: str = "resnet18"):
        """모델 생성"""
        if model_type == "resnet18":
            from torchvision.models import resnet18, ResNet18_Weights
            self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            # 마지막 레이어 수정
            self.model.fc = nn.Linear(self.model.fc.in_features, self.num_classes)
        elif model_type == "efficientnet":
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, self.num_classes)
        else:
            # 간단한 CNN 모델
            self.model = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(64, self.num_classes)
            )
        
        self.model.to(self.device)
        self.logger.info(f"{model_type} 모델 생성 완료 (클래스 수: {self.num_classes})")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, 
              epochs: int = 10, learning_rate: float = 0.001):
        """모델 훈련"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
        
        self.model.train()
        
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
                
                if batch_idx % 10 == 0:
                    self.logger.info(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
            
            accuracy = 100 * correct / total
            avg_loss = running_loss / len(train_loader)
            
            self.logger.info(f'Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
            
            # 검증
            if val_loader:
                val_accuracy = self.validate(val_loader)
                self.logger.info(f'Validation Accuracy: {val_accuracy:.2f}%')
            
            scheduler.step()
    
    def validate(self, val_loader: DataLoader) -> float:
        """모델 검증"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy
    
    def save_model(self, path: str):
        """모델 저장"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'model_type': self.model.__class__.__name__
        }, path)
        self.logger.info(f"모델이 저장되었습니다: {path}")
    
    def load_model(self, path: str):
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"모델이 로드되었습니다: {path}")

def train_custom_model(data_dir: str, labels_file: str, output_dir: str, 
                      model_type: str = "resnet18", epochs: int = 10):
    """커스텀 모델 훈련 함수"""
    
    # 데이터 변환 정의
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 데이터셋 로드
    dataset = CustomImageDataset(data_dir, labels_file, transform)
    
    # 데이터로더 생성
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)
    
    # 훈련기 생성
    trainer = CustomTrainer(len(dataset.class_to_idx))
    trainer.create_model(model_type)
    
    # 훈련 실행
    trainer.train(train_loader, epochs=epochs)
    
    # 모델 저장
    output_path = os.path.join(output_dir, f"custom_model_{model_type}.pth")
    trainer.save_model(output_path)
    
    # 클래스 정보 저장
    class_info_path = os.path.join(output_dir, "class_mapping.json")
    import json
    with open(class_info_path, 'w', encoding='utf-8') as f:
        json.dump(dataset.class_to_idx, f, ensure_ascii=False, indent=2)
    
    return output_path, class_info_path

if __name__ == "__main__":
    # 사용 예시
    data_dir = "data/training/x_train"
    labels_file = "data/training/y_train/labels.csv"
    output_dir = "data/training/models"
    
    # 훈련 실행
    model_path, class_path = train_custom_model(
        data_dir=data_dir,
        labels_file=labels_file,
        output_dir=output_dir,
        model_type="resnet18",
        epochs=20
    )
    
    print(f"훈련 완료! 모델: {model_path}")
    print(f"클래스 매핑: {class_path}")
