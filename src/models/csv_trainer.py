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
import requests
from io import BytesIO

class CSVImageDataset(Dataset):
    """CSV 파일 기반 이미지 데이터셋"""
    
    def __init__(self, x_train_csv: str, y_train_csv: str, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        
        # CSV 파일들 로드
        self._load_data(x_train_csv, y_train_csv)
        
    def _load_data(self, x_train_csv: str, y_train_csv: str):
        """CSV 파일에서 데이터 로드"""
        # x_train.csv 로드 (이미지링크.jpg, 카테고리)
        x_data = {}
        with open(x_train_csv, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    image_link = row[0].strip()
                    category = row[1].strip()
                    x_data[image_link] = category
        
        # y_train.csv 로드 (카테고리 목록)
        categories = []
        with open(y_train_csv, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0].strip():
                    categories.append(row[0].strip())
        
        # 클래스 인덱스 매핑 생성
        unique_categories = list(set(categories))
        self.class_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
        
        # 데이터 정리
        for image_link, category in x_data.items():
            if category in self.class_to_idx:
                self.images.append(image_link)
                self.labels.append(category)
        
        print(f"로드된 이미지 수: {len(self.images)}")
        print(f"카테고리 수: {len(self.class_to_idx)}")
        print(f"카테고리: {list(self.class_to_idx.keys())}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_link = self.images[idx]
        label = self.labels[idx]
        
        # 이미지 로드 (URL 또는 로컬 파일)
        try:
            if image_link.startswith(('http://', 'https://')):
                # URL에서 이미지 다운로드
                response = requests.get(image_link, timeout=10)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                # 로컬 파일에서 이미지 로드
                image = Image.open(image_link).convert('RGB')
        except Exception as e:
            print(f"이미지 로드 실패: {image_link}, 오류: {e}")
            # 기본 이미지 생성 (빈 이미지)
            image = Image.new('RGB', (224, 224), color='black')
        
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
        elif model_type == "resnet50":
            from torchvision.models import resnet50, ResNet50_Weights
            self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            self.model.fc = nn.Linear(self.model.fc.in_features, self.num_classes)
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
    
    def predict(self, image: Image.Image, class_to_idx: Dict[str, int]) -> List[Dict[str, float]]:
        """이미지 예측"""
        self.model.eval()
        
        # 이미지 전처리
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        # 결과 정리
        idx_to_class = {idx: class_name for class_name, idx in class_to_idx.items()}
        results = []
        
        for idx, prob in enumerate(probabilities[0]):
            class_name = idx_to_class[idx]
            confidence = prob.item()
            results.append({
                "category": class_name,
                "confidence": round(confidence, 4)
            })
        
        # 신뢰도 순으로 정렬
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results

def train_custom_model(x_train_csv: str, y_train_csv: str, output_dir: str, 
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
    dataset = CSVImageDataset(x_train_csv, y_train_csv, transform)
    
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
    
    return output_path, class_info_path, dataset.class_to_idx

if __name__ == "__main__":
    # 사용 예시
    x_train_csv = "data/training/x_train.csv"
    y_train_csv = "data/training/y_train.csv"
    output_dir = "data/training/models"
    
    # 훈련 실행
    model_path, class_path, class_mapping = train_custom_model(
        x_train_csv=x_train_csv,
        y_train_csv=y_train_csv,
        output_dir=output_dir,
        model_type="resnet18",
        epochs=20
    )
    
    print(f"훈련 완료! 모델: {model_path}")
    print(f"클래스 매핑: {class_path}")
    print(f"클래스 목록: {list(class_mapping.keys())}")
