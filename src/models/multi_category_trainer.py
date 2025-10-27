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

class MultiCategoryDataset(Dataset):
    """다중 카테고리 이미지 데이터셋 (영어 3개 + 한국어 3개)"""
    
    def __init__(self, x_train_csv: str, y_train_csv: str, transform=None):
        self.transform = transform
        self.images = []
        self.english_categories = []
        self.korean_categories = []
        self.category_to_idx = {}
        
        # CSV 파일들 로드
        self._load_data(x_train_csv, y_train_csv)
        
    def _load_data(self, x_train_csv: str, y_train_csv: str):
        """CSV 파일에서 데이터 로드"""
        # y_train.csv에서 카테고리 목록 로드
        categories_data = []
        with open(y_train_csv, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 6:  # 영어 3개 + 한국어 3개
                    categories_data.append(row)
        
        # 카테고리 인덱스 매핑 생성
        all_categories = []
        for row in categories_data:
            all_categories.extend(row[:3])  # 영어 카테고리
            all_categories.extend(row[3:])  # 한국어 카테고리
        
        unique_categories = list(set(all_categories))
        self.category_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
        
        # x_train.csv 로드
        with open(x_train_csv, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)  # 헤더 스킵
            
            for row in reader:
                if len(row) >= 7:  # 이미지링크 + 영어 3개 + 한국어 3개
                    image_link = row[0].strip()
                    english_cats = [row[1].strip(), row[2].strip(), row[3].strip()]
                    korean_cats = [row[4].strip(), row[5].strip(), row[6].strip()]
                    
                    self.images.append(image_link)
                    self.english_categories.append(english_cats)
                    self.korean_categories.append(korean_cats)
        
        print(f"로드된 이미지 수: {len(self.images)}")
        print(f"총 카테고리 수: {len(self.category_to_idx)}")
        print(f"영어 카테고리 예시: {self.english_categories[0] if self.english_categories else 'None'}")
        print(f"한국어 카테고리 예시: {self.korean_categories[0] if self.korean_categories else 'None'}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_link = self.images[idx]
        english_cats = self.english_categories[idx]
        korean_cats = self.korean_categories[idx]
        
        # 이미지 로드
        try:
            if image_link.startswith(('http://', 'https://')):
                response = requests.get(image_link, timeout=10)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                image = Image.open(image_link).convert('RGB')
        except Exception as e:
            print(f"이미지 로드 실패: {image_link}, 오류: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        # 멀티라벨 생성 (6개 카테고리에 대한 원핫 인코딩)
        labels = torch.zeros(len(self.category_to_idx))
        for cat in english_cats + korean_cats:
            if cat in self.category_to_idx:
                labels[self.category_to_idx[cat]] = 1
        
        return image, labels

class MultiCategoryTrainer:
    """다중 카테고리 모델 훈련기"""
    
    def __init__(self, num_categories: int, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_categories = num_categories
        self.model = None
        self.logger = logging.getLogger(__name__)
        
    def create_model(self, model_type: str = "resnet18"):
        """모델 생성"""
        if model_type == "resnet18":
            from torchvision.models import resnet18, ResNet18_Weights
            self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.model.fc = nn.Linear(self.model.fc.in_features, self.num_categories)
        elif model_type == "resnet50":
            from torchvision.models import resnet50, ResNet50_Weights
            self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            self.model.fc = nn.Linear(self.model.fc.in_features, self.num_categories)
        elif model_type == "efficientnet":
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, self.num_categories)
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
                nn.Linear(64, self.num_categories)
            )
        
        self.model.to(self.device)
        self.logger.info(f"{model_type} 모델 생성 완료 (카테고리 수: {self.num_categories})")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, 
              epochs: int = 10, learning_rate: float = 0.001):
        """모델 훈련 (멀티라벨 분류)"""
        criterion = nn.BCEWithLogitsLoss()  # 멀티라벨 분류용 손실 함수
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
        
        self.model.train()
        
        for epoch in range(epochs):
            running_loss = 0.0
            correct_predictions = 0
            total_samples = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                
                # 멀티라벨 정확도 계산
                predictions = torch.sigmoid(output) > 0.5
                correct_predictions += (predictions == target).all(dim=1).sum().item()
                total_samples += target.size(0)
                
                if batch_idx % 10 == 0:
                    self.logger.info(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
            
            accuracy = 100 * correct_predictions / total_samples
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
        correct_predictions = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                predictions = torch.sigmoid(output) > 0.5
                correct_predictions += (predictions == target).all(dim=1).sum().item()
                total_samples += target.size(0)
        
        accuracy = 100 * correct_predictions / total_samples
        return accuracy
    
    def save_model(self, path: str):
        """모델 저장"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_categories': self.num_categories,
            'model_type': self.model.__class__.__name__
        }, path)
        self.logger.info(f"모델이 저장되었습니다: {path}")
    
    def load_model(self, path: str):
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"모델이 로드되었습니다: {path}")
    
    def predict(self, image: Image.Image, category_to_idx: Dict[str, int]) -> List[Dict[str, float]]:
        """이미지 예측 (멀티라벨)"""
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
            probabilities = torch.sigmoid(output)
        
        # 결과 정리
        idx_to_category = {idx: category for category, idx in category_to_idx.items()}
        results = []
        
        for idx, prob in enumerate(probabilities[0]):
            category = idx_to_category[idx]
            confidence = prob.item()
            results.append({
                "category": category,
                "confidence": round(confidence, 4)
            })
        
        # 신뢰도 순으로 정렬
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results

def train_multi_category_model(x_train_csv: str, y_train_csv: str, output_dir: str, 
                              model_type: str = "resnet18", epochs: int = 10):
    """다중 카테고리 모델 훈련 함수"""
    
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
    dataset = MultiCategoryDataset(x_train_csv, y_train_csv, transform)
    
    # 데이터로더 생성
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)
    
    # 훈련기 생성
    trainer = MultiCategoryTrainer(len(dataset.category_to_idx))
    trainer.create_model(model_type)
    
    # 훈련 실행
    trainer.train(train_loader, epochs=epochs)
    
    # 모델 저장
    output_path = os.path.join(output_dir, f"multi_category_model_{model_type}.pth")
    trainer.save_model(output_path)
    
    # 카테고리 정보 저장
    category_info_path = os.path.join(output_dir, "category_mapping.json")
    import json
    with open(category_info_path, 'w', encoding='utf-8') as f:
        json.dump(dataset.category_to_idx, f, ensure_ascii=False, indent=2)
    
    return output_path, category_info_path, dataset.category_to_idx

if __name__ == "__main__":
    # 사용 예시
    x_train_csv = "data/training/x_train.csv"
    y_train_csv = "data/training/y_train.csv"
    output_dir = "data/training/models"
    
    # 훈련 실행
    model_path, category_path, category_mapping = train_multi_category_model(
        x_train_csv=x_train_csv,
        y_train_csv=y_train_csv,
        output_dir=output_dir,
        model_type="resnet18",
        epochs=20
    )
    
    print(f"훈련 완료! 모델: {model_path}")
    print(f"카테고리 매핑: {category_path}")
    print(f"총 카테고리 수: {len(category_mapping)}")


