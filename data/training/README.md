# 훈련 데이터 준비 가이드

## 📁 파일 구조

```
data/training/
├── x_train/                    # 훈련 이미지들
│   ├── cat/                   # 고양이 이미지들
│   │   ├── cat001.jpg
│   │   ├── cat002.jpg
│   │   └── ...
│   ├── dog/                   # 개 이미지들
│   │   ├── dog001.jpg
│   │   ├── dog002.jpg
│   │   └── ...
│   └── bird/                  # 새 이미지들
│       ├── bird001.jpg
│       └── ...
├── y_train/                   # 라벨 데이터
│   ├── labels.csv             # 이미지-라벨 매핑 파일
│   └── categories.txt         # 카테고리 목록
└── models/                    # 훈련된 모델 저장소
    └── custom_model_resnet18.pth
```

## 📝 labels.csv 형식

```csv
image_path,label
cat/cat001.jpg,cat
cat/cat002.jpg,cat
dog/dog001.jpg,dog
dog/dog002.jpg,dog
bird/bird001.jpg,bird
bird/bird002.jpg,bird
```

## 📝 categories.txt 형식

```
cat
dog
bird
```

## 🚀 훈련 실행 방법

### 1. 데이터 준비
```bash
# 훈련 이미지를 클래스별 폴더에 정리
mkdir -p data/training/x_train/{cat,dog,bird}

# 이미지 파일들을 해당 폴더에 복사
cp your_cat_images/* data/training/x_train/cat/
cp your_dog_images/* data/training/x_train/dog/
cp your_bird_images/* data/training/x_train/bird/
```

### 2. 라벨 파일 생성
```bash
# labels.csv 파일 생성
python3 -c "
import os
import csv

data_dir = 'data/training/x_train'
labels_file = 'data/training/y_train/labels.csv'

os.makedirs(os.path.dirname(labels_file), exist_ok=True)

with open(labels_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['image_path', 'label'])
    
    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        if os.path.isdir(class_dir):
            for image_file in os.listdir(class_dir):
                if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = f'{class_name}/{image_file}'
                    writer.writerow([image_path, class_name])

print(f'라벨 파일 생성 완료: {labels_file}')
"
```

### 3. 모델 훈련 실행
```bash
# 커스텀 모델 훈련
python3 src/models/custom_trainer.py
```

### 4. 훈련된 모델 사용
```python
from src.models.custom_trainer import CustomTrainer
import torch
from PIL import Image

# 훈련된 모델 로드
trainer = CustomTrainer(num_classes=3)  # 클래스 수에 맞게 조정
trainer.load_model('data/training/models/custom_model_resnet18.pth')

# 이미지 분류
image = Image.open('test_image.jpg')
predictions = trainer.predict(image)
print(predictions)
```

## ⚙️ 훈련 옵션

- **model_type**: "resnet18", "efficientnet", "simple_cnn"
- **epochs**: 훈련 에포크 수 (기본값: 10)
- **batch_size**: 배치 크기 (기본값: 32)
- **learning_rate**: 학습률 (기본값: 0.001)

## 📊 훈련 모니터링

훈련 중 다음 정보가 출력됩니다:
- 각 에포크별 손실값 (Loss)
- 훈련 정확도 (Accuracy)
- 검증 정확도 (Validation Accuracy)

## 💡 팁

1. **데이터 균형**: 각 클래스별로 비슷한 수의 이미지를 준비하세요
2. **이미지 품질**: 최소 224x224 픽셀 이상의 고품질 이미지를 사용하세요
3. **데이터 증강**: 자동으로 회전, 플립, 색상 조정이 적용됩니다
4. **GPU 사용**: CUDA가 사용 가능하면 자동으로 GPU를 사용합니다
