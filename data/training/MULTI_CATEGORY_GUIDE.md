# 다중 카테고리 훈련 데이터 준비 가이드

## 📁 파일 구조

```
data/training/
├── x_train.csv                 # 훈련 이미지 데이터 (이미지링크, 영어3개, 한국어3개)
├── y_train.csv                 # 카테고리 목록 (영어3개, 한국어3개)
└── models/                     # 훈련된 모델 저장소
    ├── multi_category_model_resnet18.pth
    └── category_mapping.json
```

## 📝 x_train.csv 형식

```csv
image_link,english_category1,english_category2,english_category3,korean_category1,korean_category2,korean_category3
https://example.com/cat1.jpg,cat,animal,pet,고양이,동물,애완동물
https://example.com/cat2.jpg,cat,animal,pet,고양이,동물,애완동물
https://example.com/dog1.jpg,dog,animal,pet,개,동물,애완동물
https://example.com/dog2.jpg,dog,animal,pet,개,동물,애완동물
https://example.com/car1.jpg,car,vehicle,transport,자동차,교통수단,운송
https://example.com/car2.jpg,car,vehicle,transport,자동차,교통수단,운송
```

**주의사항:**
- 첫 번째 컬럼: 이미지 링크 (URL 또는 로컬 파일 경로)
- 2-4번째 컬럼: 영어 주요 카테고리 3개
- 5-7번째 컬럼: 한국어 주요 카테고리 3개
- 헤더 행 포함

## 📝 y_train.csv 형식

```csv
cat,animal,pet,고양이,동물,애완동물
dog,animal,pet,개,동물,애완동물
car,vehicle,transport,자동차,교통수단,운송
```

**주의사항:**
- 각 행에 하나의 이미지 타입에 대한 6개 카테고리 (영어 3개 + 한국어 3개)
- 헤더 없음
- x_train.csv에 있는 모든 카테고리 조합을 포함해야 함

## 🚀 훈련 실행 방법

### 1. 데이터 준비
```bash
# CSV 파일들을 data/training/ 폴더에 저장
cp your_x_train.csv data/training/x_train.csv
cp your_y_train.csv data/training/y_train.csv
```

### 2. 훈련 실행
```bash
# 기본 훈련 (ResNet18, 10 에포크)
python3 scripts/training/train_multi_category_model.py

# 커스터마이징된 훈련
python3 scripts/training/train_multi_category_model.py \
  --x_train_csv data/training/x_train.csv \
  --y_train_csv data/training/y_train.csv \
  --output_dir data/training/models \
  --model_type resnet18 \
  --epochs 20
```

### 3. 예시 파일 생성
```bash
# 예시 파일이 없으면 자동으로 생성됩니다
python3 scripts/training/train_multi_category_model.py
```

## 🎯 지원하는 모델 타입

- **`resnet18`**: 빠르고 효율적인 모델 (권장)
- **`resnet50`**: 높은 정확도 모델
- **`efficientnet`**: 최신 효율적 모델
- **`simple_cnn`**: 가벼운 모델

## 📊 훈련 과정

훈련 중 다음 정보가 실시간으로 출력됩니다:
- 각 에포크별 손실값 (Loss)
- 멀티라벨 정확도 (Multi-label Accuracy)
- 검증 정확도 (Validation Accuracy)

## 💡 사용 팁

1. **이미지 링크**: URL 또는 로컬 파일 경로 모두 지원
2. **카테고리 일관성**: 같은 이미지 타입에 대해서는 동일한 카테고리 조합 사용
3. **데이터 균형**: 각 이미지 타입별로 비슷한 수의 이미지를 준비하세요
4. **이미지 품질**: 최소 224x224 픽셀 이상의 고품질 이미지를 사용하세요
5. **자동 증강**: 회전, 플립, 색상 조정이 자동으로 적용됩니다
6. **GPU 사용**: CUDA가 사용 가능하면 자동으로 GPU를 사용합니다

## 🔧 고급 옵션

```bash
# 더 많은 에포크로 훈련
python3 scripts/training/train_multi_category_model.py --epochs 50

# 더 큰 배치 크기
python3 scripts/training/train_multi_category_model.py --batch_size 64

# 다른 학습률
python3 scripts/training/train_multi_category_model.py --learning_rate 0.0001

# ResNet50 모델 사용
python3 scripts/training/train_multi_category_model.py --model_type resnet50
```

## 📈 결과 확인

훈련 완료 후 다음 파일들이 생성됩니다:
- `multi_category_model_resnet18.pth`: 훈련된 모델
- `category_mapping.json`: 카테고리-인덱스 매핑

## 🚨 주의사항

1. **네트워크 연결**: URL 이미지를 사용할 때는 안정적인 인터넷 연결이 필요합니다
2. **메모리 사용량**: 멀티라벨 분류로 인해 더 많은 메모리가 필요할 수 있습니다
3. **훈련 시간**: 모델 타입과 데이터 크기에 따라 훈련 시간이 달라집니다
4. **카테고리 수**: 총 카테고리 수가 많을수록 모델 복잡도가 증가합니다

## 🎯 예시 데이터

### 고양이 이미지
- 영어: cat, animal, pet
- 한국어: 고양이, 동물, 애완동물

### 개 이미지  
- 영어: dog, animal, pet
- 한국어: 개, 동물, 애완동물

### 자동차 이미지
- 영어: car, vehicle, transport
- 한국어: 자동차, 교통수단, 운송


