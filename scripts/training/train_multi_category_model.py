#!/usr/bin/env python3
"""
VisionAI Pro Multi-Category Model Training Script
다중 카테고리 모델 훈련 스크립트 (영어 3개 + 한국어 3개)
"""

import os
import sys
import argparse
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.multi_category_trainer import train_multi_category_model

def main():
    parser = argparse.ArgumentParser(description="VisionAI Pro Multi-Category Model Training")
    parser.add_argument("--x_train_csv", default="data/training/x_train.csv", 
                       help="X training data CSV file (image_link, eng_cat1, eng_cat2, eng_cat3, kor_cat1, kor_cat2, kor_cat3)")
    parser.add_argument("--y_train_csv", default="data/training/y_train.csv",
                       help="Y training data CSV file (eng_cat1, eng_cat2, eng_cat3, kor_cat1, kor_cat2, kor_cat3)")
    parser.add_argument("--output_dir", default="data/training/models",
                       help="Output directory for trained models")
    parser.add_argument("--model_type", default="resnet18", 
                       choices=["resnet18", "resnet50", "efficientnet", "simple_cnn"],
                       help="Model architecture type")
    parser.add_argument("--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    print("🚀 VisionAI Pro Multi-Category Model Training")
    print("=" * 70)
    print(f"📁 X Train CSV: {args.x_train_csv}")
    print(f"📝 Y Train CSV: {args.y_train_csv}")
    print(f"💾 Output Directory: {args.output_dir}")
    print(f"🏗️  Model Type: {args.model_type}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"📦 Batch Size: {args.batch_size}")
    print(f"📈 Learning Rate: {args.learning_rate}")
    print("=" * 70)
    print("📋 형식:")
    print("   x_train.csv: 이미지링크, 영어카테고리1, 영어카테고리2, 영어카테고리3, 한국어카테고리1, 한국어카테고리2, 한국어카테고리3")
    print("   y_train.csv: 영어카테고리1, 영어카테고리2, 영어카테고리3, 한국어카테고리1, 한국어카테고리2, 한국어카테고리3")
    print("=" * 70)
    
    # 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 파일 존재 확인
    if not os.path.exists(args.x_train_csv):
        print(f"❌ X train CSV 파일이 존재하지 않습니다: {args.x_train_csv}")
        print("💡 예시 파일을 생성합니다...")
        create_example_files(args.x_train_csv, args.y_train_csv)
        return
    
    if not os.path.exists(args.y_train_csv):
        print(f"❌ Y train CSV 파일이 존재하지 않습니다: {args.y_train_csv}")
        print("💡 예시 파일을 생성합니다...")
        create_example_files(args.x_train_csv, args.y_train_csv)
        return
    
    try:
        # 모델 훈련 실행
        model_path, category_path, category_mapping = train_multi_category_model(
            x_train_csv=args.x_train_csv,
            y_train_csv=args.y_train_csv,
            output_dir=args.output_dir,
            model_type=args.model_type,
            epochs=args.epochs
        )
        
        print("\n✅ 훈련 완료!")
        print(f"🎯 모델 저장 위치: {model_path}")
        print(f"📋 카테고리 매핑: {category_path}")
        print(f"🏷️  총 카테고리 수: {len(category_mapping)}")
        print(f"📊 카테고리 목록: {list(category_mapping.keys())}")
        print("\n💡 사용 방법:")
        print("   python3 scripts/training/train_multi_category_model.py")
        print("   또는 훈련된 모델을 시스템에 통합하여 사용하세요.")
        
    except Exception as e:
        print(f"❌ 훈련 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

def create_example_files(x_train_csv: str, y_train_csv: str):
    """예시 CSV 파일 생성"""
    import csv
    
    # 디렉토리 생성
    os.makedirs(os.path.dirname(x_train_csv), exist_ok=True)
    os.makedirs(os.path.dirname(y_train_csv), exist_ok=True)
    
    # x_train.csv 예시 생성
    with open(x_train_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image_link', 'english_category1', 'english_category2', 'english_category3', 
                        'korean_category1', 'korean_category2', 'korean_category3'])
        writer.writerow(['https://example.com/cat1.jpg', 'cat', 'animal', 'pet', '고양이', '동물', '애완동물'])
        writer.writerow(['https://example.com/cat2.jpg', 'cat', 'animal', 'pet', '고양이', '동물', '애완동물'])
        writer.writerow(['https://example.com/dog1.jpg', 'dog', 'animal', 'pet', '개', '동물', '애완동물'])
        writer.writerow(['https://example.com/dog2.jpg', 'dog', 'animal', 'pet', '개', '동물', '애완동물'])
        writer.writerow(['https://example.com/car1.jpg', 'car', 'vehicle', 'transport', '자동차', '교통수단', '운송'])
        writer.writerow(['https://example.com/car2.jpg', 'car', 'vehicle', 'transport', '자동차', '교통수단', '운송'])
    
    # y_train.csv 예시 생성
    with open(y_train_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['cat', 'animal', 'pet', '고양이', '동물', '애완동물'])
        writer.writerow(['dog', 'animal', 'pet', '개', '동물', '애완동물'])
        writer.writerow(['car', 'vehicle', 'transport', '자동차', '교통수단', '운송'])
    
    print(f"✅ 예시 파일 생성 완료:")
    print(f"   📁 {x_train_csv}")
    print(f"   📝 {y_train_csv}")
    print("\n💡 실제 데이터로 파일을 수정한 후 다시 실행하세요!")
    print("\n📋 파일 형식:")
    print("   x_train.csv: 이미지링크, 영어카테고리1, 영어카테고리2, 영어카테고리3, 한국어카테고리1, 한국어카테고리2, 한국어카테고리3")
    print("   y_train.csv: 영어카테고리1, 영어카테고리2, 영어카테고리3, 한국어카테고리1, 한국어카테고리2, 한국어카테고리3")

if __name__ == "__main__":
    main()


