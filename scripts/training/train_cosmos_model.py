#!/usr/bin/env python3
"""
VisionAI Pro Cosmos Format Training Script
Cosmos 형식 (영어3개 | 한국어3개) 모델 훈련
"""

import os
import sys
import argparse
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.cosmos_trainer import train_cosmos_model

def main():
    parser = argparse.ArgumentParser(description="VisionAI Pro Cosmos Format Model Training")
    parser.add_argument("--x_train_csv", default="data/training/x_train.csv", 
                       help="X training data CSV file (image_url)")
    parser.add_argument("--y_train_csv", default="data/training/y_train.csv",
                       help="Y training data CSV file (category: 'eng1, eng2, eng3 | kor1, kor2, kor3')")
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
    
    print("🚀 VisionAI Pro Cosmos Format Model Training")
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
    print("   x_train.csv: image_url")
    print("   y_train.csv: 'eng1, eng2, eng3 | kor1, kor2, kor3'")
    print("=" * 70)
    
    # 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 파일 존재 확인
    if not os.path.exists(args.x_train_csv):
        print(f"❌ X train CSV 파일이 존재하지 않습니다: {args.x_train_csv}")
        return
    
    if not os.path.exists(args.y_train_csv):
        print(f"❌ Y train CSV 파일이 존재하지 않습니다: {args.y_train_csv}")
        return
    
    try:
        # 모델 훈련 실행
        model_path, category_path, category_mapping = train_cosmos_model(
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
        print(f"📊 카테고리 목록 (일부): {list(category_mapping.keys())[:10]}...")
        print("\n💡 사용 방법:")
        print("   python3 scripts/training/train_cosmos_model.py")
        print("   또는 훈련된 모델을 시스템에 통합하여 사용하세요.")
        
    except Exception as e:
        print(f"❌ 훈련 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

