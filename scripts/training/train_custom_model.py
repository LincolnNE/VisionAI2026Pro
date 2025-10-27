#!/usr/bin/env python3
"""
VisionAI Pro Custom Model Training Script
커스텀 모델 훈련을 위한 스크립트
"""

import os
import sys
import argparse
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.custom_trainer import train_custom_model

def main():
    parser = argparse.ArgumentParser(description="VisionAI Pro Custom Model Training")
    parser.add_argument("--data_dir", default="data/training/x_train", 
                       help="Training images directory")
    parser.add_argument("--labels_file", default="data/training/y_train/labels.csv",
                       help="Labels CSV file")
    parser.add_argument("--output_dir", default="data/training/models",
                       help="Output directory for trained models")
    parser.add_argument("--model_type", default="resnet18", 
                       choices=["resnet18", "efficientnet", "simple_cnn"],
                       help="Model architecture type")
    parser.add_argument("--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    print("🚀 VisionAI Pro Custom Model Training")
    print("=" * 50)
    print(f"📁 Data Directory: {args.data_dir}")
    print(f"📝 Labels File: {args.labels_file}")
    print(f"💾 Output Directory: {args.output_dir}")
    print(f"🏗️  Model Type: {args.model_type}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"📦 Batch Size: {args.batch_size}")
    print(f"📈 Learning Rate: {args.learning_rate}")
    print("=" * 50)
    
    # 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 파일 존재 확인
    if not os.path.exists(args.data_dir):
        print(f"❌ 데이터 디렉토리가 존재하지 않습니다: {args.data_dir}")
        return
    
    if not os.path.exists(args.labels_file):
        print(f"❌ 라벨 파일이 존재하지 않습니다: {args.labels_file}")
        return
    
    try:
        # 모델 훈련 실행
        model_path, class_path = train_custom_model(
            data_dir=args.data_dir,
            labels_file=args.labels_file,
            output_dir=args.output_dir,
            model_type=args.model_type,
            epochs=args.epochs
        )
        
        print("\n✅ 훈련 완료!")
        print(f"🎯 모델 저장 위치: {model_path}")
        print(f"📋 클래스 매핑: {class_path}")
        print("\n💡 사용 방법:")
        print("   python3 src/models/custom_trainer.py")
        print("   또는 훈련된 모델을 시스템에 통합하여 사용하세요.")
        
    except Exception as e:
        print(f"❌ 훈련 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
