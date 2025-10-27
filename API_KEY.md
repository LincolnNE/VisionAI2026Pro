# VisionAI Pro API Key

## 🔑 Your API Key
```

```

## 📋 사용 정보
- **사용자**: VisionAI User
- **권한**: read, classify
- **유효기간**: 1년 (365일)

## 🚀 사용 방법

### 1. 웹 인터페이스에서 사용
웹 브라우저에서 `http://localhost:9002/web_apps/zero_shot/zero_shot_web_app.html` 접속 후
API Key 입력 필드에 위 키를 복사하여 붙여넣기

### 2. API 호출 예시
```bash
curl -X POST "http://localhost:9002/api/classify" \
  -F "file=@your_image.jpg" \
  -F "api_key=fe5Ha_iYbovQVMN56C59dQSIq8pXeJVx1NOZwk7krMM" \
  -F "top_k=5"
```

### 3. Python에서 사용
```python
import requests

api_key = "fe5Ha_iYbovQVMN56C59dQSIq8pXeJVx1NOZwk7krMM"
url = "http://localhost:9002/api/classify"

with open('your_image.jpg', 'rb') as f:
    response = requests.post(url, files={'file': f}, 
                             data={'api_key': api_key, 'top_k': 5})
    print(response.json())
```

## 📍 서버 정보
- **서버 주소**: http://localhost:9002
- **웹 인터페이스**: http://localhost:9002/web_apps/zero_shot/zero_shot_web_app.html
- **Health Check**: http://localhost:9002/health

## ⚠️ 보안 주의사항
- 이 API 키는 안전하게 보관하세요
- 절대 공개 저장소나 코드에 노출시키지 마세요
- API 키가 유출된 경우 즉시 새로 생성하세요

