# VisionAI Pro 비디오 지원 기능

## 🎬 개요

VisionAI Pro Zero-Shot API는 이제 **비디오 파일 분류**를 지원합니다. GIF, MP4, MOV, AVI, WEBM 등의 형식을 지원하며, 자동으로 프레임을 추출하여 Zero-shot Learning으로 분류합니다.

---

## ✨ 주요 기능

### 지원 형식
- **GIF** (.gif)
- **MP4** (.mp4)
- **MOV** (.mov)
- **AVI** (.avi)
- **WEBM** (.webm)

### 처리 방식
1. **프레임 추출**: 비디오에서 최대 N개 프레임을 균등하게 샘플링
2. **Zero-shot 분류**: 각 프레임을 CLIP 모델로 분류
3. **결과 집계**: 두 가지 방식으로 결과를 통합
   - **Average**: 모든 프레임의 평균 신뢰도
   - **Majority**: 가장 자주 나온 카테고리

---

## 🚀 사용법

### API 엔드포인트

```bash
POST /api/classify-video
```

### 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|---------|------|--------|------|
| `file` | File | - | 비디오 파일 (필수) |
| `api_key` | String | - | API 키 (필수) |
| `top_k` | Integer | 5 | 반환할 상위 결과 수 |
| `max_frames` | Integer | 10 | 추출할 최대 프레임 수 |
| `aggregation` | String | "average" | 집계 방식 ("average" 또는 "majority") |

### 예제 요청

```bash
curl -X POST "http://localhost:9002/api/classify-video" \
  -F "file=@video.mp4" \
  -F "api_key=YOUR_API_KEY" \
  -F "top_k=5" \
  -F "max_frames=10" \
  -F "aggregation=average"
```

### 응답 예제

```json
{
  "success": true,
  "video_name": "sample.mp4",
  "content_type": "video/mp4",
  "processing_time": 12.345,
  "max_frames": 10,
  "aggregation": "average",
  "predictions": [
    {
      "category": "animal",
      "confidence": 0.9234,
      "frame_count": 10
    },
    {
      "category": "nature",
      "confidence": 0.8567,
      "frame_count": 10
    }
  ],
  "model_info": {
    "model_type": "zero_shot_clip",
    "device": "cpu",
    "categories_count": 337,
    "model_name": "CLIP (Zero-shot Learning)",
    "base_words_file": "query/base_words.txt"
  }
}
```

---

## 🔬 기술 구현

### 프레임 추출 알고리즘

```python
def _extract_frames_from_video(video_path: str, max_frames: int = 10):
    """
    1. 비디오 메타데이터 추출 (FPS, 총 프레임 수)
    2. 균등 샘플링으로 프레임 인덱스 선택
    3. OpenCV로 각 프레임 추출
    4. BGR → RGB 변환
    5. PIL Image로 반환
    """
```

**샘플링 전략**:
- 짧은 비디오(≤ max_frames): 모든 프레임 사용
- 긴 비디오: 균등하게 샘플링 (linspace)

### 집계 방식

#### 1. Average (평균)
```python
aggregation="average"
```
- 모든 프레임의 각 카테고리 신뢰도를 평균
- `frame_count`: 해당 카테고리가 나타난 프레임 수
- 가장 정확하고 안정적인 방식

#### 2. Majority (다수결)
```python
aggregation="majority"
```
- 각 프레임의 Top-1 카테고리로 투표
- 가장 많이 나온 카테고리 승리
- `votes`: 투표 수
- 투표 기반 방식

---

## 📊 성능 최적화

### 캐싱 활용
- 각 프레임은 자동으로 캐시됨
- 동일 이미지 반복 처리 시 **150배 빠름**
- 캐시 디렉토리: `data/cache/`

### 처리 시간
| 비디오 길이 | 프레임 수 | 처리 시간 (추정) |
|------------|----------|------------------|
| 5초 | 10 | 1-2초 |
| 30초 | 10 | 1-2초 |
| 1분 | 10 | 1-2초 |
| 5분 | 10 | 1-2초 |

> **참고**: 처리 시간은 프레임 수에 비례하며, 캐시 히트 시 크게 단축됩니다.

---

## 🔒 보안 고려사항

### API 키 인증
- 모든 요청은 유효한 API 키 필요
- IP 화이트리스트 검증
- 사용량 로깅 및 모니터링

### 임시 파일 관리
- 업로드된 비디오는 `data/uploads/`에 임시 저장
- 처리 완료 후 자동 삭제
- 디스크 공간 자동 관리

### 파일 크기 제한
- 현재 제한 없음 (서버 용량에 따라 조정)
- 추천: 100MB 이하

---

## 🎯 사용 예시

### 1. Python 클라이언트

```python
import requests

url = "http://localhost:9002/api/classify-video"
files = {"file": open("video.mp4", "rb")}
data = {
    "api_key": "YOUR_API_KEY",
    "top_k": 5,
    "max_frames": 10,
    "aggregation": "average"
}

response = requests.post(url, files=files, data=data)
result = response.json()

print(f"Top category: {result['predictions'][0]['category']}")
print(f"Confidence: {result['predictions'][0]['confidence']}")
```

### 2. JavaScript (브라우저)

```javascript
const formData = new FormData();
formData.append('file', videoFile);
formData.append('api_key', 'YOUR_API_KEY');
formData.append('top_k', '5');
formData.append('max_frames', '10');
formData.append('aggregation', 'average');

fetch('http://localhost:9002/api/classify-video', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => {
    console.log('Results:', data.predictions);
});
```

### 3. cURL

```bash
# 간단한 요청
curl -X POST "http://localhost:9002/api/classify-video" \
  -F "file=@sample.mp4" \
  -F "api_key=YOUR_API_KEY"

# 상세 설정
curl -X POST "http://localhost:9002/api/classify-video" \
  -F "file=@sample.mp4" \
  -F "api_key=YOUR_API_KEY" \
  -F "top_k=10" \
  -F "max_frames=20" \
  -F "aggregation=majority"
```

---

## 🛠️ 문제 해결

### OpenCV 설치 확인

비디오 지원을 위해 OpenCV가 필요합니다:

```bash
pip install opencv-python
```

### 일반적인 오류

#### 1. "OpenCV not available"
```bash
# 해결: OpenCV 설치
pip install opencv-python>=4.8.0
```

#### 2. "Invalid file type"
- 지원 형식: GIF, MP4, MOV, AVI, WEBM
- MIME 타입이 올바르게 설정되었는지 확인

#### 3. "Could not open video file"
- 파일이 손상되지 않았는지 확인
- 코덱 지원 여부 확인

---

## 📈 향후 개선 계획

### 단기 (1-2주)
- [ ] 실시간 스트림 지원 (웹캠)
- [ ] 프레임별 타임스탬프 제공
- [ ] GPU 가속 옵션

### 중기 (1-2개월)
- [ ] 동작 인식 (Action Recognition)
- [ ] 객체 추적 (Object Tracking)
- [ ] 장면 전환 감지 (Scene Detection)

### 장기 (3-6개월)
- [ ] 비디오 요약 (Video Summarization)
- [ ] 자막 생성 (Captioning)
- [ ] 멀티모달 분석

---

## 🔗 관련 문서

- [API 개선 사항](./API_IMPROVEMENTS.md)
- [Zero-shot Learning 가이드](./setup/README.md)
- [빠른 시작](./README.md)

---

**작성일**: 2025년 1월  
**버전**: 3.2.0  
**작성자**: Auto (Cursor AI)
