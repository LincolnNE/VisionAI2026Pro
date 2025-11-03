import csv

# 기존 데이터 읽기
existing_x = []
existing_y = []

with open('data/training/x_train.csv', 'r', encoding='utf-8') as f:
    existing_x = f.readlines()

with open('data/training/y_train.csv', 'r', encoding='utf-8') as f:
    existing_y = f.readlines()

print(f'기존 데이터: {len(existing_x)-1} 개')

# 새 데이터 파일들 추가
new_files_x = [
    '/Users/robinhood/Downloads/cosmos_data_20251027_131027/x_train.csv',
    '/Users/robinhood/Downloads/cosmos_data_20251027_143955/x_train.csv'
]
new_files_y = [
    '/Users/robinhood/Downloads/cosmos_data_20251027_131027/y_train.csv',
    '/Users/robinhood/Downloads/cosmos_data_20251027_143955/y_train.csv'
]

# 새 데이터 추가
for new_x in new_files_x:
    with open(new_x, 'r', encoding='utf-8') as f:
        lines = f.readlines()[1:]  # 헤더 제외
        existing_x.extend(lines)
        print(f'추가된 x_train: {len(lines)} 개')

for new_y in new_files_y:
    with open(new_y, 'r', encoding='utf-8') as f:
        lines = f.readlines()[1:]  # 헤더 제외
        existing_y.extend(lines)
        print(f'추가된 y_train: {len(lines)} 개')

# 중복 제거
existing_x_unique = [existing_x[0]]  # 헤더 유지
seen_x = set()
for line in existing_x[1:]:
    if line[:100] not in seen_x:
        seen_x.add(line[:100])
        existing_x_unique.append(line)

existing_y_unique = [existing_y[0]]  # 헤더 유지
seen_y = set()
for line in existing_y[1:]:
    if line[:100] not in seen_y:
        seen_y.add(line[:100])
        existing_y_unique.append(line)

print(f'최종 결과: x_train={len(existing_x_unique)-1} 개, y_train={len(existing_y_unique)-1} 개')

# 저장
with open('data/training/x_train.csv', 'w', encoding='utf-8') as f:
    f.writelines(existing_x_unique)

with open('data/training/y_train.csv', 'w', encoding='utf-8') as f:
    f.writelines(existing_y_unique)

print('✅ 데이터 병합 완료!')
