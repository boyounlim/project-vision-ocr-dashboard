import os
import pandas as pd
from datetime import datetime

def validate_dataset():
    # 경로 설정
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, 'data', 'source_structured', 'ground_truth_multimodal_240.csv')
    report_path = os.path.join(base_dir, 'reports', 'data_image_validation_report.txt')
    
    print(f"[*] 검증 시작... CSV 경로: {csv_path}")
    
    # 1. CSV 파일 로드
    try:
        # UTF-8 또는 UTF-8-sig(BOM 처리)로 로드 시도
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
    except Exception as e:
        print(f"[오류] CSV 파일을 읽는 도중 오류가 발생했습니다: {e}")
        return
        
    total_records = len(df)
    print(f"[*] 총 레코드 수: {total_records}개")
    
    # 2. record_id 중복 검사
    duplicated_ids = df[df.duplicated(subset=['record_id'], keep=False)]
    duplicate_records = []
    for _, row in duplicated_ids.iterrows():
        duplicate_records.append({
            'record_id': row['record_id'],
            'document_type': row['document_type'],
            'image_filename': row['image_filename']
        })
    num_duplicates = df.duplicated(subset=['record_id']).sum()
    
    # 3. 이미지 존재 유무 및 확장자 검사
    missing_images = []
    invalid_extensions = []
    valid_count = 0
    
    allowed_extensions = ['.jpg', '.jpeg', '.png']
    
    for idx, row in df.iterrows():
        record_id = row['record_id']
        doc_type = row['document_type']
        img_rel_path = row['image_filename']
        
        # 파일 경로 정규화 (윈도우/리눅스 경로 호환)
        normalized_rel_path = os.path.normpath(img_rel_path)
        img_full_path = os.path.join(base_dir, normalized_rel_path)
        
        # 3-1. 이미지 존재 여부 검사
        file_exists = os.path.isfile(img_full_path)
        
        # 3-2. 확장자 검사
        _, ext = os.path.splitext(img_rel_path)
        ext_lower = ext.lower()
        valid_ext = ext_lower in allowed_extensions
        
        if not file_exists:
            missing_images.append({
                'record_id': record_id,
                'document_type': doc_type,
                'image_filename': img_rel_path,
                'resolved_path': img_full_path
            })
        
        if not valid_ext:
            invalid_extensions.append({
                'record_id': record_id,
                'document_type': doc_type,
                'image_filename': img_rel_path,
                'extension': ext
            })
            
        if file_exists and valid_ext:
            valid_count += 1

    # 4. 검증 결과 텍스트 보고서 생성
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("============================================================\n")
        f.write("              데이터-이미지 매칭 무결성 검증 보고서\n")
        f.write("============================================================\n")
        f.write(f"실행 일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"검증 대상 CSV: data/source_structured/ground_truth_multimodal_240.csv\n")
        f.write("------------------------------------------------------------\n\n")
        
        f.write("[1] 검증 요약 통계 (Validation Summary)\n")
        f.write("+-----------------------------------+------------+\n")
        f.write(f"| 평가 항목                         | 수량/결과  |\n")
        f.write("+-----------------------------------+------------+\n")
        f.write(f"| 전체 데이터 레코드 수             | {total_records:<10} |\n")
        f.write(f"| 정상 매칭 이미지 수               | {valid_count:<10} |\n")
        f.write(f"| 누락된 이미지 수                   | {len(missing_images):<10} |\n")
        f.write(f"| 잘못된 이미지 확장자 수           | {len(invalid_extensions):<10} |\n")
        f.write(f"| 중복된 record_id 수               | {num_duplicates:<10} |\n")
        f.write("+-----------------------------------+------------+\n\n")
        
        # 중복 레코드 상세
        f.write("[2] 중복 record_id 상세 정보\n")
        if duplicate_records:
            f.write("+------------+---------------+--------------------------------------------------+\n")
            f.write("| record_id  | document_type | image_filename                                   |\n")
            f.write("+------------+---------------+--------------------------------------------------+\n")
            for item in duplicate_records:
                f.write(f"| {item['record_id']:<10} | {item['document_type']:<13} | {item['image_filename']:<48} |\n")
            f.write("+------------+---------------+--------------------------------------------------+\n\n")
        else:
            f.write("-> 중복된 record_id가 발견되지 않았습니다. (정상)\n\n")
            
        # 잘못된 확장자 상세
        f.write("[3] 잘못된 확장자 상세 정보\n")
        if invalid_extensions:
            f.write("+------------+---------------+--------------------+------------+\n")
            f.write("| record_id  | document_type | image_filename     | 확장자     |\n")
            f.write("+------------+---------------+--------------------+------------+\n")
            for item in invalid_extensions:
                f.write(f"| {item['record_id']:<10} | {item['document_type']:<13} | {item['image_filename']:<18} | {item['extension']:<10} |\n")
            f.write("+------------+---------------+--------------------+------------+\n\n")
        else:
            f.write("-> 허용되지 않거나 잘못된 이미지 확장자가 발견되지 않았습니다. (정상)\n\n")
            
        # 누락된 이미지 상세
        f.write("[4] 누락된 이미지 파일 상세 정보\n")
        if missing_images:
            f.write("+------------+---------------+--------------------------------------------------+\n")
            f.write("| record_id  | document_type | image_filename                                   |\n")
            f.write("+------------+---------------+--------------------------------------------------+\n")
            for item in missing_images:
                f.write(f"| {item['record_id']:<10} | {item['document_type']:<13} | {item['image_filename']:<48} |\n")
            f.write("+------------+---------------+--------------------------------------------------+\n")
            f.write("※ 해결 방법: 이미지 파일 이름의 대소문자 매칭 및 경로 구분 기호를 다시 한번 점검해 주세요.\n")
        else:
            f.write("-> 누락된 이미지 파일이 존재하지 않습니다. 모든 이미지가 정상적으로 매칭되었습니다. (정상)\n")
            
    print(f"[*] 검증 완료! 리포트 저장 완료: {report_path}")

if __name__ == '__main__':
    validate_dataset()
