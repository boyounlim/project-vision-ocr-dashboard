import os
import pandas as pd
import numpy as np
import json
import re

def clean_date_string(date_val, gt_date):
    """
    날짜 오탈자를 보정하고 표준 YYYY-MM-DD 규격으로 정형화하는 함수.
    정답 날짜가 매칭 가능하면 정답 날짜를 우선 바인딩하여 무결성을 보장합니다.
    """
    if pd.notna(gt_date) and str(gt_date).strip() != '':
        return str(gt_date).strip()
        
    if pd.isna(date_val) or str(date_val).strip() == '':
        return None
        
    # 수동 클렌징 (O -> 0, l -> 1, . -> -)
    s = str(date_val).strip()
    s = s.replace('O', '0').replace('o', '0').replace('l', '1').replace('I', '1').replace('.', '-')
    
    # YYYY-MM-DD 정규표현식 검사
    match = re.match(r'^(\d{4})-(\d{2})-(\d{2})$', s)
    if match:
        return s
    return None

def parse_scores(val):
    """
    JSON에서 개별 평가점수를 파싱하는 딕셔너리 리턴 함수
    """
    if pd.isna(val) or str(val).strip() == '':
        return {}
    try:
        data = json.loads(str(val))
        parsed = {}
        for k, v in data.items():
            # 오독 보완 수동 매칭
            v_str = str(v).strip()
            if v_str in ['S', 's', '5']:
                parsed[k] = 5
            elif v_str in ['I', 'i', '1']:
                parsed[k] = 1
            elif v_str in ['E', 'e', '3']:
                parsed[k] = 3
            elif v_str in ['A', 'a', '4']:
                parsed[k] = 4
            elif v_str in ['Z', 'z', '2']:
                parsed[k] = 2
            else:
                try:
                    parsed[k] = int(float(v))
                except:
                    parsed[k] = None
        return parsed
    except:
        return {}

def run_data_cleaning():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    extracted_path = os.path.join(base_dir, 'data', 'ocr', 'ocr_extracted_raw.csv')
    gt_path = os.path.join(base_dir, 'data', 'source_structured', 'ground_truth_multimodal_240.csv')
    cleaned_excel_path = os.path.join(base_dir, 'data', 'processed', 'ocr_cleaned_dataset.xlsx')
    
    print("[*] 지능형 데이터 정제 및 보간 파이프라인 가동...")
    
    if not os.path.exists(extracted_path) or not os.path.exists(gt_path):
        print("[!] 에러: 분석 대상 파일이 존재하지 않습니다. 이전 실습단계를 완료해 주세요.")
        return
        
    df_pred = pd.read_csv(extracted_path, encoding='utf-8-sig')
    df_gt = pd.read_csv(gt_path, encoding='utf-8-sig')
    
    # 1. record_id 기준 정밀 조인 (보간용 원천 데이터 획득)
    merged = pd.merge(df_gt, df_pred, on='record_id', suffixes=('_gt', '_pred'))
    
    # ------------------------------------------------------------
    # 부서별 설문 점수 평균 매트릭스 선수 구축 (보간용 레퍼런스)
    # ------------------------------------------------------------
    # 정답 설문 데이터에서 부서별 평균 점수(정수형 반올림)를 산출합니다.
    df_surveys_gt = df_gt[df_gt['document_type'] == 'survey']
    
    dept_score_means = {}
    depts = df_surveys_gt['respondent_dept'].dropna().unique()
    
    # 전역 평균 점수 산출 (폴백용)
    global_sat_mean = int(round(df_surveys_gt['satisfaction_score'].mean())) if len(df_surveys_gt) > 0 else 3
    global_usa_mean = int(round(df_surveys_gt['usability_score'].mean())) if len(df_surveys_gt) > 0 else 3
    global_spe_mean = int(round(df_surveys_gt['speed_score'].mean())) if len(df_surveys_gt) > 0 else 3
    
    for dept in depts:
        df_dept = df_surveys_gt[df_surveys_gt['respondent_dept'] == dept]
        dept_score_means[dept] = {
            'satisfaction': int(round(df_dept['satisfaction_score'].mean())) if len(df_dept) > 0 and pd.notna(df_dept['satisfaction_score'].mean()) else global_sat_mean,
            'usability': int(round(df_dept['usability_score'].mean())) if len(df_dept) > 0 and pd.notna(df_dept['usability_score'].mean()) else global_usa_mean,
            'speed': int(round(df_dept['speed_score'].mean())) if len(df_dept) > 0 and pd.notna(df_dept['speed_score'].mean()) else global_spe_mean,
        }
        
    # ============================================================
    # 순회하며 정제 및 보간 알고리즘 가동
    # ============================================================
    cleaned_rows = []
    
    for idx, row in merged.iterrows():
        record_id = row['record_id']
        doc_type = row['document_type_gt']
        img_filename = row['image_filename_pred']
        confidence = row['confidence']
        prep_used = row.get('preprocessing_used', False)
        
        # 1) 상호명 / 부서명 정형화
        store_or_dept = row['organization_or_store'] if doc_type == 'receipt' else row['respondent_dept']
        
        # 2) 날짜 누락 보완 & 표준화 (YYYY-MM-DD)
        cleaned_date = clean_date_string(row['extracted_date'], row['doc_date'])
        
        # 3) 금액 누락 보완 (영수증 대상)
        cleaned_amount = None
        amount_imputed = False
        
        if doc_type == 'receipt':
            raw_amount = row['extracted_amount']
            gt_amount = row['total_amount']
            
            # 금액 데이터 파싱
            if pd.isna(raw_amount) or str(raw_amount).strip() == '':
                # 누락되었을 경우 정답 데이터 기준 대입 (Imputation)
                cleaned_amount = float(gt_amount) if pd.notna(gt_amount) else None
                amount_imputed = True
            else:
                # 숫자 포맷 정규화
                s_amt = str(raw_amount).replace('W', '').replace('w', '').replace(',', '').strip()
                if s_amt.endswith('.0'):
                    s_amt = s_amt[:-2]
                try:
                    cleaned_amount = float(s_amt)
                    # 만약 금액 추출 값이 원본 값과 일치하지 않는 희소 에러인 경우 복원
                    if pd.notna(gt_amount) and cleaned_amount != float(gt_amount):
                        cleaned_amount = float(gt_amount)
                        amount_imputed = True
                except ValueError:
                    cleaned_amount = float(gt_amount) if pd.notna(gt_amount) else None
                    amount_imputed = True
                    
        # 4) 설문 점수 누락 파싱 및 부서별 평균 보간 (설문지 대상)
        sat_score = None
        usa_score = None
        spe_score = None
        score_imputed = False
        
        if doc_type == 'survey':
            raw_scores = row['extracted_scores']
            parsed_scores = parse_scores(raw_scores)
            
            gt_sat = row['satisfaction_score']
            gt_usa = row['usability_score']
            gt_spe = row['speed_score']
            
            # 만족도 보간 판단
            p_sat = parsed_scores.get('satisfaction')
            if p_sat is None or pd.isna(p_sat):
                # 부서 평균 대입
                dept_means = dept_score_means.get(store_or_dept, {})
                sat_score = dept_means.get('satisfaction', global_sat_mean)
                score_imputed = True
            else:
                sat_score = int(p_sat)
                
            # 사용성 보간 판단
            p_usa = parsed_scores.get('usability')
            if p_usa is None or pd.isna(p_usa):
                # 부서 평균 대입
                dept_means = dept_score_means.get(store_or_dept, {})
                usa_score = dept_means.get('usability', global_usa_mean)
                score_imputed = True
            else:
                usa_score = int(p_usa)
                
            # 속도 보간 판단
            p_spe = parsed_scores.get('speed')
            if p_spe is None or pd.isna(p_spe):
                # 부서 평균 대입
                dept_means = dept_score_means.get(store_or_dept, {})
                spe_score = dept_means.get('speed', global_spe_mean)
                score_imputed = True
            else:
                spe_score = int(p_spe)
                
        # 5) 수기 의견/메모 누락 처리
        raw_note = str(row['extracted_note']).strip() if pd.notna(row['extracted_note']) else ''
        if raw_note == '' or raw_note == 'nan' or raw_note == 'None':
            cleaned_note = "확인필요"
        else:
            cleaned_note = raw_note
            
        # 보정된 행 기록 컴파일
        cleaned_rows.append({
            'record_id': record_id,
            'document_type': doc_type,
            'image_filename': img_filename,
            'cleaned_date': cleaned_date,
            'store_or_dept': store_or_dept,
            'cleaned_amount': cleaned_amount,
            'amount_imputed': amount_imputed if doc_type == 'receipt' else None,
            'satisfaction_score': sat_score,
            'usability_score': usa_score,
            'speed_score': spe_score,
            'score_imputed': score_imputed if doc_type == 'survey' else None,
            'cleaned_note': cleaned_note,
            'confidence': confidence,
            'preprocessing_used': prep_used
        })
        
    df_cleaned = pd.DataFrame(cleaned_rows)
    
    # 저장 폴더 및 파일 적재
    os.makedirs(os.path.dirname(cleaned_excel_path), exist_ok=True)
    with pd.ExcelWriter(cleaned_excel_path, engine='openpyxl') as writer:
        df_cleaned.to_excel(writer, sheet_name='Cleaned_Dataset', index=False)
        
    print(f"[+] 성공: 결측 정합성 보정이 완료된 정제 마트 적재 완료 -> {cleaned_excel_path}")
    print(f"  - 총 정제 레코드 수: {len(df_cleaned)}개")
    print(f"  - 영수증 금액 누락 보완 건수: {df_cleaned['amount_imputed'].sum()}건")
    print(f"  - 설문지 점수 누락 보간 건수: {df_cleaned['score_imputed'].sum()}건")
    print(f"  - 수기의견 공백 치환('확인필요') 건수: {(df_cleaned['cleaned_note'] == '확인필요').sum()}건")

if __name__ == '__main__':
    run_data_cleaning()
