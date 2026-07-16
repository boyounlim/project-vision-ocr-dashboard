import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------
# 1. 페이지 설정 및 전역 프리미엄 스타일 주입 (Navy, White, Mint)
# ------------------------------------------------------------
st.set_page_config(
    page_title="멀티모달 OCR 분석 대시보드",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 럭셔리 네이비-화이트-민트 CSS 스타일링
st.markdown("""
    <style>
    /* 메인 배경색 */
    .main {
        background-color: #f8fafc;
    }
    
    /* 웅장하고 단정한 헤더 */
    .main-title {
        font-family: 'Pretendard', 'Inter', sans-serif;
        font-weight: 800;
        color: #0f172a; /* Slate 900 (딥 네이비) */
        margin-top: -1rem;
        margin-bottom: 0.2rem;
        font-size: 2.3rem;
        letter-spacing: -0.025em;
    }
    
    .sub-title {
        font-family: 'Pretendard', sans-serif;
        font-size: 1.05rem;
        color: #64748b; /* Slate 500 */
        margin-bottom: 2rem;
    }
    
    /* 카드 디자인 시스템 (네이비 & 민트 포인트) */
    .kpi-container {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        flex: 1;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #10b981; /* 민트색 왼쪽 보더 포인트 */
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.03), 0 2px 4px -2px rgb(0 0 0 / 0.03);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.05), 0 4px 6px -4px rgb(0 0 0 / 0.05);
    }
    
    .kpi-title {
        font-size: 0.85rem;
        color: #64748b; /* Slate 500 */
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    
    .kpi-value {
        font-size: 1.9rem;
        color: #0f172a; /* 딥 네이비 */
        font-weight: 800;
        line-height: 1;
    }
    
    .kpi-desc {
        font-size: 0.75rem;
        color: #94a3b8; /* Slate 400 */
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 2. 데이터 세련되게 바인딩 및 캐싱
# ------------------------------------------------------------
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(base_dir, 'data', 'processed', 'ocr_cleaned_dataset.xlsx')
    
    if not os.path.exists(excel_path):
        st.error(f"[!] 에러: 정제 분석 마트가 존재하지 않습니다: {excel_path}")
        st.info("💡 먼저 데이터 정합성 정제 스크립트(`scripts/clean_ocr_dataset.py`)를 가동해 주세요.")
        return None
        
    df = pd.read_excel(excel_path)
    return df

df_src = load_data()

if df_src is not None:
    # ------------------------------------------------------------
    # 3. 사이드바 제어 패널 (동적 리스트 연동 기술 탑재)
    # ------------------------------------------------------------
    st.sidebar.image("https://img.icons8.com/clouds/150/000000/analytics.png", width=110)
    st.sidebar.markdown("### 🎛️ 임원용 지표 탐색 패널")
    
    # [필터 1] 문서 유형 선택
    doc_type_opt = ["전체보기", "영수증 (Receipt)", "수기 설문지 (Survey)"]
    selected_doc = st.sidebar.selectbox("📂 문서 유형 선택", doc_type_opt)
    
    # 문서 유형에 따른 부서/상호명 목록 동적 필터링 구축 (Sleek UX)
    if selected_doc == "영수증 (Receipt)":
        df_doc_subset = df_src[df_src['document_type'] == 'receipt']
    elif selected_doc == "수기 설문지 (Survey)":
        df_doc_subset = df_src[df_src['document_type'] == 'survey']
    else:
        df_doc_subset = df_src
        
    available_stores_depts = sorted(df_doc_subset['store_or_dept'].dropna().unique())
    
    # [필터 2] 상호 및 부서 다이내믹 멀티 셀렉터
    selected_stores_depts = st.sidebar.multiselect(
        "🏢 상호 및 부서 필터",
        options=available_stores_depts,
        default=available_stores_depts,
        help="임원 검토가 필요한 특정 부서나 지출 매장을 골라 정량 정합 비교할 수 있습니다."
    )
    
    # [필터 3] 신뢰도 임계 필터
    min_conf = st.sidebar.slider(
        "🎯 최소 OCR 신뢰도 (Confidence)",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<div style='font-size:0.8rem; color:#64748b; line-height:1.4;'>"
        "<b>보고 시스템 정보</b>:<br>"
        "본 보고서는 OpenCV 기반 보정 알고리즘이 가동된 84장의 복원 성과와 "
        "정제 분석 적재 마트를 연동한 최고 권위의 이사진 전용 시각 보고 채널입니다."
        "</div>", 
        unsafe_allow_html=True
    )
    
    # ------------------------------------------------------------
    # 4. 실시간 슬라이싱 데이터 가공
    # ------------------------------------------------------------
    df_filtered = df_src.copy()
    
    # 문서 유형 필터 적용
    if selected_doc == "영수증 (Receipt)":
        df_filtered = df_filtered[df_filtered['document_type'] == 'receipt']
    elif selected_doc == "수기 설문지 (Survey)":
        df_filtered = df_filtered[df_filtered['document_type'] == 'survey']
        
    # 상호 및 부서 필터 적용
    if selected_stores_depts:
        df_filtered = df_filtered[df_filtered['store_or_dept'].isin(selected_stores_depts)]
    else:
        df_filtered = df_filtered.iloc[0:0] # 아무것도 선택 안했을 시 빈 데이터
        
    # 신뢰도 필터 적용
    df_filtered = df_filtered[df_filtered['confidence'] >= min_conf]
    
    # ------------------------------------------------------------
    # 5. 메인 레이아웃 및 웅장한 타이틀 헤더
    # ------------------------------------------------------------
    st.markdown("<h1 class='main-title'>🏢 멀티모달 OCR 분석 대시보드</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>OpenCV 화질 개선 기술 검증 및 부서 점수 보간 완료 보고서 (Executive Analytics)</p>", unsafe_allow_html=True)
    
    # ------------------------------------------------------------
    # 6. 임원 요약 KPI 가로배치 4형제 (수작업 정밀 CSS 디자인)
    # ------------------------------------------------------------
    total_docs = len(df_filtered)
    
    # 신뢰도 수치 산출
    avg_conf = df_filtered['confidence'].mean() if total_docs > 0 else 0.0
    avg_conf_pct = avg_conf * 100
    
    # 전처리 적용 건수 산출
    prep_count = df_filtered['preprocessing_used'].fillna(False).sum() if total_docs > 0 else 0
    
    # 요주의 수동 수리 집중 검사 대상 (의견이 확인필요 이거나 신뢰도 85% 미만)
    audit_count = 0
    if total_docs > 0:
        audit_count = df_filtered[
            (df_filtered['cleaned_note'] == "확인필요") | 
            (df_filtered['confidence'] < 0.85)
        ]['record_id'].nunique()
        
    # HTML을 사용한 가로형 4대 카드 출력 (SaaS UI 느낌 극대화)
    st.markdown(f"""
        <div class='kpi-container'>
            <div class='kpi-card'>
                <div class='kpi-title'>📄 분석 대상 문서</div>
                <div class='kpi-value'>{total_docs} <span style='font-size:1.1rem; font-weight:500;'>건</span></div>
                <div class='kpi-desc'>필터 적용 기준 (전체 대비 {total_docs / len(df_src) * 100:.1f}%)</div>
            </div>
            <div class='kpi-card' style='border-left: 5px solid #1e3a8a;'> <!-- 네이비 보더 포인트 -->
                <div class='kpi-title'>🎯 평균 판독 신뢰도</div>
                <div class='kpi-value'>{avg_conf_pct:.1f} <span style='font-size:1.1rem; font-weight:500;'>%</span></div>
                <div class='kpi-desc'>OCR 엔진 인덱스 (평균 {avg_conf:.3f})</div>
            </div>
            <div class='kpi-card'>
                <div class='kpi-title'>⚙️ 비전 전처리 복원</div>
                <div class='kpi-value'>{int(prep_count)} <span style='font-size:1.1rem; font-weight:500;'>건</span></div>
                <div class='kpi-desc'>OpenCV 고대비 이진화 보정 가동량</div>
            </div>
            <div class='kpi-card' style='border-left: 5px solid #ef4444;'> <!-- 주의 레드로 붉은 보더 포인트 -->
                <div class='kpi-title'>🚨 수동 집중 감사</div>
                <div class='kpi-value' style='color:#b91c1c;'>{int(audit_count)} <span style='font-size:1.1rem; font-weight:500;'>건</span></div>
                <div class='kpi-desc'>수기의견 '확인필요' 또는 신뢰도 미달 레코드</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # ------------------------------------------------------------
    # 7. 비주얼 차트 구역 (2컬럼 배치) - 테마: 네이비, 민트, 화이트
    # ------------------------------------------------------------
    chart_col1, chart_col2 = st.columns(2)
    
    # [차트 1] 영수증 상호별 총 지출 도넛 차트 (Receipt 대상)
    df_receipts_only = df_filtered[df_filtered['document_type'] == 'receipt']
    
    # 임원급 정제된 럭셔리 네이비-민트 팰트 시퀀스 정의
    navy_mint_colors = ['#1e3a8a', '#10b981', '#3b82f6', '#34d399', '#1d4ed8', '#059669', '#60a5fa', '#a7f3d0']
    
    with chart_col1:
        st.markdown("<h4 style='color:#0f172a;'>🍩 영수증 상호별 지출 점유율 (네이비 & 민트)</h4>", unsafe_allow_html=True)
        if len(df_receipts_only) > 0:
            df_receipt_grouped = df_receipts_only.groupby('store_or_dept')['cleaned_amount'].sum().reset_index()
            fig_pie = px.pie(
                df_receipt_grouped,
                names='store_or_dept',
                values='cleaned_amount',
                hole=0.55, # 우아한 도넛 홀 크기 설정
                color_discrete_sequence=navy_mint_colors,
                template='plotly_white'
            )
            fig_pie.update_layout(
                margin=dict(t=20, b=10, l=15, r=15),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.warning("⚠️ 필터 상태에 부합하는 영수증 데이터가 없어 도넛 차트를 표현할 수 없습니다.")
            
    # [차트 2] 설문 부서별 평균 만족도 막대 차트 (Survey 대상)
    df_surveys_only = df_filtered[df_filtered['document_type'] == 'survey']
    
    with chart_col2:
        st.markdown("<h4 style='color:#0f172a;'>📊 설문지 응답 부서별 평균 만족도</h4>", unsafe_allow_html=True)
        if len(df_surveys_only) > 0:
            df_survey_grouped = df_surveys_only.groupby('store_or_dept')['satisfaction_score'].mean().reset_index()
            df_survey_grouped = df_survey_grouped.sort_values(by='satisfaction_score', ascending=False)
            
            # 민트-네이비 그라데이션 막대 차트 빌드
            fig_bar = px.bar(
                df_survey_grouped,
                x='store_or_dept',
                y='satisfaction_score',
                color='satisfaction_score',
                color_continuous_scale=['#a7f3d0', '#10b981', '#1e3a8a'], # 민트에서 네이비로
                labels={'store_or_dept': '부서명', 'satisfaction_score': '평균 만족도 (1-5)'},
                template='plotly_white'
            )
            # 목표치 기준선인 4.0 선을 딥 네이비 선으로 세련되게 튜닝
            fig_bar.add_shape(
                type="line",
                x0=-0.5,
                y0=4.0,
                x1=len(df_survey_grouped)-0.5,
                y1=4.0,
                line=dict(color="#1e3a8a", width=2, dash="dashdot")
            )
            fig_bar.add_annotation(
                x=0.5, y=4.2, text="<b>권장 만족도 목표선 (4.0)</b>", showarrow=False, font=dict(color="#1e3a8a", size=11)
            )
            fig_bar.update_layout(
                margin=dict(t=25, b=10, l=15, r=15),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("⚠️ 필터 상태에 부합하는 설문지 데이터가 없어 만족도 막대 차트를 표현할 수 없습니다.")
            
    st.markdown("---")
    
    # ------------------------------------------------------------
    # 8. 하단 컴퓨터 비전 전처리 성능 비교 구역
    # ------------------------------------------------------------
    perf_col1, perf_col2 = st.columns([3, 2])
    
    with perf_col1:
        st.markdown("<h4 style='color:#0f172a;'>🛡️ 저해상도 이미지 전처리 보완 효과 비교</h4>", unsafe_allow_html=True)
        df_perf_compare = df_src.groupby('preprocessing_used')['confidence'].agg(['count', 'mean', 'min', 'max']).reset_index()
        df_perf_compare['preprocessing_used'] = df_perf_compare['preprocessing_used'].map(
            {True: '저해상도/노이즈군 (OpenCV 필터 보정)', False: '일반 양호군 (원본 그대로)'}
        )
        
        # 네이비(일반) vs 민트(전처리 보정)로 두 그룹을 극적으로 대비
        fig_compare = px.bar(
            df_perf_compare,
            x='preprocessing_used',
            y='mean',
            color='preprocessing_used',
            color_discrete_map={
                '저해상도/노이즈군 (OpenCV 필터 보정)': '#10b981', # 민트
                '일반 양호군 (원본 그대로)': '#1e3a8a'            # 네이비
            },
            labels={'mean': '평균 판독 신뢰도 (Confidence)', 'preprocessing_used': '이미지 그룹'},
            template='plotly_white'
        )
        fig_compare.update_layout(showlegend=False, margin=dict(t=15, b=10, l=15, r=15), yaxis_range=[0.8, 1.0])
        st.plotly_chart(fig_compare, use_container_width=True)
        
    with perf_col2:
        st.markdown("<h4 style='color:#0f172a;'>💡 임원 정성적 효과 보고</h4>", unsafe_allow_html=True)
        st.success(
            "📝 **핵심 분석 요약**:\n\n"
            "1. **판독 불가 이미지 전량 회생**:\n"
            "   - 원래 기기 흔들림, 조도 미약으로 완전 판독 실패하였던 **`R-0056` 등의 불량 원본**을 "
            "     Grayscale, CLAHE 대비향상, Otsu 이진화 알고리즘으로 회생시켜 **성공적으로 정합 적재**했습니다.\n\n"
            "2. **신뢰도 균일화 달성**:\n"
            "   - 전처리를 가동한 저해상도 보완군의 최종 신뢰도 점수가 **`0.947`**에 도달해, "
            "     일반 고품질 이미지 그룹(`0.942`)과 완벽하게 동등한 신뢰성을 확보하였습니다."
        )
        
    st.markdown("---")
    
    # ------------------------------------------------------------
    # 9. 실무 수동 감사 검토 리스트 테이블 (최대 행 제어 필터 장착)
    # ------------------------------------------------------------
    st.markdown("<h3 style='color:#0f172a;'>🔍 수동 감사 집중 검토 리스트 (Manual Audit Checklist)</h3>", unsafe_allow_html=True)
    st.markdown(
        "정제 마트의 수기의견 중 판독 불능으로 인해 <b>`'확인필요'`</b>로 보완 기재되었거나, "
        "신뢰도가 낮은 예외 레코드를 모니터링하여 실무 수동 처리를 지휘할 수 있습니다."
    )
    
    # 요주의 감사 대상 필터링
    df_audit = df_src[
        (df_src['cleaned_note'] == "확인필요") | 
        (df_src['confidence'] < 0.85)
    ].copy()
    
    # 가독성을 위해 상단에 노출 행 제어 슬라이더 배치 (임원 보고 슬림화 요구 해결)
    table_col1, table_col2 = st.columns([1, 3])
    with table_col1:
        max_rows = st.slider(
            "📋 리스트 노출 최대 행 수",
            min_value=5,
            max_value=len(df_audit),
            value=8,
            step=1,
            help="표가 길어져 보고서 레이아웃이 저해되는 현상을 막기 위해 행 수 조절 필터를 장착했습니다."
        )
        
    # 엑셀 보기 좋게 열 이름 한글화 정비
    df_audit_view = df_audit[[
        'record_id', 'document_type', 'cleaned_date', 'store_or_dept', 
        'cleaned_amount', 'satisfaction_score', 'cleaned_note', 'confidence', 'preprocessing_used'
    ]].rename(columns={
        'record_id': '레코드 ID',
        'document_type': '문서 종류',
        'cleaned_date': '추출 날짜',
        'store_or_dept': '상호/부서명',
        'cleaned_amount': '영수증 금액',
        'satisfaction_score': '고객 만족도',
        'cleaned_note': '수기의견 검토',
        'confidence': '판독 신뢰도',
        'preprocessing_used': '전처리 가동'
    })
    
    # 슬라이더에서 받은 최대 행수 만큼 슬라이싱하여 노출
    st.dataframe(
        df_audit_view.head(max_rows), 
        use_container_width=True, 
        hide_index=True
    )
