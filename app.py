import streamlit as st
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, pipeline

# إعداد الصفحة الأساسية
st.set_page_config(page_title="Little Atlas Classifier", page_icon="🌍", layout="wide")

# الثوابت
MODEL_NAME = "VolodymyrPugachov/BioClinicalBERT-Triage"
SUBFOLDER = "checkpoint-6378"
APP_VERSION = "v1.0.0"

# --- التنسيق باستخدام CSS ---
st.markdown(
    """
    <style>
    .disclaimer-box {
        background-color: #ffebee;
        color: #c62828;
        padding: 15px;
        border-radius: 5px;
        margin-bottom: 25px;
        border-left: 5px solid #d32f2f;
        font-family: sans-serif;
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #F8F9FA;
        color: #6c757d;
        text-align: center;
        padding: 10px;
        font-size: 14px;
        border-top: 1px solid #e9ecef;
        z-index: 999;
    }
    .main-header {
        color: #2C3E50;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- إخلاء المسؤولية (Disclaimer) ---
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>⚠️ إخلاء مسؤولية طبي:</strong> هذا التطبيق يعتمد على نماذج الذكاء الاصطناعي لتوفير تصنيفات وتوصيات طبية مبدئية فقط، ولا يُعد بأي حال من الأحوال بديلاً عن الاستشارة الطبية المتخصصة، ولا يجب الاعتماد عليه لاتخاذ قرارات طبية حرجة. يرجى دائماً مراجعة طبيب مختص.
    </div>
    """,
    unsafe_allow_html=True
)

# --- ترويسة التطبيق (Header) ---
col1, col2 = st.columns([1, 4])
with col1:
    # سيتم استبدال هذه الأيقونة بلوجو الشركة الخاص
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=120)

with col2:
    st.markdown("<h1 class='main-header'>Little Atlas classifier</h1>", unsafe_allow_html=True)
    st.markdown("##### المدعوم بالذكاء الاصطناعي لتحليل وتصنيف حالات المرضى")

st.divider()

# --- تحميل النموذج باستخدام التخزين المؤقت ---
@st.cache_resource(show_spinner="⏳ جاري تحميل النظام الطبي الذكي في الذاكرة (للمرة الأولى فقط)...")
def load_model():
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, subfolder=SUBFOLDER)
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, subfolder=SUBFOLDER)
    classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, top_k=None)
    return classifier

try:
    classifier = load_model()
except Exception as e:
    st.error(f"حدث خطأ أثناء تحميل النموذج: {e}")
    st.stop()

# --- واجهة إدخال البيانات ---
st.subheader("📝 إدخال بيانات المريض")
col_input1, col_input2 = st.columns(2)

with col_input1:
    symptoms = st.text_area("الأعراض الرئيسية (نص حر) *", height=130, placeholder="مثال: ألم شديد في الصدر يمتد للذراع الأيسر...")
    history = st.text_area("التاريخ الطبي (نص حر)", height=100, placeholder="مثال: ضغط دم مرتفع، سكري...")

with col_input2:
    age = st.number_input("العمر (اختياري)", min_value=0, max_value=120, value=30, step=1)
    gender = st.selectbox("الجنس (اختياري)", ["غير محدد", "ذكر", "أنثى"])
    st.markdown("<br>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("إرفاق تقرير طبي (صورة/PDF) - (ميزة للتطوير المستقبلي)", type=['png', 'jpg', 'jpeg', 'pdf'])

# --- زر التحليل ---
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🔍 تحليل وتصنيف الحالة", type="primary", use_container_width=True):
    if not symptoms.strip():
        st.warning("يرجى إدخال الأعراض الرئيسية على الأقل للتمكن من التحليل.")
    else:
        with st.spinner("جاري تحليل البيانات عبر شبكات الذكاء الاصطناعي..."):
            # دمج البيانات لتغذية النموذج
            patient_info = f"Age: {age}, Gender: {gender}. " if age or gender != "غير محدد" else ""
            full_text = f"{patient_info} Symptoms: {symptoms}. Medical History: {history}"
            
            # الحصول على النتائج
            results = classifier(full_text)[0]
            df_results = pd.DataFrame(results)
            
            # قاموس التعريب
            translation_map = {
                "Emergency": "طوارئ قصوى",
                "Urgent": "حالة عاجلة",
                "Non-Urgent": "حالة غير عاجلة",
                "Routine": "حالة روتينية",
                "Follow-up": "متابعة طبية"
            }
            df_results['التصنيف'] = df_results['label'].map(translation_map)
            
            top_prediction = df_results.iloc[0]
            top_label_en = top_prediction['label']
            top_label_ar = top_prediction['التصنيف']
            top_score = top_prediction['score']
            
            st.divider()
            st.subheader("📊 نتائج التحليل والتصنيف:")
            
            # نظام تلوين للحالات بناءً على الخطورة
            color_map = {
                "Emergency": "#d32f2f",   # أحمر (طوارئ قصوى)
                "Urgent": "#ed6c02",      # برتقالي (عاجل)
                "Non-Urgent": "#0288d1",  # أزرق (غير عاجل)
                "Routine": "#2e7d32",     # أخضر (روتيني)
                "Follow-up": "#9c27b0"    # بنفسجي (متابعة)
            }
            bg_color = color_map.get(top_label_en, "#2ECC71")
            
            st.markdown(
                f"""
                <div style="background-color: {bg_color}; color: white; padding: 25px; border-radius: 12px; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <h2 style="margin:0; color:white;">التصنيف المقترح: {top_label_ar}</h2>
                    <p style="margin-top:10px; font-size:18px;">نسبة الثقة المدعومة بالذكاء الاصطناعي: <strong>{top_score:.2%}</strong></p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.write("#### تفاصيل مستويات الثقة للفئات الأخرى:")
            
            # رسم بياني متطور باستخدام Altair
            import altair as alt
            df_results['نسبة الثقة %'] = (df_results['score'] * 100).round(2)
            
            chart = alt.Chart(df_results).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
                x=alt.X('نسبة الثقة %:Q', title='نسبة الثقة (%)', scale=alt.Scale(domain=[0, 100])),
                y=alt.Y('التصنيف:N', title='', sort='-x'),
                color=alt.Color('label:N', scale=alt.Scale(
                    domain=list(color_map.keys()),
                    range=list(color_map.values())
                ), legend=None),
                tooltip=['التصنيف', 'نسبة الثقة %']
            ).properties(
                height=350
            ).configure_axis(
                labelFontSize=14,
                titleFontSize=16,
                labelColor="#2C3E50",
                titleColor="#2C3E50"
            )
            
            st.altair_chart(chart, use_container_width=True)

# --- تذييل الصفحة (Footer) ---
st.markdown(
    f"""
    <br><br><br>
    <div class="footer">
        prod by <strong>Little CHAT AI Company</strong> | الإصدار {APP_VERSION}
    </div>
    """,
    unsafe_allow_html=True
)