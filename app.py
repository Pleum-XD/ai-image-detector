import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import urllib.request

# --- 1. ตั้งค่าการดาวน์โหลดไฟล์โมเดลจาก Google Drive ---
MODEL_PATH = 'ai_detector_weight.pth'
# ใช้ File ID ที่คุณให้มา
FILE_ID = '1bX2pN8u-uNFE8fABLfxDl6n0yw25W115' 
MODEL_URL = f'https://drive.google.com/uc?export=download&id={FILE_ID}'

def download_model():
    # ตรวจสอบว่ามีไฟล์โมเดลในระบบหรือยัง
    if not os.path.exists(MODEL_PATH):
        with st.spinner('📦 กำลังดาวน์โหลดสมอง AI จาก Google Drive (ประมาณ 45-100MB)...'):
            try:
                # ทำการดาวน์โหลดไฟล์
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
                st.success('✅ ดาวน์โหลดโมเดลสำเร็จ!')
            except Exception as e:
                st.error(f'❌ ไม่สามารถดาวน์โหลดโมเดลได้: {e}')
                st.info("ตรวจสอบว่าไฟล์ใน Google Drive เปิดแชร์แบบ 'Anyone with the link' (ทุกคนที่มีลิงก์) แล้วหรือยัง")

# --- 2. โครงสร้างโมเดล (ResNet18) ---
def get_model_structure():
    # ใช้ ResNet18 ตามที่เราวางแผนไว้
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    # แก้ไขชั้นสุดท้ายให้รองรับ 2 Class (0=AI, 1=Real)
    model.fc = nn.Linear(num_ftrs, 2)
    return model

@st.cache_resource
def load_trained_model():
    # เรียกฟังก์ชันดาวน์โหลดก่อน
    download_model()
    
    if os.path.exists(MODEL_PATH):
        try:
            model = get_model_structure()
            # โหลด Weight เข้าไปในโมเดล (ใช้ CPU สำหรับการรันบนเว็บ)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
            model.eval()
            return model
        except Exception as e:
            st.error(f"❌ เกิดข้อผิดพลาดในการโหลด Weight: {e}")
            return None
    return None

# --- 3. ส่วนหน้าตาเว็บไซต์ (UI) ---
st.set_page_config(page_title="AI vs Human Image Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ AI Image Detector")
st.markdown("---")
st.write("อัปโหลดรูปภาพเพื่อตรวจสอบว่าสร้างโดย **AI** หรือเป็น **รูปถ่ายจริง**")

# เริ่มโหลดโมเดลเตรียมไว้
model = load_trained_model()

# ส่วนอัปโหลดรูปภาพ
uploaded_file = st.file_uploader("เลือกรูปภาพ (รองรับ JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # เปิดรูปภาพและจัดการสีให้เป็น RGB
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='รูปภาพที่คุณอัปโหลด', use_container_width=True)
    
    if st.button('🚀 เริ่มการวิเคราะห์รูปภาพ'):
        if model is not None:
            with st.spinner('AI กำลังวิเคราะห์โครงสร้างพิกเซล...'):
                # --- Preprocessing ---
                # ปรับขนาดเป็น 224x224 และทำ Normalize ตามค่ามาตรฐาน ImageNet
                preprocess = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
                input_tensor = preprocess(image).unsqueeze(0)

                # --- การทำนายผล (Prediction) ---
                with torch.no_grad():
                    output = model(input_tensor)
                    # แปลงค่า Output เป็นค่าความมั่นใจ (%)
                    prob = torch.nn.functional.softmax(output[0], dim=0)
                
                # แยกคะแนน (Class 0 = AI, Class 1 = Real)
                ai_score = prob[0].item() * 100
                real_score = prob[1].item() * 100

                # --- แสดงผลลัพธ์ ---
                st.markdown("### 📊 ผลการวิเคราะห์")
                col1, col2 = st.columns(2)
                col1.metric("โอกาสที่เป็น AI", f"{ai_score:.2f}%")
                col2.metric("โอกาสที่เป็นรูปจริง", f"{real_score:.2f}%")

                if ai_score > real_score:
                    st.error(f"⚠️ ผลลัพธ์: มั่นใจว่าสร้างโดย **AI Generated** ({ai_score:.1f}%)")
                else:
                    st.success(f"✅ ผลลัพธ์: มั่นใจว่าเป็น **รูปถ่ายจริง** ({real_score:.1f}%)")
                
                # แถบ Progress Bar แสดงความมั่นใจฝั่ง AI
                st.write("ระดับความมั่นใจของ AI:")
                st.progress(ai_score / 100)
        else:
            st.error("โมเดลยังไม่พร้อมใช้งาน กรุณารีเฟรชหน้าเว็บหรือตรวจสอบไฟล์โมเดล")

st.markdown("---")
st.caption("พัฒนาโดยใช้ PyTorch และ Streamlit | โมเดลพื้นฐาน: ResNet18")
