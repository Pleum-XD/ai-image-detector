import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import gdown  # ใช้ gdown เพื่อโหลดไฟล์ขนาดใหญ่จาก Google Drive ได้โดยตรง

# --- 1. ตั้งค่าการดาวน์โหลดไฟล์โมเดลจาก Google Drive ---
MODEL_PATH = 'ai_detector_weight.pth'
FILE_ID = '1bX2pN8u-uNFE8fABLfxDl6n0yw25W115' 
# ลิงก์สำหรับ gdown
MODEL_URL = f'https://drive.google.com/uc?id={FILE_ID}'

def download_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner('📦 กำลังดาวน์โหลดโมเดลจาก Google Drive (ข้ามหน้าตรวจสอบไวรัส)...'):
            try:
                # ใช้ gdown โหลดไฟล์จริงมาทับไฟล์เดิมที่อาจจะเสีย
                gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
                st.success('✅ ดาวน์โหลดโมเดลสำเร็จ!')
            except Exception as e:
                st.error(f'❌ ไม่สามารถดาวน์โหลดโมเดลได้: {e}')
                st.info("ตรวจสอบว่าไฟล์ใน Google Drive เปิดแชร์แบบ 'Anyone with the link' หรือยัง")

# --- 2. โครงสร้างโมเดล (ResNet18) ---
def get_model_structure():
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) # 0=AI, 1=Real
    return model

@st.cache_resource
def load_trained_model():
    # เรียกฟังก์ชันดาวน์โหลดก่อน
    download_model()
    
    if os.path.exists(MODEL_PATH):
        try:
            model = get_model_structure()
            # แก้ไขเรื่องความปลอดภัย PyTorch ด้วย weights_only=False
            state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
            model.load_state_dict(state_dict)
            model.eval()
            return model
        except Exception as e:
            # หากยังเจอ Error เรื่อง invalid load key ให้ลบไฟล์ที่เสียทิ้งเพื่อให้ระบบโหลดใหม่รอบหน้า
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            st.error(f"❌ เกิดข้อผิดพลาดในการโหลด Weight: {e}")
            st.warning("ระบบได้ลบไฟล์ที่เสียทิ้งแล้ว กรุณา Refresh หรือ Reboot app อีกครั้งเพื่อโหลดใหม่")
            return None
    return None

# --- 3. ส่วนหน้าตาเว็บไซต์ (UI) ---
st.set_page_config(page_title="AI vs Human Image Detector", page_icon="🛡️")

st.title("🛡️ AI Image Detector")
st.markdown("---")
st.write("อัปโหลดรูปภาพเพื่อตรวจสอบว่าสร้างโดย AI หรือเป็นรูปถ่ายจริง")

# โหลดโมเดล
model = load_trained_model()

# ส่วนอัปโหลดรูปภาพ
uploaded_file = st.file_uploader("เลือกรูปภาพ (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='รูปภาพที่อัปโหลด', use_container_width=True)
    
    if st.button('🚀 เริ่มการวิเคราะห์'):
        if model is not None:
            with st.spinner('AI กำลังวิเคราะห์...'):
                # Preprocessing
                preprocess = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
                input_tensor = preprocess(image).unsqueeze(0)

                # Prediction
                with torch.no_grad():
                    output = model(input_tensor)
                    prob = torch.nn.functional.softmax(output[0], dim=0)
                
                ai_score = prob[0].item() * 100
                real_score = prob[1].item() * 100

                # แสดงผล
                st.markdown("### 📊 ผลการวิเคราะห์")
                col1, col2 = st.columns(2)
                col1.metric("โอกาสที่เป็น AI", f"{ai_score:.2f}%")
                col2.metric("โอกาสที่เป็นรูปจริง", f"{real_score:.2f}%")

                if ai_score > real_score:
                    st.error(f"⚠️ ผลลัพธ์: น่าจะสร้างโดย **AI** ({ai_score:.1f}%)")
                else:
                    st.success(f"✅ ผลลัพธ์: น่าจะเป็น **รูปถ่ายจริง** ({real_score:.1f}%)")
                
                st.progress(ai_score / 100)
        else:
            st.error("โมเดลไม่พร้อมใช้งาน กรุณารีเฟรชหน้าเว็บ")

st.markdown("---")
st.caption("AI Detector Project | Powered by PyTorch & Streamlit")
