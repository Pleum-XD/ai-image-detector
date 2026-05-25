import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --- 1. ตั้งค่าหน้าตาเว็บ ---
st.set_page_config(page_title="AI Image Detector", page_icon="🛡️")
st.title("🛡️ AI Image Detector")
st.write("ระบบตรวจจับรูปภาพที่สร้างโดย AI (ทดสอบด้วยโมเดล ResNet18)")

# --- 2. โหลดโมเดล (สมอง AI) ---
@st.cache_resource
def load_model():
    # สร้างโครงสร้างให้เหมือนตอนเทรนใน Colab
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) # แยก 2 อย่างคือ AI และ รูปจริง
    
    # โหลดไฟล์ Weight (ต้องมีไฟล์ ai_detector_weight.pth ในโฟลเดอร์เดียวกัน)
    try:
        model.load_state_dict(torch.load('ai_detector_weight.pth', map_location=torch.device('cpu')))
        model.eval()
        return model
    except FileNotFoundError:
        st.error("❌ ไม่พบไฟล์ 'ai_detector_weight.pth' กรุณานำไฟล์มาวางในโฟลเดอร์เดียวกับโค้ดนี้")
        return None

model = load_model()

# --- 3. ส่วนการอัปโหลดและประมวลผล ---
uploaded_file = st.file_uploader("เลือกรูปภาพที่ต้องการตรวจสอบ...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # แสดงรูปที่ผู้ใช้อัปโหลด
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='รูปภาพที่อัปโหลด', use_container_width=True)
    
    if st.button('เริ่มการตรวจสอบ'):
        if model is not None:
            with st.spinner('กำลังวิเคราะห์เม็ดพิกเซล...'):
                # Preprocessing: ปรับรูปให้เหมือนตอนเทรน (Resize 224x224)
                preprocess = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
                input_tensor = preprocess(image).unsqueeze(0)

                # ส่งรูปให้ AI ทายผล
                with torch.no_grad():
                    output = model(input_tensor)
                    prob = torch.nn.functional.softmax(output[0], dim=0)
                
                # แสดงผลลัพธ์ %
                ai_score = prob[0].item() * 100
                real_score = prob[1].item() * 100

                st.subheader("ผลการวิเคราะห์")
                col1, col2 = st.columns(2)
                col1.metric("โอกาสที่เป็น AI", f"{ai_score:.2f}%")
                col2.metric("โอกาสที่เป็นรูปจริง", f"{real_score:.2f}%")

                if ai_score > real_score:
                    st.error(f"⚠️ ผลลัพธ์: น่าจะสร้างโดย AI ({ai_score:.2f}%)")
                else:
                    st.success(f"✅ ผลลัพธ์: น่าจะเป็นรูปถ่ายจริง ({real_score:.2f}%)")
