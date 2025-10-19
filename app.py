# -*- coding: utf-8 -*-
import streamlit as st
import torch
import cv2
import numpy as np
import os
from skimage.feature import hog
from sklearn.svm import SVC  # Cần import để torch nhận diện lớp SVC
from PIL import Image
import io

# --- CÁC HÀM HỖ TRỢ (ĐÃ SỬA LỖI CÚ PHÁP) ---

# Tối ưu hóa: Cache model để không phải tải lại mỗi lần tương tác
@st.cache_resource
def load_svm_model(model_path):
    """Tải mô hình SVM từ file .pth"""
    st.info(f"Đang tải mô hình từ: {model_path}...")
    if not os.path.exists(model_path):
        st.error(f"LỖI: Không tìm thấy file mô hình tại: {model_path}")
        return None
    try:
        # Thêm 'weights_only=False' để tải đối tượng sklearn
        model = torch.load(model_path, weights_only=False)
        st.success("Tải mô hình thành công!")
        return model
    except Exception as e:
        st.error(f"LỖI khi tải mô hình: {e}")
        return None

def extract_features_from_image(img_array):
    """Trích xuất đặc trưng HOG từ một mảng numpy ảnh."""
    # Chuyển ảnh sang grayscale
    # Ảnh từ PIL có thể có 4 kênh (RGBA), cần xử lý
    if img_array.shape[2] == 4:
         img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
         
    img_gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    
    # Resize về kích thước chuẩn (giống khi train)
    img = cv2.resize(img_gray, (128, 128))

    # Trích xuất đặc trưng HOG
    features = hog(img,
                   orientations=9,
                   pixels_per_cell=(16, 16),
                   cells_per_block=(2, 2),
                   visualize=False,
                   block_norm='L2-Hys')

    # Thêm std_dev
    std_dev = np.std(img)
    combined_features = np.hstack((features, std_dev))

    return combined_features

# --- GIAO DIỆN ỨNG DỤNG STREAMLIT ---

# Cấu hình tên Lớp
CLASS_NAMES = {
    0: 'Non-Phone (Không phải điện thoại)',
    1: 'Non-Defective (Không lỗi)',
    2: 'Defective (Bị lỗi/Vỡ)'
}

# Tiêu đề ứng dụng (Đã sửa lỗi emoji)
st.set_page_config(page_title="Nhận diện lỗi màn hình điện thoại", page_icon=":iphone:")
st.title("📱Ứng dụng nhận diện lỗi màn hình điện thoại")
st.write("Tải lên một hình ảnh để mô hình dự đoán xem đó có phải điện thoại không, và màn hình có bị lỗi (vỡ) hay không.")

# Sidebar (thanh bên) để hiển thị thông tin thêm
st.sidebar.header("Thông tin mô hình")
st.sidebar.write("Mô hình này sử dụng **Support Vector Machine (SVM)** với đặc trưng **Histogram of Oriented Gradients (HOG)**.")
st.sidebar.write("Nó được huấn luyện để phân loại ảnh thành 3 lớp:")
st.sidebar.markdown("- **Non-Phone**: Vật thể không phải điện thoại.")
st.sidebar.markdown("- **Non-Defective**: Điện thoại bình thường, không lỗi.")
st.sidebar.markdown("- **Defective**: Điện thoại có màn hình bị lỗi/vỡ.")


# Tải mô hình
model_path = "svm_model.pth"
model = load_svm_model(model_path)


# Widget để tải file ảnh lên
uploaded_file = st.file_uploader(
    "Chọn một file ảnh...", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and model is not None:
    # Đọc file ảnh người dùng tải lên
    image = Image.open(uploaded_file)
    
    # Hiển thị ảnh
    st.image(image, caption="Ảnh đã tải lên", use_column_width=True)
    
    # Nút bấm để bắt đầu dự đoán
    if st.button("Bắt đầu dự đoán"):
        with st.spinner('Đang xử lý và dự đoán...'):
            # Chuyển ảnh PIL sang dạng mảng numpy của OpenCV
            image_np = np.array(image)
            
            # Trích xuất đặc trưng
            features = extract_features_from_image(image_np)
            
            # Chuẩn bị features cho model (reshape 1D -> 2D)
            features_2d = features.reshape(1, -1)
            
            # Dự đoán
            prediction_id = model.predict(features_2d)[0]
            prediction_name = CLASS_NAMES[prediction_id]
            
            # Hiển thị kết quả
            st.subheader("🔮 Kết quả dự đoán")
            if prediction_id == 2: # Lỗi
                st.error(f"👉 **{prediction_name}**")
            elif prediction_id == 1: # Bình thường
                st.success(f"👉 **{prediction_name}**")
            else: # Không phải điện thoại
                st.warning(f"👉 **{prediction_name}**")