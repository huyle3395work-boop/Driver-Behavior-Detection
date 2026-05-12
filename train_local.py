import os
import cv2
import re  # Thêm thư viện này để xử lý tên file
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

# 1. ÉP CHẠY CPU (Để máy ROG không bị quá tải hoặc lỗi Driver GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# 2. CẤU HÌNH THÔNG SỐ
BASE_PATH = 'Capture_Data'
NEW_CLASSES = ['c0', 'c1', 'c2', 'c3']
IMG_SIZE = 224
SEQ_LEN = 10

# --- HÀM HỖ TRỢ SẮP XẾP TÊN FILE TỰ NHIÊN (1, 2, 10 thay vì 1, 10, 2) ---
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

# --- CÁC LỚP ATTENTION (BẢN CHUẨN KERAS 3) ---
class SpatialAttention(layers.Layer):
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(1, kernel_size, padding='same', activation='sigmoid')
    def build(self, input_shape):
        c_shape = list(input_shape); c_shape[-1] = 2
        self.conv.build(tuple(c_shape))
        super().build(input_shape)
    def call(self, inputs):
        avg_p = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_p = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return inputs * self.conv(tf.concat([avg_p, max_p], axis=-1))
    def compute_output_shape(self, input_shape): return input_shape

class TemporalAttention(layers.Layer):
    def __init__(self, **kwargs): super().__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")
        super().build(input_shape)
    def call(self, inputs):
        e = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(inputs * a, axis=1)
    def compute_output_shape(self, input_shape): return (input_shape[0], input_shape[-1])

# --- XÂY DỰNG MODEL ---
def build_model():
    inputs = layers.Input(shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3))
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = False 
    
    x = layers.TimeDistributed(base)(inputs)
    x = layers.TimeDistributed(SpatialAttention())(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = TemporalAttention()(x)
    outputs = layers.Dense(len(NEW_CLASSES), activation='softmax')(x)
    return Model(inputs, outputs)

# --- NẠP DỮ LIỆU ---
print("--- Dang nap du lieu vao RAM... ---")
X, y = [], []
for idx, c in enumerate(NEW_CLASSES):
    p = os.path.join(BASE_PATH, c)
    if not os.path.exists(p): 
        print(f"Loi: Khong thay folder {c}!")
        continue
    
    # LẤY DANH SÁCH FILE VÀ SẮP XẾP TỰ NHIÊN
    raw_imgs = [f for f in os.listdir(p) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    imgs = sorted(raw_imgs, key=natural_sort_key)
    
    print(f"Dang xu ly nhan {c}: {len(imgs)} anh")
    
    for i in range(len(imgs) - SEQ_LEN):
        seq = []
        for img_n in imgs[i:i+SEQ_LEN]:
            img_path = os.path.join(p, img_n)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE))
                seq.append(img / 255.0)
        
        if len(seq) == SEQ_LEN:
            X.append(seq)
            y.append(idx)

X, y = np.array(X), np.array(y)
print(f"--> Tong so chuoi du lieu: {len(X)}")

if len(X) == 0:
    print("LOI CUC NANG: Khong nap duoc anh nao! Kiem tra lai folder Capture_Data di m!")
else:
    # --- TIẾN HÀNH TRAIN ---
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("\n--- Bat dau Luyen tap (CPU may ROG)... ---")
    model.fit(X, y, epochs=15, batch_size=4)

    # LƯU FILE MODEL
    model.save('best_model_chinhchu.keras')
    print("\n--- THANH CONG! File 'best_model_chinhchu.keras' da xuat hien ---")