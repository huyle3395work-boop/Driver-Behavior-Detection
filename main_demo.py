import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

class SpatialAttention(tf.keras.layers.Layer):
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.conv = tf.keras.layers.Conv2D(1, kernel_size, padding='same', activation='sigmoid')
    def build(self, input_shape):
        c_shape = list(input_shape); c_shape[-1] = 2 
        self.conv.build(tuple(c_shape))
        super().build(input_shape)
    def call(self, inputs):
        avg_p = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_p = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return inputs * self.conv(tf.concat([avg_p, max_p], axis=-1))
    def compute_output_shape(self, input_shape): return input_shape

class TemporalAttention(tf.keras.layers.Layer):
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

custom_objects = {'SpatialAttention': SpatialAttention, 'TemporalAttention': TemporalAttention}
model = tf.keras.models.load_model('best_model_chinhchu.keras', custom_objects=custom_objects, safe_mode=False)

CLASS_NAMES = {0: 'Binh thuong', 1: 'Nghe dien thoai', 2: 'NGU GAT!', 3: 'Uong nuoc'}

cap = cv2.VideoCapture(0)
frames_deque = deque(maxlen=10)
prediction_history = deque(maxlen=5) 

f_idx = 0
cur_lab = "Binh thuong"
cur_col = (0, 255, 0)

while True:
    ret, frame = cap.read()
    if not ret: break
    
    f_idx += 1
    display_frame = frame.copy()
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)) / 255.0
    frames_deque.append(img)
    
    if len(frames_deque) == 10 and f_idx % 2 == 0:
        input_data = np.expand_dims(np.array(frames_deque), axis=0)
        prediction = model.predict(input_data, verbose=0)[0]
        prediction_history.append(prediction)
        avg_prediction = np.mean(prediction_history, axis=0)
        
        idx = np.argmax(avg_prediction)
        conf = avg_prediction[idx]
        
        cur_lab = CLASS_NAMES[idx] if conf > 0.75 else "Binh thuong"
        cur_col = (0, 255, 0) if cur_lab == "Binh thuong" else (0, 0, 255)

    cv2.rectangle(display_frame, (0, 0), (450, 60), (0, 0, 0), -1) 
    cv2.putText(display_frame, cur_lab, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, cur_col, 3)

    cv2.imshow("DMS Final Demo", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()