import os
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# 1. Load model của bạn
model = load_model('model.h5')

# Cấu hình kích thước 
img_width, img_height = 128, 128
def predict_image(img_path):
    # 2. Tiền xử lý ảnh
    img = image.load_img(img_path, target_size=(img_width, img_height))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Thêm dimension cho batch size
    img_array /= 255.0  # Normalize nếu lúc train bạn có làm bước này

    # 3. Dự đoán
    prediction = model.predict(img_array)
    
    # Giả sử: 0 là Mèo (Cat), 1 là Chó (Dog)
    if prediction[0][0] > 0.5:
        return "Dog", float(prediction[0][0])
    else:
        return "Cat", float(1 - prediction[0][0])

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            filepath = os.path.join('uploads', file.filename)
            file.save(filepath)
            
            label, confidence = predict_image(filepath)
            
            # Trả về các biến để HTML hiển thị
            return render_template('index.html', 
                                   label=label, 
                                   confidence=round(confidence * 100, 2),
                                   filename=file.filename)

    return render_template('index.html')



@app.route('/uploads/<filename>')
def send_file(filename):
    return send_from_directory('uploads', filename)

if __name__ == '__main__':
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=True)