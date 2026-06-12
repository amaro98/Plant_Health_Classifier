from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io


app = Flask(__name__)

#load model
model = tf.keras.models.load_model('model/plant_health_model.h5')

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis = 0)
    return img

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = preprocess_image(file.read())
    prediction = model.predict(img)[0][0]
    label = "Healthy" if prediction < 0.5 else "Diseased"
    confidence = (1 - prediction) if prediction <0.5 else prediction
    return jsonify({
        'result':label,
        'confidence' : f"{confidence * 100:.1f}"

    })

if __name__ == '__main__':
    app.run(debug=True)