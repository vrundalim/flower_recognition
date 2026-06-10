from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import pickle as pk
import os

app = Flask(__name__)

# Load Model
model = load_model('flower.h5')
class_names = pk.load(open("class_names.pkl",'rb'))

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    print(filepath)
    file.save(filepath)

    # Image Preprocessing
    img = image.load_img(filepath, target_size=(299,299))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0

    # Prediction
    prediction = model.predict(img)

    predicted_class = np.argmax(prediction)

    result = class_names[predicted_class]

    return render_template(
        'index.html',
        prediction=result,
        uploaded_image=filepath
    )


