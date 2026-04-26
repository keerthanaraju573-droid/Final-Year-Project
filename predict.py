from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load models once
mobilenet = load_model("model/crop_model.h5")
resnet = load_model("model/resnet_model.h5")

classes = ['blight', 'common_rust', 'gray_leaf_spot', 'healthy']

def predict_image(img_path, model_type):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    if model_type == "cnn":
        model = mobilenet
    else:
        model = resnet

    pred = model.predict(img)
    return classes[np.argmax(pred)]