from flask import Flask, render_template, request
import os
import tensorflow as tf
from PIL import Image
import numpy as np
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input, decode_predictions
#from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import ResNet152V2
from tensorflow.keras.layers import Input, Dense, GRU, Embedding, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image as keras_image

import re
from bs4 import BeautifulSoup
import tensorflow_hub as hub
import tensorflow_text as text

app = Flask(__name__)
image_shape = (256, 256, 3)
embedding_dim = 768
units = 512
class_values = ["Appropriate", "Inappropriate (Hateful Meme)"]
def build_cnn_encoder():
    image_model = ResNet152V2(include_top=False, weights='imagenet', input_shape=image_shape)
    image_model.trainable = False
    inputs = Input(shape=image_shape)
    features = image_model(inputs, training=False)
    outputs = tf.keras.layers.GlobalAveragePooling2D()(features)
    return Model(inputs, outputs)
# Load pre-trained models
#violence_model = load_model(r"models\violence_classifier.h5")
#weapon_model = load_model(r"models\weapon_classifier.h5")
weapon_model = InceptionV3(weights='imagenet')
model = tf.keras.Model(inputs=weapon_model.input, outputs=weapon_model.output)
#hate_model = load_model(r"models\cnn_encoder_model.h5")

# Create the static directory if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')

def allowed_file(filename):
    """Check if uploaded file is an allowed image format"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg','txt'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size):
    """Preprocess image for model prediction"""
    img = Image.open(image_path).convert("RGB").resize(target_size)  # Ensure RGB and resize
    img = np.array(img) / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img


def decontracted(phrase):
    phrase = re.sub(r"won't", "will not", phrase)
    phrase = re.sub(r"can\'t", "cannot", phrase)
    phrase = re.sub(r"n't", " not", phrase)
    phrase = re.sub(r"'re", " are", phrase)
    phrase = re.sub(r"'s", " is", phrase)
    phrase = re.sub(r"'d", " would", phrase)
    phrase = re.sub(r"'ll", " will", phrase)
    phrase = re.sub(r"'t", " not", phrase)
    phrase = re.sub(r"'ve", " have", phrase)
    phrase = re.sub(r"'m", " am", phrase)
    return phrase

def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = decontracted(text)
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text)
    return text.lower().strip()


class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.W1 = Dense(units)
        self.W2 = Dense(units)
        self.V = Dense(1)

    def call(self, features, hidden):
        hidden_with_time_axis = tf.expand_dims(hidden, 1)
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_with_time_axis))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights


class RNN_Decoder(tf.keras.Model):
    def __init__(self, embedding_dim, units, vocab_size):
        super().__init__()
        self.units = units
        self.embedding = Embedding(vocab_size, embedding_dim)
        self.gru = GRU(self.units, return_sequences=True, return_state=True, recurrent_initializer='glorot_uniform')
        self.fc = Dense(len(class_values))
        self.attention = BahdanauAttention(self.units)

    def call(self, inputs, features, hidden):
        context_vector, _ = self.attention(features, hidden)
        embedded_input = self.embedding(inputs)
        gru_input = tf.concat([tf.expand_dims(context_vector, 1), embedded_input], axis=-1)
        output, state = self.gru(gru_input)
        output = self.fc(output)
        return output, state
    
def load_bert_model():
    #options = tf.saved_model.LoadOptions(experimental_io_device='/job:localhost')
    preprocess = hub.KerasLayer("https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3")
    encoder = hub.KerasLayer("https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-10_H-768_A-12/1")
    return preprocess, encoder

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")
@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/weapon", methods=["GET", "POST"])
def detect_weapon():
    if request.method == "POST":
        if 'image' not in request.files:
            return "No file part"

        file = request.files["image"]

        if file.filename == '':
            return "No selected file"

        if file and allowed_file(file.filename):
            image_path = os.path.join("static", file.filename)
            file.save(image_path)

            # Preprocess image for weapon detection
            img = Image.open(image_path)
            img = img.resize((299, 299))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            # Make predictions
            predictions = model.predict(img_array)
            decoded_predictions = decode_predictions(predictions, top=5)[0]

            # Check for weapons
            weapons_keywords = ['gun', 'weapon', 'rifle', 'pistol', 'shotgun']
            for _, label, score in decoded_predictions:
                if any(keyword in label.lower() for keyword in weapons_keywords):
                    result_text = f"Inappropriate ({label})"
                    break
            else:
                result_text = "Appropriate"

            return render_template("result.html", result=result_text, image=image_path)
    return render_template("weapon.html")

@app.route("/hate", methods=["GET", "POST"])
def detect_hate():
    if request.method == "POST":
        image_file = request.files.get("image")
        text_file = request.files.get("textfile")

        if image_file and allowed_file(image_file.filename):
            image_path = os.path.join("static", image_file.filename)
            image_file.save(image_path)

            # Preprocess image for hatred meme detection
            img = preprocess_image(image_path, (256, 256))  # Hate model expects 256x256
            hate_model = build_cnn_encoder()
            result = hate_model.predict(img)[0][0]  # Access prediction result

            # Interpret result
            img_result_text = "Hatred meme detected" if result > 0.5 else "No hatred meme detected"
        else:
            img_result_text = "No image uploaded or invalid file type"

        if text_file and allowed_file(text_file.filename):
            text_path = os.path.join("static", text_file.filename)
            text_file.save(text_path)

            # Process text file for hate content detection
            with open(text_path, 'r') as file:
                raw_text = file.read()
            cleaned_text = clean_text(raw_text)
            preprocess, encoder = load_bert_model()
            tokenized_text = preprocess([cleaned_text])
            text_features = encoder(tokenized_text)['pooled_output']
            img = keras_image.load_img(image_path, target_size=image_shape[:2])
            img_array = keras_image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = tf.keras.applications.resnet_v2.preprocess_input(img_array)
            image_features = hate_model(img_array)

            # Build and use the RNN decoder
            decoder = RNN_Decoder(embedding_dim, units, vocab_size=5000)
            hidden_state = tf.zeros((1, units))
            output, _ = decoder(tf.constant([[0]]), image_features, hidden_state)

            prediction = tf.nn.softmax(output, axis=-1)
            predicted_class = class_values[tf.argmax(prediction[0, -1]).numpy()]
            text_result_text=(f"{predicted_class}")
            #print(text_result_text)
        else:
            text_result_text= "no text file uploaded"   

        return render_template("result1.html", result1=img_result_text, result2=text_result_text,  image=image_path)
    return render_template("hate.html")

if __name__ == "__main__":
    app.run(debug=True)
