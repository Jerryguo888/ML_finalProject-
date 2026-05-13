from keras.applications import VGG16 # VGG16模型是由牛津大學的Visual Geometry Group開發的一個深度卷積神經網絡模型，主要用於圖像分類任務。它在ImageNet數據集上進行了訓練，能夠識別1000個不同的物體類別。VGG16模型由16層組成，包括卷積層、池化層和全連接層，具有較深的結構，使其在圖像識別任務中表現出色。

model = VGG16(weights="imagenet") # 加載預訓練的VGG16模型，並使用在ImageNet數據集上訓練好的權重。這樣可以利用模型已經學習到的特徵來進行圖像分類任務，而不需要從頭開始訓練模型。
model.summary() # 顯示模型的摘要資訊，包括每一層的名稱、輸出形狀和參數數量。這有助於了解模型的結構和參數分佈，並且可以用來檢查模型是否正確構建。

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import keras.utils as image_utils

def show_image(image_path):
    if "http" in image_path:
        image_path = image_utils.get_file(origin=image_path)
    image = mpimg.imread(image_path)
    print(image.shape)
    plt.imshow(image)

show_image("happy_dog.jpg")
show_image(
    "https://cdn.britannica.com/02/152302-050-1A984FCB/African-savanna-elephant.jpg"
)

from keras.applications.vgg16 import preprocess_input

def load_and_process_image(image_path):
    if "http" in image_path:
        image_path = image_utils.get_file(origin=image_path)
    print("Original image shape: ", mpimg.imread(image_path).shape)
    image_s = image_utils.load_img(image_path, target_size=(224, 224))
    image_s_array = image_utils.img_to_array(image_s)
    print("image_s_array shape: ", image_s_array.shape)
    # single picture, so expand_dims
    image_s_array_reshape = image_s_array.reshape(1, 224, 224, 3)
    # ImageNet preprocessing
    image_forVGG16 = preprocess_input(image_s_array_reshape)
    print("image_forVGG16 shape: ", image_forVGG16.shape)
    return image_forVGG16


processed_image = load_and_process_image("happy_dog.jpg")
processed_image2  = load_and_process_image(
    "https://cdn.britannica.com/02/152302-050-1A984FCB/African-savanna-elephant.jpg"
)

from keras.applications.vgg16 import decode_predictions


def readable_prediction(image_path):
    # Show image
    show_image(image_path)
    # Load and pre-process image
    image = load_and_process_image(image_path)
    # Make predictions
    predictions = model.predict(image)
    # Print predictions in readable form
    print("Predicted: ", decode_predictions(predictions, top=3))

readable_prediction("happy_dog.jpg")
readable_prediction("brown_bear.jpg")
readable_prediction("sleep_cat.png")

url = "https://cdn.britannica.com/02/152302-050-1A984FCB/African-savanna-elephant.jpg"
readable_prediction(url)

import numpy as np

def pet_gate(image_path):
    show_image(image_path)
    image = load_and_process_image(image_path)
    predictions = model.predict(image)
    top1prediction = np.argmax(predictions)
    print("Predicted: ", decode_predictions(predictions, top=1))
    print("Top 1 prediction: ", top1prediction)
    if 151 <= top1prediction <= 268:
        print("Dog. Come in!")
    elif 281 <= top1prediction <= 285:
        print("Cat. Come in!")
    else:
        print("Go away!")

pet_gate("happy_dog.jpg")
pet_gate("sleep_cat.png")
pet_gate("brown_bear.jpg")
pet_gate(url)