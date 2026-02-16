import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from gradcam import make_grad_cam, display_heatmap
import matplotlib.pyplot as plt



st.title("Pneumonia Detection Model")

file = st.file_uploader("Upload an X-ray image", type=["jpg", "jpeg", "png"], help="Upload a chest X-ray image to get a prediction on whether it indicates pneumonia or not.")

if not file:
    st.info("Please upload an X-ray image to get a prediction.")
else:

    st.image(file, caption="Uploaded X-ray Image", use_column_width=True)

    image = Image.open(file).resize((224, 224)).convert('RGB')
    # image_array = (np.array(image) / 255.0).reshape(1, 224, 224, 3)
    image_array = np.array(image).astype("float32") 
    image_array = preprocess_input(image_array)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = tf.convert_to_tensor(image_array, dtype=tf.float32)


    model = tf.keras.models.load_model("pneumonia_model.keras", compile=False)
    # for layer in model.layers:
    #     print(layer.name)

    model.summary()

    prediction = model.predict(image_array)[0][0]

    heatmap = make_grad_cam(model, image_array)
    # fig, ax = plt.subplots()
    # ax.imshow(heatmap, cmap="jet")
    # ax.axis("off")

    # st.pyplot(fig)


    displayHeatmap = display_heatmap(file, heatmap)
    figheat, axheat = plt.subplots()
    axheat.imshow(displayHeatmap, cmap="jet")
    axheat.axis("off")
    st.pyplot(figheat)

    if prediction >= 0.90:
        predClass = "Pneumonia"
        st.error(predClass)
    else:
        predClass = "Normal"
        st.success(predClass)

    print(prediction)
    print(predClass)
    st.write(f'Prediction: {prediction:.2f} of {predClass}')