import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np
import tensorflow as tf
# import keras

# Display
from IPython.display import Image, display
import matplotlib as mpl


def make_grad_cam(model, img_array, pred_index=None):
    # Find last conv layer directly
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    # Create model to get feature maps from last convolution layer and prediction
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )

    # Records operations to compute gradient
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = tf.argmax(preds[0]) # Choose class with highest probability
        class_channel = preds[:, pred_index] # Get output neuron for that class

    grads = tape.gradient(class_channel, last_conv_layer_output)
    

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)) # Average gradients

    # Weight feature maps then normalise
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()

def display_heatmap(img, heatmap, alpha=0.4):
    # Load orginal image
    img = tf.keras.utils.load_img(img)
    img = tf.keras.utils.img_to_array(img)

    heatmap = np.uint8(255 * heatmap) # Rescale heatmap in range of  0-255

    jet = mpl.colormaps["jet"] # Jet colormap to colorize heatmap

    # Use RGB values of the colormap
    jet_colours = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colours[heatmap]

    # Create an image with RGB colourised heatmap
    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)

    # Put the original image and the heatmap together
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.utils.array_to_img(superimposed_img)

    return superimposed_img