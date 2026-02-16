import tensorflow as tf

# Get pre-trained model for transfer learning
baseModel = tf.keras.applications.EfficientNetB0(
    weights='imagenet', 
    include_top=False,
    input_shape=(224,224,3)
)
baseModel.trainable = False

for layer in baseModel.layers:
    print(layer.name)