import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, Input, regularizers
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils import class_weight
from sklearn.metrics import confusion_matrix, classification_report


# Get images from directory
trainDirectory = 'Dataset/chest_xray/train'
valDirectory = 'Dataset/chest_xray/val'
testDirectory = 'Dataset/chest_xray/test'

# Initialise the image generator
imageGenTrain = ImageDataGenerator(
    rotation_range=20,
    # rescale=1./255,
    zoom_range=0.2,
    horizontal_flip=True,
    preprocessing_function=preprocess_input
)

# Preprocess the images
imageGenVal = ImageDataGenerator(
    # rescale=1./255
    preprocessing_function=preprocess_input
)

trainGen = imageGenTrain.flow_from_directory(
    trainDirectory,
    target_size=(224, 224),
    color_mode='rgb',
    batch_size=32,
    class_mode='binary'
)

valGen = imageGenVal.flow_from_directory(
    valDirectory,
    target_size=(224, 224),
    color_mode='rgb',
    batch_size=32,
    class_mode='binary'
)

testGen = imageGenVal.flow_from_directory(
    testDirectory,
    target_size=(224, 224),
    color_mode='rgb',
    batch_size=32,
    class_mode='binary'
)

# Verify the data to see if it looks correct
# Trainimages, Trainlabels = next(trainGen)
# class_names = ['NORMAL', 'PNEUMONIA']
# plt.figure(figsize=(10,10))
# for i in range(25):
#     plt.subplot(5,5,i+1)
#     plt.xticks([])
#     plt.yticks([])
#     plt.grid(False)
#     plt.imshow(Trainimages[i])
#     # The labels happen to be arrays, 
#     # need the extra index
#     plt.xlabel(class_names[int(Trainlabels[i])]) 
# plt.show()

# Get pre-trained model for transfer learning
inputs = Input(shape=(224, 224, 3))
baseModel = tf.keras.applications.EfficientNetB0(
    weights='imagenet', 
    include_top=False,
    input_tensor=inputs
)
baseModel.trainable = False

# model = models.Sequential([
#     Input(shape=(224, 224, 3)),
    
#     layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu'),
#     layers.MaxPooling2D(2,2),
#     layers.Conv2D(filters=64, kernel_size=(3,3), activation='relu'),
#     layers.MaxPooling2D(2,2),

#     layers.Conv2D(filters=128, kernel_size=(3,3), activation='relu'),
#     layers.MaxPooling2D(2,2),

#     layers.Flatten(),
#     layers.GlobalAveragePooling2D(),
#     layers.BatchNormalization(),
#     layers.Dense(128, activation="relu", kernel_regularizer = regularizers.L1L2(l1=0.01, l2=0.01)),
#     layers.Dropout(0.4),
#     layers.Dense(1, activation="sigmoid")
# ])

# Build model on top of the pre-trained model
# model = models.Sequential([
#     Input(shape=(224, 224, 3)),
#     baseModel,

#     layers.GlobalAveragePooling2D(),
#     layers.BatchNormalization(),
#     layers.Dense(128, activation="relu"),
#     layers.Dropout(0.3),
#     layers.Dense(1, activation="sigmoid")
# ])


# x = baseModel(inputs, training=False)
x = baseModel.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)


# inputs = Input(shape=(224, 224, 3))
# x = layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu')(inputs)
# x = layers.BatchNormalization()(x)
# x = layers.MaxPooling2D(2,2)(x)

# x = layers.Conv2D(filters=64, kernel_size=(3,3), activation='relu')(x)
# x = layers.BatchNormalization()(x)
# x = layers.MaxPooling2D(2,2)(x)

# x = layers.Conv2D(filters=128, kernel_size=(3,3), activation='relu', name="last_conv")(x)
# x = layers.BatchNormalization()(x)
# x = layers.MaxPooling2D(2,2)(x)

# x = layers.Conv2D(filters=256, kernel_size=(3,3), activation='relu')(x)
# x = layers.BatchNormalization()(x)
# x = layers.MaxPooling2D(2,2)(x)

# x = layers.GlobalAveragePooling2D()(x)
# x = layers.BatchNormalization()(x)
# x = layers.Dense(128, activation="relu")(x)
# x = layers.Dropout(0.3)(x)
# outputs = layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(inputs, outputs)


# Class Weight Calculation
weights = class_weight.compute_class_weight('balanced', classes=np.unique(trainGen.classes), y=trainGen.classes)
class_weights = dict(enumerate(weights))

# Set learning rate and compile  the model
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Early stopping for stopping the model when the model stops improving
earlyStop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=7, # Number of epochs with no improvement before training stops
    restore_best_weights=True # Ensure best weights are found
)

# Train model
trainModel = model.fit(trainGen, validation_data=valGen, epochs=30, callbacks=[earlyStop], class_weight=class_weights)

# Save model
model.save("pneumonia_model.keras")

loss,acc = model.evaluate(testGen,verbose=False)
print(f"Validation Loss: {loss:.2f}")
print(f"Validation Accuracy: {acc:.2f}")

testGen.reset()
pred_probs = model.predict(testGen)
preds = (pred_probs > 0.5).astype(int)

print(confusion_matrix(testGen.classes, preds))
print(classification_report(testGen.classes, preds))

plt.figure(figsize= (20,5))
plt.subplot(1,2,2)
plt.plot(trainModel.history["loss"],color= "b",label="Training Loss")
plt.plot(trainModel.history["val_loss"],color="r",label="Validation Loss")
plt.legend(loc= "upper right")
plt.xlabel("Epoch",fontsize=16)
plt.ylabel("Loss",fontsize = 16)
plt.ylim([0,max(plt.ylim())])
plt.title("Training and Test Loss Graph",fontsize= 16)
plt.show()
