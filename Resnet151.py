import numpy as np
from keras.applications import ResNet152
from keras import Model
import cv2

# loading the model
model = ResNet152(weights="imagenet", include_top=True)
# extracting the features from the first convolutional layer
model = Model(inputs=model.input, outputs=model.layers[1].output)


# function to extract the features from the ResNet151 model
def Resnet151(img):
    # resizing image to match the input size of the model
    img = cv2.resize(img, (224, 224))
    # expanding to 4 dimensions
    img = np.expand_dims(img, axis=0)
    # predicting the output
    output = model.predict(img)
    # squeezing the output(removing the extra dimension)
    output = np.squeeze(output)
    # selecting the second channel(which contains the features)
    final_out = output[:, :, 1]
    # resizing the output to match the input size of the model
    final_out = cv2.resize(final_out, (230, 230))
    # returning the final image
    return final_out  # 230,230
