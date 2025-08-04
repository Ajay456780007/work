from keras.applications import ResNet101
from keras.models import Model
import matplotlib.pyplot as plt
import cv2
from Sub_Functions.Strctural_pattern import StructuralPattern
import numpy as np

# loading the ResNet101 model
model = ResNet101(weights='imagenet', include_top=True)
# creating a new model with only the last layer of the ResNet101 model
model = Model(inputs=model.input, outputs=model.layers[1].output)


def Deep_Structural_Pattern(img):
    # resize the image to 224x224
    img = cv2.resize(img, (224, 224))
    # predicting the output of the last layer of the ResNet101 model
    input1 = np.expand_dims(img, axis=0)
    # output image
    output = model.predict(input1)
    # squeezing to remove the batch size from the image
    output = np.squeeze(output)
    # creating instance of StructuralPattern class
    SP = StructuralPattern(output)
    # getting the structural pattern
    final_out = SP.get_structural_pattern()
    # returning the final output
    return final_out  # output shape 230,230
