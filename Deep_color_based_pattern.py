from keras.applications import VGG16
from keras.models import Model
import numpy as np
import matplotlib.pyplot as plt
import cv2

# loading the VGG16 model
model = VGG16(weights='imagenet', include_top=False)
# extracting the output of the first last layer
model = Model(inputs=model.input, outputs=model.layers[1].output)


def Deep_color_based_pattern(img):
    # expanding dims for the image to match the input shape of the model
    img_1 = np.expand_dims(img, axis=0)
    # predicting the output of the model
    output = model.predict(img_1)
    # squeezing the output to remove the extra dimension
    output = np.squeeze(output)
    # selecting the channel 2 as it has the highest correlation with the human visual system
    final_output = output[:, :, 2]
    # resizing the output to match the size of the input image
    final_output = cv2.resize(final_output, (230, 230))
    # returning the final output
    return final_output  # 230x230

# plt.subplot(2, 3, 1)
# plt.title("Original IMAGE")
# plt.imshow(img)
# plt.subplot(2, 3, 2)
# plt.title("Predicted IMAGE - channel 1")
# plt.imshow(output[:, :, 0])
# plt.subplot(2, 3, 3)
# plt.title("Predicted IMAGE - channel 2")
# plt.imshow(output[:, :, 1])
# plt.subplot(2, 3, 4)
# plt.title("Predicted IMAGE - channel 3")
# plt.imshow(output[:, :, 2])
# # plt.subplot(2,3,5)
# # plt.title("Predicted IMAGE - with all channel")
# # plt.imshow(output)
# plt.show()
