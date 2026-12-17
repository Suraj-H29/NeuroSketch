import numpy as np
import matplotlib.pyplot as plt

image = np.array([
    [255, 0, 0],
    [255, 0, 0],
    [255, 255, 255]
])

print(image)
print(image.shape)

flattened = image.flatten()

print(flattened)
print(flattened.shape)
print(image[0, 0])
print(image[1, 1])
print(image[2, 2])

normalized_image = image / 255.0

print("Normalized image:")
print(normalized_image)

print("Original data type:", image.dtype)
print("Normalized data type:", normalized_image.dtype)

plt.imshow(image, cmap="gray", vmin=0, vmax=255)
plt.title("My First Image")
plt.show()