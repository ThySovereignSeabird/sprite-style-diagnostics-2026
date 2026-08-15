"""Visualization utils."""
import numpy as np
import matplotlib.pyplot as plt


def print_image(img):
    """
    Print a small srgb image array in the terminal using ANSI color codes.
    """
    img_arr = np.asarray(img)

    plt.figure(figsize=(3, 3))
    plt.imshow(img_arr, cmap="gray")
    plt.axis("off")
    plt.show()
