# Exercise 4.1.2
import cv2
import matplotlib.pyplot as plt
import numpy as np

def main():
    x = np.arange(-10.0, 10.0, 0.01)
    y = np.sin(x)
    # diff(y) returns an array one element shorter than y
    # match the shape by shifting x accordingly
    z = x - 0.5 *np.cos(x)
    plt.plot(x, y)
    plt.plot(x, z)
    plt.show()
main()

