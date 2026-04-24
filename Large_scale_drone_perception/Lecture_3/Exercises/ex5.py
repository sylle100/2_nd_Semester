import matplotlib.pyplot as plt
import numpy as np

def main():
    x = np.arange(-10.0, 10.0, 0.01)
    y = np.sin(x)
    # diff(y) returns an array one element shorter than y
    # match the shape by shifting x accordingly
    df  = np.diff(y, append=0) / np.diff(x , append=1)
    k = 1
    z = x - k * df
    plt.plot(x, y)
    plt.plot(x, z)
    plt.show()
main()