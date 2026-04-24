# 4.2.3
import matplotlib.pyplot as plt
import numpy as np
import icecream as ic

def main():
    x = np.linspace(-10.0, 10.0, 1000)  # More points for smoother plot
    y = np.sin(x)
    df = np.diff(y, append=0) / np.diff(x, append=1)
    ddf = np.diff(df, append=0) / np.diff(x, append=1)
    k = 0.9
    z = x - df/(ddf + k)
    plt.plot(x, y, label='sin(x)')
    plt.plot(x, z, label='Inflection Points')
    plt.legend()
    plt.show()
main()

# The function is flat in local min and max
