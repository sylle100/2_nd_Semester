# 4.2.1
import matplotlib.pyplot as plt
import numpy as np

def main():
    x = np.linspace(-10.0, 10.0,1000)  # More points for smoother plot
    y = np.sin(x)
    df = np.diff(y, append=0) / np.diff(x, append=1)
    ddf = np.diff(df, append=0) / np.diff(x, append=1)
    z = x - df/ddf
    plt.plot(x, y, label='sin(x)')
    plt.plot(x, z, label='Inflection Points')
    plt.legend()
    plt.show()
main()

# The function is flat

# 4.2.2
#  The function is also flat
