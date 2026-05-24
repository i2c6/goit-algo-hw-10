import numpy as np
import scipy.integrate as spi

def f(x):
    return x ** 2

def monte_carlo_integral(func, a, b, num_points=10^5):
    y_max = func(b) # max of f(x)=x^2 on [0, b] is f(b)
    x_rand = np.random.uniform(a, b, num_points)
    y_rand = np.random.uniform(0, y_max, num_points)

    points_under_curve = np.sum(y_rand <= func(x_rand))
    box_area = (b - a) * y_max

    return (points_under_curve / num_points) * box_area

if __name__ == "__main__":
    a, b = 0, 2

    mc_result = monte_carlo_integral(f, a, b)
    quad_result, error = spi.quad(f, a, b)

    print(f"Monte-Carlo Integral: {mc_result}")
    print(f"SciPy Quad Integral: {quad_result}")
    print(f"Error: {quad_result - mc_result}")
