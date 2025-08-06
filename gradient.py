import numpy as np
from neuralnet import Neuralnetwork

def check_grad(model, x_train, y_train, epsilon=1e-2):

    """
    TODO
    Checks if gradients computed numerically are within O(epsilon**2)

    Args:
        model: The neural network model to check gradients for.
        x_train: Small subset of the original train dataset.
        y_train: Corresponding target labels of x_train.
        epsilon: Small constant for numerical approximation.

    Prints gradient difference of values calculated via numerical approximation and backprop implementation.
    """
    'one output bias weight, one hidden bias weight, and two hidden to output weights and two input to hidden weights'
    weights_to_check = [(0, 0), (1, 0), (2, 0)]
    num_grads = []
    backprop_grads = []

    for layer_idx in range(2):
        for (i, j) in weights_to_check:
            x_sample = x_train[np.random.randint(x_train.shape[0])].reshape(1, -1)
            y_sample = y_train[np.random.randint(y_train.shape[0])].reshape(1, -1)
            weight = model.layers[layer_idx].w[i][j]
            model.layers[layer_idx].w[i][j] = weight + epsilon
            loss1, _ = model.forward(x_sample, y_sample)
            model.layers[layer_idx].w[i][j] = weight - epsilon
            loss2, _ = model.forward(x_sample, y_sample)
            num_grad = (loss1 - loss2) / (2 * epsilon)
            model.layers[layer_idx].w[i][j] = weight
            model.forward(x_sample, y_sample)
            model.backward(gradReqd=True)
            backprop_grad = -model.layers[layer_idx].dw[i][j]
            num_grads.append(num_grad)
            backprop_grads.append(backprop_grad)
            grad_diff = num_grad - backprop_grad
            print(f"Layer {layer_idx}, Weight ({i},{j})")
            print("Numerical Gradient: ", num_grad)
            print("Backprop Gradient: ", backprop_grad)
            print("Gradient Difference: ", abs(grad_diff))
            print("Within epsilon^2: ", abs(grad_diff) < epsilon**2)

    return num_grads, backprop_grads
    #raise NotImplementedError("check_grad not implemented in gradient.py")



def checkGradient(x_train, y_train, config):
    model = Neuralnetwork(config)
    numerical_gradient, backprop_gradient = check_grad(model, x_train, y_train)
    #raise NotImplementedError("checkGradient not implemented in gradient.py")
