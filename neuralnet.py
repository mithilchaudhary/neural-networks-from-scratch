import numpy as np
import util

class Activation():
    """
    The class implements different types of activation functions for
    your neural network layers.

    """

    def __init__(self, activation_type = "sigmoid"):
        """
        Initialize activation type and placeholders here.
        """
        if activation_type not in ["sigmoid", "tanh", "ReLU", "output"]:
            raise NotImplementedError(f"{activation_type} is not implemented.")

        # Type of non-linear activation.
        self.activation_type = activation_type

        # Placeholder for input. This can be used for computing gradients.
        
        self.x = None

    def __call__(self, z):
        """
        This method allows your instances to be callable.
        """
        return self.forward(z)

    def forward(self, z):
        """
        Compute the forward pass.
        """
        if self.activation_type == "sigmoid":
            return self.sigmoid(z)

        elif self.activation_type == "tanh":
            return self.tanh(z)

        elif self.activation_type == "ReLU":
            return self.ReLU(z)

        elif self.activation_type == "output":
            return self.output(z)

    def backward(self, z):
        """
        Compute the backward pass.
        """
        if self.activation_type == "sigmoid":
            return self.grad_sigmoid(z)

        elif self.activation_type == "tanh":
            return self.grad_tanh(z)

        elif self.activation_type == "ReLU":
            return self.grad_ReLU(z)

        elif self.activation_type == "output":
            return self.grad_output(z)


    def sigmoid(self, x):
        """
        TODO: Implement the sigmoid activation here.
        """
        return 1 / (1 + np.exp(-x))

    def tanh(self, x):
        """
        TODO: Implement tanh here.
        """
        return np.tanh(x)

    def ReLU(self, x):
        """
        TODO: Implement ReLU here.
        """
        return np.maximum(0, x)

    def output(self, x):
        """
        TODO: Implement softmax function here.
        Remember to take care of the overflow condition (i.e. how to avoid denominator becoming zero).
        """
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True)) # For numerical statbility
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def grad_sigmoid(self, x):
        """
        TODO: Compute the gradient for sigmoid here.
        """
        sig = self.sigmoid(x)
        return sig * (1 - sig)

    def grad_tanh(self, x):
        """
        TODO: Compute the gradient for tanh here.
        """
        return 1 - self.tanh(x) ** 2
        # return 1 - np.tanh(x) ** 2

    def grad_ReLU(self, x):
        """
        TODO: Compute the gradient for ReLU here.
        """
        grad = np.zeros_like(x)
        grad[x > 0] = 1
        return grad

    def grad_output(self, x):
        """
        Deliberately returning 1 for output layer case since we don't multiply by any activation for final layer's delta. Feel free to use/disregard it
        """
        return 1  #Deliberately returning 1 for output layer case


class Layer():
    """
    This class implements Fully Connected layers for your neural network.
    """

    def __init__(self, in_units, out_units, activation):
        """
        Define the architecture and create placeholders.
        """
        np.random.seed(42)

        # Randomly initialize weights
        self.w = 0.01 * np.random.random((in_units + 1, out_units))
        self.v = np.zeros_like(self.w)
        self.x = None    # Save the input to forward in this
        self.a = None    #output without activation
        self.z = None    # Output After Activation
        self.activation=activation
        self.in_units = in_units
        self.out_units = out_units


        self.dw = 0  # Save the gradient w.r.t w in this. w already includes bias term

    def __call__(self, x):
        """
        Make layer callable.
        """
        return self.forward(x)

    def forward(self, x):
        """
        TODO: Compute the forward pass (activation of the weighted input) through the layer here and return it.
        """
        self.x = util.append_bias(x) 
        self.a = self.x @ self.w
        self.z = self.activation(self.a)
        return self.z
        

       

    def backward(self, deltaCur, learning_rate, momentum_gamma, regularization,regularization_type='L2', gradReqd=True,):
        """
        TODO
        Write the code for backward pass. This takes in gradient from its next layer as input and
        computes gradient for its weights and the delta to pass to its previous layers. gradReqd is used to specify whether to update the weights i.e. whether self.w should
        be updated after calculating self.dw of weighted inputs i.e. g'(a) of that layer. Hence deltaCur (the input parameter) will have to be multiplied with the derivative of the activation function of the weighted
        input of the current layer to actually get the delta for the current layer. Remember, this is just one way of interpreting it and you are free to interpret it any other way.
        Feel free to change the function signature if you think of an alternative way to implement the delta calculation or the backward pass

        When implementing softmax regression part, just focus on implementing the single-layer case first.
        """
        deltaCur = deltaCur * self.activation.backward(self.a)
        
        deltaPrev = (deltaCur @ self.w.T)
        if gradReqd:
            weights = self.w[1:, :]
            if regularization_type == 'L2':
                self.dw = (self.x.T @ deltaCur) + float(regularization)* np.vstack((np.zeros((1, self.out_units)), weights))
            elif regularization_type == 'L1':
                self.dw = (self.x.T @ deltaCur) + float(regularization) * np.vstack((np.zeros((1, self.out_units)), np.sign(weights)))
            self.v = momentum_gamma * self.v + learning_rate * self.dw
            self.w += self.v
        return deltaPrev[:, 1:]



class Neuralnetwork():
    """
    Create a Neural Network specified by the network configuration mentioned in the config yaml file.
    """

    def __init__(self, config):
        """
        Create the Neural Network using config.
        """
        self.layers = []  # Store all layers in this list.
        self.num_layers = len(config['layer_specs']) - 1  # Set num layers here
        self.x = None  # Save the input to forward in this
        self.y = None  # For saving the output vector of the model
        self.targets = None  # For saving the targets
        self.batch_size = config['batch_size']
        self.early_stop = config['early_stop']
        self.learning_rate = config['learning_rate']
        self.momentum_gamma = config['momentum_gamma']
        self.L2_penalty = config['L2_penalty']
        self.L1_penalty = config['L1_penalty']
        self.momentum = config['momentum']
        self.regularization_type = config['regularization_type']

        # Add layers specified by layer_specs.
        for i in range(self.num_layers):
            if i < self.num_layers - 1:
                self.layers.append(Layer(config['layer_specs'][i], config['layer_specs'][i+1], Activation(config['activation'])))
            elif i  == self.num_layers - 1:
                self.layers.append(Layer(config['layer_specs'][i], config['layer_specs'][i + 1], Activation("output")))

    def __call__(self, x, targets=None):
        """
        Make NeuralNetwork callable.
        """
        return self.forward(x, targets)

    def forward(self, x, targets=None):
        
        """
        TODO
        Compute forward pass through all the layers in the network and return the loss.
        If targets are provided, return loss and accuracy/number of correct predictions as well.
        
        Args:
            x: Input data.
       
        
        Returns:
            If targets are provided, returns accuracy and loss.
            If targets are not provided, returns the computed output.
        """
        self.targets = targets
        for i in range(self.num_layers):
            x = self.layers[i].forward(x)
        
        self.y = x
        loss = self.loss(self.y, targets)
        acc = util.calculateCorrect(self.y, targets)

        # print(np.sum(np.argmax(self.y,axis=1) == np.argmax(targets,axis=1)))


        return loss, acc
    

    def loss(self, logits, targets):

        '''
        TODO
        Compute the categorical cross-entropy loss and return it.
        
        Args:
            logits: The predicted logits or probabilities.
            targets: The true target labels.
        
        Returns:
            The categorical cross-entropy loss.
        '''
        cross_entropy_loss = -np.sum(targets * np.log(logits + 1e-8)) / (len(targets)*targets.shape[1])
        if self.regularization_type == 'L2':
            l2_loss = 0
            for layer in self.layers:
                l2_loss += np.sum(layer.w[1:, :] ** 2)
            cross_entropy_loss += (float(self.L2_penalty)/2) * l2_loss/(len(targets)*targets.shape[1])
        elif self.regularization_type == 'L1':
            l1_loss = 0
            for layer in self.layers:
                l1_loss += np.sum(np.abs(layer.w[1:, :]))
            cross_entropy_loss += float(self.L1_penalty)/(len(targets)*targets.shape[1]) * l1_loss
        return cross_entropy_loss
    

    def backward(self, gradReqd=True):

        '''
        TODO
        Implement backpropagation here by calling the backward method of Layers class.
        
        Args:
            gradReqd: A boolean flag indicating whether to update the weights.
        '''
        
        delta = (self.targets - self.y)/(len(self.targets)*self.targets.shape[1])
        for layer in reversed(self.layers):
            if self.regularization_type=='L2':
                regularization = self.L2_penalty
            elif self.regularization_type=='L1':
                regularization = self.L1_penalty
            else:
                regularization = 0
            delta = layer.backward(delta, self.learning_rate, self.momentum_gamma,regularization, self.regularization_type, gradReqd)