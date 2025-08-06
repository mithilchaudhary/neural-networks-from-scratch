import copy
from neuralnet import *
import numpy as np

def train(model, x_train, y_train, x_valid, y_valid, config):
    """
    TODO: Train your model here.
    Implements mini-batch SGD to train the model.
    Implements Early Stopping.
    Uses config to set parameters for training like learning rate, momentum, etc.

    args:
        model - an object of the NeuralNetwork class
        x_train - the train set examples
        y_train - the train set targets/labels
        x_valid - the validation set examples
        y_valid - the validation set targets/labels

    returns:
        the trained model
    """
    best_loss = float('inf')
    stopped_epoch = None
    best_model = None
    stop_limit = config['early_stop_epoch']
    stop_counter = 0
    n_samples = len(x_train)
    n_batches = int(np.ceil(n_samples / model.batch_size))
    trainEpochLosses = []
    trainEpochAccuracies = []
    valEpochLosses = []
    valEpochAccuracies = []
    for epoch in range(config['epochs']):

        epoch_loss = 0
        epoch_accuracy = 0


        for minibatch in util.generate_minibatches((x_train, y_train), model.batch_size):
            x_batch, y_batch = minibatch
            batch_loss, batch_accuracy = model.forward(x_batch, y_batch)
            
            model.backward(gradReqd=True)

            epoch_loss += batch_loss 
            epoch_accuracy += batch_accuracy 

        epoch_loss /= n_batches
        epoch_accuracy /= n_batches
        
        val_loss, val_accuracy = model.forward(x_valid, y_valid)
        trainEpochLosses.append(epoch_loss)
        trainEpochAccuracies.append(epoch_accuracy)
        valEpochLosses.append(val_loss)
        valEpochAccuracies.append(val_accuracy)
        print(f"Epoch {epoch + 1}")
        print(f"Training - Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}")
        print(f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")
        print("-" * 50)

        # Early stopping
        if config['early_stop']==True: 
            if val_loss < best_loss:
                stopped_epoch = epoch
                best_loss = val_loss
                best_model = copy.deepcopy(model)
                stop_counter = 0
            else:
                stop_counter += 1

            if stop_counter >= stop_limit:
                print("Early stopping triggered!")
                break
        else:
            best_model = copy.deepcopy(model)
    util.plots(trainEpochLosses, trainEpochAccuracies, valEpochLosses, valEpochAccuracies, stopped_epoch)
    return best_model

def modelTest(model, X_test, y_test):
    """
    TODO
    Calculates and returns the accuracy & loss on the test set.

    args:
        model - the trained model, an object of the NeuralNetwork class
        X_test - the test set examples
        y_test - the test set targets/labels

    returns:
        test accuracy
        test loss
    """
    
    test_loss, test_accuracy = model.forward(X_test, y_test)
    return test_loss, test_accuracy