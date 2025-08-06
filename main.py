import gradient
from constants import *
from train import *
from gradient import *
import argparse
import util 

# TODO
def main(args):


    # Create different config files for different experiments
    configFile = None  # Will contain the name of the config file to be loaded
    if (args.experiment == 'test_softmax'):  # Rubric #4: Softmax Regression
        configFile = "config_4.yaml"
    elif (args.experiment == 'test_gradients'):  # Rubric #5: Numerical Approximation of Gradients
        configFile = "config_5.yaml"
    elif (args.experiment == 'test_momentum'):  # Rubric #6: Momentum Experiments
        configFile = "config_6.yaml"
    elif (args.experiment == 'test_regularization_l2'):  # Rubric #7: Regularization Experiments
        configFile = "config_7.yaml"
    elif (args.experiment == 'test_regularization_l1'):  # Rubric #7: Regularization Experiments
        configFile = "config_8.yaml"  
    elif (args.experiment == 'test_activation_sigmoid'):  # Rubric #8: Activation Experiments
        configFile = "config_9.yaml"  # Create a config file and change None to the config file name
    elif (args.experiment == 'test_activation_relu'):
        configFile = "config_10.yaml"
    elif (args.experiment == 'test_best'):
        configFile = "config_11.yaml"

    # Load the data
    x_train, y_train, x_valid, y_valid, x_test, y_test = util.load_data(path=datasetDir)
    # Load the configuration from the corresponding yaml file. Specify the file path and name
    config = util.load_config(configYamlPath + configFile)
    # Initialize the neural network model
    model = Neuralnetwork(config)
    # Train the model
    if (args.experiment == 'test_gradients'):
        checkGradient(x_train, y_train, config)
    best_model=train(model, x_train, y_train, x_valid, y_valid, config)
    test_loss, test_accuracy=modelTest(best_model,x_test, y_test)
    print("-" * 50)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    print("-" * 50)


if __name__ == "__main__":

    #Parse the input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default='test_softmax', help='Specify the experiment that you want to run')
    args = parser.parse_args()
    main(args)