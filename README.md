# Instructions
main.py is the driver function to run different experiments. You can run it with: `python main.py --experiment <experiment_name>`.
By default it runs "test_softmax" 
The experiments are:
1. test_gradients
2. test_momentum
3. test_regularization_l2
4. test_regularization_l1
5. test_activation_sigmoid
6. test_activation_relu
7. test_best (to be ignored)
8. test_softmax

For other hyperparameters can make changes to the respective config files. 

The first time you run main.py, it will automatically download the data to the 'data' directory.
