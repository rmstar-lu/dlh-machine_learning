#!/usr/bin/env python3
"""
A function that builds a modified version of the LeNet-5 architecture
using keras:

X is a K.Input of shape (m, 28, 28, 1) containing the input images for
the network
    m is the number of images

The model should consist of the following layers in order:
    Convolutional layer with 6 kernels of shape 5x5 with same padding
    Max pooling layer with kernels of shape 2x2 with 2x2 strides
    Convolutional layer with 16 kernels of shape 5x5 with valid padding
    Max pooling layer with kernels of shape 2x2 with 2x2 strides
    Fully connected layer with 120 nodes
    Fully connected layer with 84 nodes
    Fully connected softmax output layer with 10 nodes

All layers requiring initialization should initialize their kernels with
the he_normal initialization method
The seed for the he_normal initializer should be set to zero for each layer
to ensure reproducibility.
All hidden layers requiring activation should use the relu activation function

Returns: a K.Model compiled to use Adam optimization
         (with default hyperparameters) and accuracy metrics
"""
from tensorflow import keras as K


def lenet5(X):
    """ Build a modified version of the LeNet-5 architecture """
    he_normal0 = K.initializers.HeNormal(seed=0)
    m = K.Sequential()
    m.add(X)
    for conv_filters, padding in ((6, "same"), (16, "valid")):
        m.add(K.layers.Conv2D(
            filters=conv_filters,
            kernel_size=(5, 5),
            padding=padding,
            data_format="channels_last",
            activation="relu",
            kernel_initializer=he_normal0,
        ))
        m.add(K.layers.MaxPooling2D(
            pool_size=(2, 2),
            strides=(2, 2),
            data_format="channels_last",
        ))
    m.add(K.layers.Flatten(
        data_format="channels_last",
    ))
    for fc_nodes, activation in (
        (120, "relu"),
        (84, "relu"),
        (10, "softmax")
    ):
        m.add(K.layers.Dense(
            fc_nodes,
            activation=activation,
            kernel_initializer=he_normal0,
        ))
    m.compile(
        optimizer=K.optimizers.Adam(),
        loss=K.losses.CategoricalCrossentropy(),
        metrics=["accuracy"]
    )
    return m
