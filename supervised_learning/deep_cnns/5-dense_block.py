#!/usr/bin/env python3
"""
A function that builds a dense block as described in
[Densely Connected Convolutional Networks (Huang et al., 2018)]
(:https://arxiv.org/pdf/1608.06993) using keras:

X is the output from the previous layer
nb_filters is an integer representing the number of filters in X
growth_rate is the growth rate for the dense block
layers is the number of layers in the dense block

You should use the bottleneck layers used for DenseNet-B
All weights should use he normal initialization
The seed for the he_normal initializer should be set to zero
All convolutions should be preceded by Batch Normalization and a
rectified linear activation (ReLU), respectively

Returns: The concatenated output of each layer within the Dense Block
and the number of filters within the concatenated outputs, respectively
"""
from tensorflow import keras as K


def dense_block(X, nb_filters, growth_rate, layers):
    """ Build a dense block """

    he_normal0 = K.initializers.HeNormal(seed=0)
    Y = preceding = X
    for layer in range(layers):
        Y = K.layers.BatchNormalization()(Y)
        Y = K.layers.Activation("relu")(Y)
        Y = K.layers.Conv2D(
            4 * growth_rate,
            kernel_size=(1, 1),
            strides=1,
            kernel_initializer=he_normal0,
        )(Y)
        Y = K.layers.BatchNormalization()(Y)
        Y = K.layers.Activation("relu")(Y)
        Y = K.layers.Conv2D(
            growth_rate,
            kernel_size=(3, 3),
            strides=1,
            padding="same",
            kernel_initializer=he_normal0,
        )(Y)
        Y = preceding = K.layers.Concatenate(axis=-1)([preceding, Y])
    return Y, nb_filters + growth_rate * layers
