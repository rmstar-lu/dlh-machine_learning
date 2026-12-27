#!/usr/bin/env python3
"""
A function that builds a transition layer as described in
[Densely Connected Convolutional Networks (Huang et al., 2018)]
(:https://arxiv.org/pdf/1608.06993) using keras:

X is the output from the previous layer
nb_filters is an integer representing the number of filters in X
compression is the compression factor for the transition layer

Your code should implement compression as used in DenseNet-C
All weights should use he normal initialization
The seed for the he_normal initializer should be set to zero
All convolutions should be preceded by Batch Normalization and a
rectified linear activation (ReLU), respectively

Returns: The output of the transition layer and the number of
filters within the output, respectively
"""
from tensorflow import keras as K


def transition_layer(X, nb_filters, compression):
    """ Build a transition layer """

    he_normal0 = K.initializers.HeNormal(seed=0)
    Y = X
    Y = K.layers.BatchNormalization()(Y)
    Y = K.layers.Activation("relu")(Y)
    # reduce number(!) of feature maps by compression factor
    nb_filters = int(nb_filters * compression)
    Y = K.layers.Conv2D(
        nb_filters,
        kernel_size=(1, 1),
        strides=1,
        kernel_initializer=he_normal0,
    )(Y)
    # reduce size(!) of feature maps by half
    Y = K.layers.AveragePooling2D(
        pool_size=(2, 2),
        strides=2,
    )(Y)
    return Y, nb_filters
