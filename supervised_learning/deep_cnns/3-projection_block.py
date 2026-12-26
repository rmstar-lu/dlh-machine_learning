#!/usr/bin/env python3
"""
A function that builds a projection block as described in
[Deep Residual Learning for Image Recognition (He, Zhang, Ren, Sun 2015)]
(:https://arxiv.org/pdf/1512.03385) using keras:

A_prev is the output from the previous layer
filters is a tuple or list containing F11, F3, F12, respectively:
    F11 is the number of filters in the first 1x1 convolution
    F3 is the number of filters in the 3x3 convolution
    F12 is the number of filters in the second 1x1 convolution as well as
    the 1x1 convolution in the shortcut connection
s is the stride of the first convolution in both the main path and the
shortcut connection

All convolutions inside the block should be followed by batch normalization
along the channels axis and a rectified linear activation (ReLU), respectively.
All weights should use he normal initialization
The seed for the he_normal initializer should be set to zero

Returns: the activated output of the projection block
"""
from tensorflow import keras as K


def projection_block(A_prev, filters, s=2):
    """ Build an identity block """
    F11, F3, F12 = filters
    he_normal0 = K.initializers.HeNormal(seed=0)
    A = shortcut = A_prev
    A = K.layers.Conv2D(
        filters=F11,
        kernel_size=(1, 1),
        strides=s,
        kernel_initializer=he_normal0,
    )(A)
    A = K.layers.BatchNormalization()(A)
    A = K.layers.Activation(activation="relu")(A)
    A = K.layers.Conv2D(
        filters=F3,
        kernel_size=(3, 3),
        padding="same",
        kernel_initializer=he_normal0,
    )(A)
    A = K.layers.BatchNormalization()(A)
    A = K.layers.Activation(activation="relu")(A)
    A = K.layers.Conv2D(
        filters=F12,
        kernel_size=(1, 1),
        kernel_initializer=he_normal0,
    )(A)
    A = K.layers.BatchNormalization()(A)
    shortcut = K.layers.Conv2D(
        filters=F12,
        kernel_size=(1, 1),
        strides=s,
        kernel_initializer=he_normal0,
    )(shortcut)
    shortcut = K.layers.BatchNormalization()(shortcut)
    A = K.layers.Add()([A, shortcut])
    A = K.layers.Activation(activation="relu")(A)
    return A
