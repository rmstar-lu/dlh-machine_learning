#!/usr/bin/env python3
"""
A function that builds an inception block as described in
[Going deeper with convolutions (Szegedy et al. 2014)]
(:https://arxiv.org/pdf/1409.4842) using keras:

A_prev is the output from the previous layer
filters is a tuple or list containing F1, F3R, F3,F5R, F5, FPP, respectively:
    F1 is the number of filters in the 1x1 convolution
    F3R is the number of filters in the 1x1 convolution before the
        3x3 convolution
    F3 is the number of filters in the 3x3 convolution
    F5R is the number of filters in the 1x1 convolution before the
        5x5 convolution
    F5 is the number of filters in the 5x5 convolution
    FPP is the number of filters in the 1x1 convolution after the max pooling

All convolutions inside the inception block should use ReLU activation.

Returns: the concatenated output of the inception block
"""
from tensorflow import keras as K


def inception_block(A_prev, filters):
    """ Build an inception block """
    F1, F3R, F3, F5R, F5, FPP = filters
    # 1x1 conv
    A1 = K.layers.Conv2D(
        filters=F1,
        kernel_size=(1, 1),
        activation="relu",
    )(A_prev)
    # 3x3 conv after 1x1 conv
    A3 = K.layers.Conv2D(
        filters=F3R,
        kernel_size=(1, 1),
        activation="relu",
    )(A_prev)
    A3 = K.layers.Conv2D(
        filters=F3,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
    )(A3)
    # 5x5 conv after 1x1 conv
    A5 = K.layers.Conv2D(
        filters=F5R,
        kernel_size=(1, 1),
        activation="relu",
    )(A_prev)
    A5 = K.layers.Conv2D(
        filters=F5,
        kernel_size=(5, 5),
        padding="same",
        activation="relu",
    )(A5)
    # 3x3 max pooling followed by 1x1 conv
    APP = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=1,
        padding="same",
    )(A_prev)
    APP = K.layers.Conv2D(
        filters=FPP,
        kernel_size=(1, 1),
        activation="relu",
    )(APP)
    # concatenate all four
    return K.layers.Concatenate(axis=-1)([A1, A3, A5, APP])
