#!/usr/bin/env python3
"""
A function that builds the inception network as described in
[Going deeper with convolutions (Szegedy et al. 2014)]
(:https://arxiv.org/pdf/1409.4842) using keras:

You can assume the input data will have shape (224, 224, 3)
All convolutions inside and outside the inception block should
use a rectified linear activation (ReLU)

Returns: the keras model
"""
from tensorflow import keras as K

inception_block = __import__('0-inception_block').inception_block


def inception_network():
    """ Build the inception network """

    # conv1, feature map size=112x112
    X = K.Input(shape=(224, 224, 3))
    Y = K.layers.Conv2D(
        filters=64,
        kernel_size=(7, 7),
        strides=2,
        padding="same",
        activation="relu",
    )(X)

    # conv2, feature map size=56x56
    Y = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)
    Y = K.layers.Conv2D(
        filters=64,
        kernel_size=(1, 1),
        strides=1,
        padding="same",
        activation="relu",
    )(Y)
    Y = K.layers.Conv2D(
        filters=192,
        kernel_size=(3, 3),
        strides=1,
        padding="same",
        activation="relu",
    )(Y)

    # inception blocks, feature map size=28x28
    Y = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)
    Y = inception_block(Y, (64, 96, 128, 16, 32, 32))
    Y = inception_block(Y, (128, 128, 192, 32, 96, 64))

    # inception blocks, feature map size=14x14
    Y = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)
    Y = inception_block(Y, (192, 96, 208, 16, 48, 64))
    Y = inception_block(Y, (160, 112, 224, 24, 64, 64))
    Y = inception_block(Y, (128, 128, 256, 24, 64, 64))
    Y = inception_block(Y, (112, 144, 288, 32, 64, 64))
    Y = inception_block(Y, (256, 160, 320, 32, 128, 128))

    # inception blocks, feature map size=7x7
    Y = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)
    Y = inception_block(Y, (256, 160, 320, 32, 128, 128))
    Y = inception_block(Y, (384, 192, 384, 48, 128, 128))

    # avg pool, output size=1x1
    Y = K.layers.AveragePooling2D(
        pool_size=(7, 7),
        strides=1,
    )(Y)
    Y = K.layers.Dropout(rate=0.4)(Y)
    Y = K.layers.Dense(
        1000,
        activation="softmax"
    )(Y)

    return K.Model(inputs=X, outputs=Y)
