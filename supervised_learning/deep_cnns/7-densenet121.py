#!/usr/bin/env python3
"""
A function that builds the DenseNet-121 architecture as described in
[Densely Connected Convolutional Networks (Huang et al., 2018)]
(:https://arxiv.org/pdf/1608.06993) using keras:

growth_rate is the growth rate
compression is the compression factor

You can assume the input data will have shape (224, 224, 3)
All convolutions should be preceded by Batch Normalization and a
rectified linear activation (ReLU), respectively
All weights should use he normal initialization
The seed for the he_normal initializer should be set to zero

Returns: the keras model
"""
from tensorflow import keras as K

dense_block = __import__('5-dense_block').dense_block
transition_layer = __import__('6-transition_layer').transition_layer


def densenet121(growth_rate=32, compression=1.0):
    """ Build the DenseNet-121 model """

    he_normal0 = K.initializers.HeNormal(seed=0)
    X = K.Input(shape=(224, 224, 3))

    # Convolution, feature map size=112x112
    Y = K.layers.BatchNormalization()(X)
    Y = K.layers.Activation("relu")(Y)
    nb_filters = 64
    Y = K.layers.Conv2D(
        filters=nb_filters,
        kernel_size=(7, 7),
        strides=2,
        padding="same",
        kernel_initializer=he_normal0,
    )(Y)

    # Max pooling, feature map size=56x56
    Y = K.layers.MaxPooling2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)

    # First three dense block + transition layer
    for layers in (6, 12, 24):
        Y, nb_filters = dense_block(Y, nb_filters, growth_rate, layers)
        Y, nb_filters = transition_layer(Y, nb_filters, compression)

    # Fourth dense block, no transition layer, feature map size=7x7
    Y, nb_filters = dense_block(Y, nb_filters, growth_rate, 16)

    # Classification layer: global avg pool + FC(1000) w/softmax
    Y = K.layers.AveragePooling2D(
        pool_size=(7, 7),
    )(Y)
    Y = K.layers.Dense(
        1000,
        activation="softmax",
        kernel_initializer=he_normal0,
    )(Y)

    return K.Model(inputs=X, outputs=Y)
