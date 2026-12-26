#!/usr/bin/env python3
"""
A function that builds the ResNet-50 architecture as described in
[Deep Residual Learning for Image Recognition (He, Zhang, Ren, Sun 2015)]
(:https://arxiv.org/pdf/1512.03385) using keras:

You can assume the input data will have shape (224, 224, 3)
All convolutions inside and outside the blocks should be followed by
batch normalization along the channels axis and a rectified linear
activation (ReLU), respectively.
All weights should use he normal initialization
The seed for the he_normal initializer should be set to zero

Returns: the keras model
"""
from tensorflow import keras as K

identity_block = __import__('2-identity_block').identity_block
projection_block = __import__('3-projection_block').projection_block


def resnet50():
    """ Build the ResNet-50 model """

    he_normal0 = K.initializers.HeNormal(seed=0)
    # conv1, feature map size=112x112
    X = K.Input(shape=(224, 224, 3))
    Y = K.layers.Conv2D(
        filters=64,
        kernel_size=(7, 7),
        strides=2,
        padding="same",
        kernel_initializer=he_normal0,
    )(X)
    Y = K.layers.BatchNormalization()(Y)
    Y = K.layers.Activation(activation="relu")(Y)

    # conv2, feature map size=56x56
    Y = K.layers.MaxPool2D(
        pool_size=(3, 3),
        strides=2,
        padding="same",
    )(Y)
    Y = projection_block(Y, (64, 64, 256), s=1)
    for _ in range(2):
        Y = identity_block(Y, (64, 64, 256))

    # conv3, feature map size=28x28
    Y = projection_block(Y, (128, 128, 512))
    for _ in range(3):
        Y = identity_block(Y, (128, 128, 512))

    # conv4, feature map size=14x14
    Y = projection_block(Y, (256, 256, 1024))
    for _ in range(5):
        Y = identity_block(Y, (256, 256, 1024))

    # conv5, feature map size=7x7
    Y = projection_block(Y, (512, 512, 2048))
    for _ in range(2):
        Y = identity_block(Y, (512, 512, 2048))

    # global avg pool, output size=2048
    Y = K.layers.AveragePooling2D(
        pool_size=(7, 7),
    )(Y)

    # FC layer
    Y = K.layers.Dense(
        1000,
        activation="softmax",
        kernel_initializer=he_normal0,
    )(Y)

    return K.Model(inputs=X, outputs=Y)
