#!/usr/bin/evn python3
"""
A function that randomly adjusts the contrast of an image.
"""
import tensorflow as tf


def change_contrast(image, lower, upper):
    """ adjust the contrast of an image """
    return tf.image.random_contrast(image, lower, upper)
