#!/usr/bin/evn python3
"""
A function that randomly changes the brightness of an image.
"""
import tensorflow as tf


def change_brightness(image, max_delta):
    """ adjust the brightness of an image """
    return tf.image.random_brightness(image, max_delta)
