#!/usr/bin/evn python3
"""
A function that flips an image horizontally.
"""
import tensorflow as tf


def flip_image(image):
    """ flip the image horizontally """
    return tf.image.flip_left_right(image)
