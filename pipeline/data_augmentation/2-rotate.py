#!/usr/bin/evn python3
"""
A function that rotates an image by 90 degrees counter-clockwise.
"""
import tensorflow as tf


def rotate_image(image):
    """ rotate the image by 90 degrees counter-clockwise """
    return tf.image.rot90(image)
