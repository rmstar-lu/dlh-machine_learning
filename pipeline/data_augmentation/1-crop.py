#!/usr/bin/env python3
"""
A function that crops an image to a given size.
"""
import tensorflow as tf


def crop_image(image, size):
    """ crop the image to given size """
    return tf.image.random_crop(image, size)
