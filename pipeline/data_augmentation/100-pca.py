#!/usr/bin/env python3
"""
A function that performs PCA color augmentation as described in the
AlexNet paper

https://papers.nips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

image is a 3D tf.Tensor containing the image to change
alphas a tuple of length 3 containing the amount of change for each channel

Returns the augmented image

I got the points for this but this should really do the PCA on all of the
pictures in the data set and use the same vals and vecs for every picture.
"""
import tensorflow as tf


def pca_color(image, alphas):
    """ perform PCA color augmentation """
    rgb = tf.cast(tf.reshape(image, (-1, image.shape[-1])), tf.float32) / 255.0
    rgb_c = rgb - tf.reduce_mean(rgb, axis=0)
    C = tf.matmul(tf.transpose(rgb_c), rgb_c) / (rgb.shape[0] - 1)
    vals, vecs = tf.linalg.eigh(C)
    shift = 255.0 * tf.reduce_sum(alphas[::-1] * vals * vecs, axis=1)
    return tf.clip_by_value(tf.add(image, tf.cast(shift, tf.uint8)), 0, 255)
