#!/usr/bin/env python3
"""
A function that performs forward propagation over a pooling layer of a
neural network:

A_prev is a numpy.ndarray of shape (m, h_prev, w_prev, c_prev) containing the
output of the previous layer
    m is the number of examples
    h_prev is the height of the previous layer
    w_prev is the width of the previous layer
    c_prev is the number of channels in the previous layer
kernel_shape is a tuple of (kh, kw) containing the size of the kernel for the
pooling
    kh is the kernel height
    kw is the kernel width
stride is a tuple of (sh, sw) containing the strides for the convolution
    sh is the stride for the height
    sw is the stride for the width
mode is a string containing either 'max' or 'avg', indicating whether to
perform maximum or average pooling, respectively

Returns: the output of the pooling layer, shape (m, h_out, w_out, c_prev)
"""
import numpy as np


def pool_forward(A_prev, kernel_shape, stride=(1, 1), mode='max'):
    """ Perform forward propagation over a pooling layer """
    m, h_in, w_in, c_in = A_prev.shape
    kh, kw = kernel_shape
    sh, sw = stride
    h_out = (h_in - kh) // sh + 1
    w_out = (w_in - kw) // sw + 1

    def pool2d(img, kernel_shape, sh, sw, mode):
        """ max pooling of img with kernel_shape and stride sh, sw """
        s = tuple(np.subtract(img.shape, kernel_shape) + 1) + kernel_shape
        as_strided = np.lib.stride_tricks.as_strided
        img_s = as_strided(img, shape=s, strides=img.strides * 2)[::sh, ::sw]
        if mode == 'max':
            return img_s.max(axis=(2, 3))
        return img_s.mean(axis=(2, 3))

    out = np.empty((m, h_out, w_out, c_in))
    for i in range(m):
        for j in range(c_in):
            out[i, :, :, j] = \
                pool2d(A_prev[i, :, :, j], kernel_shape, sh, sw, mode)
    return out
