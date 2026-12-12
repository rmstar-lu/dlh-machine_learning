#!/usr/bin/env python3
"""
A function that performs forward propagation over a convolutional layer
of a neural network:

A_prev is a numpy.ndarray of shape (m, h_prev, w_prev, c_prev) containing the
output of the previous layer
    m is the number of examples
    h_prev is the height of the previous layer
    w_prev is the width of the previous layer
    c_prev is the number of channels in the previous layer
W is a numpy.ndarray of shape (kh, kw, c_prev, c_new) containing the kernels
for the convolution
    kh is the filter height
    kw is the filter width
    c_prev is the number of channels in the previous layeri
    c_new is the number of channels in the output
b is a numpy.ndarray of shape (1, 1, 1, c_new) containing the biases applied
to the convolution
activation is an activation function applied to the convolution
padding is a string that is either 'same' or 'valid', indicating the type of
padding used
stride is a tuple of (sh, sw) containing the strides for the convolution
    sh is the stride for the height
    sw is the stride for the width

Returns: the output of the convolutional layer, shape (m, h_out, w_out, c_new)
"""
import numpy as np


def conv_forward(A_prev, W, b, activation, padding="same", stride=(1, 1)):
    """ Perform forward propagation over a convolutional layer """
    m, h_prev, w_prev, c_prev = A_prev.shape
    kh, kw, _, c_new = W.shape
    sh, sw = stride
    if padding == "same":
        ph = np.array(divmod(sh * (h_prev - 1) - h_prev + kh + 1, 2))
        pw = np.array(divmod(sw * (w_prev - 1) - w_prev + kw + 1, 2))
        ph[1] += ph[0]
        pw[1] += pw[0]
        padded = np.pad(A_prev, ((0, 0), ph, pw, (0, 0)))
        h_out, w_out = h_prev, w_prev
    else:
        padded = A_prev
        h_out = (h_prev - kh) // sh + 1
        w_out = (w_prev - kw) // sw + 1
    _, h_in, w_in, c_in = padded.shape

    def conv2d(img, filter, sh, sw):
        """ 2D convolution of img with filter """
        s = tuple(np.subtract(img.shape, filter.shape) + 1) + filter.shape
        as_strided = np.lib.stride_tricks.as_strided
        img_s = as_strided(img, shape=s, strides=img.strides * 2)[::sh, ::sw]
        return (img_s * filter).sum(axis=(2, 3))

    out = np.zeros((m, h_out, w_out, c_new))
    for i in range(m):
        for j in range(c_new):
            for k in range(c_in):
                out[i, :, :, j] += \
                    conv2d(padded[i, :, :, k], W[:, :, k, j], sh, sw)
            out[i, :, :, j] = activation(out[i, :, :, j] + b[0, 0, 0, j])
    return out
