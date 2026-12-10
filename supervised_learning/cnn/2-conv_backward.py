#!/usr/bin/env python3
"""
A function that performs back propagation over a convolutional layer
of a neural network:

dZ is a numpy.ndarray of shape (m, h_new, w_new, c_new) containing the
partial derivatives with respect to the unactivated output of the
convolutional layer
    m is the number of examples
    h_new is the height of the output
    w_new is the width of the output
    c_new is the number of channels in the output
A_prev is a numpy.ndarray of shape (m, h_prev, w_prev, c_prev) containing
the output of the previous layer
    h_prev is the height of the previous layer
    w_prev is the width of the previous layer
    c_prev is the number of channels in the previous layer
W is a numpy.ndarray of shape (kh, kw, c_prev, c_new) containing the
kernels for the convolution
    kh is the filter height
    kw is the filter width
b is a numpy.ndarray of shape (1, 1, 1, c_new) containing the biases
applied to the convolution
padding is a string that is either same or valid, indicating the type
of padding used
stride is a tuple of (sh, sw) containing the strides for the convolution
    sh is the stride for the height
    sw is the stride for the width

Returns: the partial derivatives with respect to the previous layer (dA_prev),
the kernels (dW), and the biases (db), respectively
"""
import numpy as np


def conv_backward(dZ, A_prev, W, b, padding="same", stride=(1, 1)):
    """ Perform back propagation over a convolutional layer """
    m, h_new, w_new, c_new = dZ.shape  # this is (dL_)dZ
    _, h_prev, w_prev, c_prev = A_prev.shape
    kh, kw, _, _ = W.shape
    sh, sw = stride

    def conv2d(img, filter, sh, sw):
        """ 2D convolution of img with filter """
        s = tuple(np.subtract(img.shape, filter.shape) + 1) + filter.shape
        as_strided = np.lib.stride_tricks.as_strided
        img_s = as_strided(img, shape=s, strides=img.strides * 2)[::sh, ::sw]
        return (img_s * filter).sum(axis=(2, 3))

    # calculate (dL_)dA_prev, (dL_)dW and (dL_)db
    dA_prev = np.zeros_like(A_prev)
    fpad = ((kh - 1, kh - 1), (kw - 1, kw - 1))
    dW = np.zeros_like(W)
    db = dZ.sum(axis=(0, 1, 2))
    for i in range(m):
        for j in range(c_new):
            for k in range(c_prev):
                fconv = conv2d(np.pad(dZ[i, :, :, j], fpad),
                               np.fliplr(np.flipud(W[:, :, k, j])), sh, sw)
                if fconv.shape[0] > h_prev or fconv.shape[1] > w_prev:
                    offh, offw = (kh - 1) // 2, (kw - 1) // 2
                    dA_prev[i, :, :, k] += fconv[offh:offh + h_prev,
                                                 offw:offw + w_prev]
                else:
                    dA_prev[i, :, :, k] += fconv
                dW[:, :, k, j] += conv2d(A_prev[i, :, :, k],
                                         dZ[i, :, :, j], sh, sw)
    return (dA_prev, dW, db)
