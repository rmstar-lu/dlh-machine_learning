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
    if padding == "same":
        h_out, w_out = h_prev, w_prev
        ph = np.array(divmod(sh * (h_prev - 1) - h_prev + kh, 2))
        pw = np.array(divmod(sw * (w_prev - 1) - w_prev + kw, 2))
        ph[1] += ph[0]
        pw[1] += pw[0]
        padded = np.pad(A_prev, ((0, 0), ph, pw, (0, 0)))
    else:
        padded = A_prev
        h_out = (h_prev - kh) // sh + 1
        w_out = (w_prev - kw) // sw + 1
    _, h_in, w_in, c_in = padded.shape
    assert (h_new, w_new) == (h_out, w_out)

    def dilate2d(img, dh, dw):
        """ 2D dilation of img """
        h, w = img.shape
        img_d = np.insert(img, np.repeat(np.arange(1, h), dh - 1), 0, axis=0)
        img_d = np.insert(img_d, np.repeat(np.arange(1, w), dw - 1), 0, axis=1)
        return img_d

    def conv2d(img, filter, sh, sw):
        """ 2D convolution of img with filter """
        s = tuple(np.subtract(img.shape, filter.shape) + 1) + filter.shape
        as_strided = np.lib.stride_tricks.as_strided
        img_s = as_strided(img, shape=s, strides=img.strides * 2)[::sh, ::sw]
        return (img_s * filter).sum(axis=(2, 3))

    # calculate (dL_)dA_prev, (dL_)dW and (dL_)db
    dA_prev = np.zeros_like(A_prev)
    ph = np.array(divmod(h_in - sh * (h_out - 1) + kh - 2, 2))
    pw = np.array(divmod(w_in - sw * (w_out - 1) + kw - 2, 2))
    ph[1] += ph[0]
    pw[1] += pw[0]

    print("prev:", h_prev, w_prev)
    print("new:", h_new, w_new)
    print("in:", h_in, w_in)
    print("out:", h_out, w_out)
    print("kernel:", kh, kw)
    print("strides:", sh, sw)
    print("padding:", ph, pw)
    dW = np.zeros_like(W)
    db = dZ.sum(axis=(0, 1, 2), keepdims=True)
    for i in range(m):
        for j in range(c_new):
            for k in range(c_in):
                dZ_d = dilate2d(dZ[i, :, :, j], sh, sw)
                dZ_dp = np.pad(dZ_d, (ph, pw))
                fconv = conv2d(dZ_dp, W[::-1, ::-1, k, j], 1, 1)
                offh = (fconv.shape[0] - h_prev) // 2
                offw = (fconv.shape[1] - w_prev) // 2
                dA_prev[i, :, :, k] += fconv[offh:offh + h_prev,
                                             offw:offw + w_prev]
                conv = conv2d(np.pad(padded[i, :, :, k],
                                     ((kh - 1, kh - 1),
                                      (kw - 1, kw - 1))),
                              dZ_dp, 1, 1)
                dW[:, :, k, j] += conv
    return (dA_prev, dW, db)
