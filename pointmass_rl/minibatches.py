"""Common minibatch splitting for differently sized actor/critic datasets."""


def split_minibatches(order, width, count=None):
    if count is not None:
        if count <= 0:
            raise ValueError('num_minibatches must be positive')
        return order.tensor_split(min(count, len(order))) if len(order) else ()
    return order.split(width)
