def unique_keep_order(lst: list):
    """ Get all unique elements from a list without altering the order in which
    the elements appear. Note that set() does alter the order, which can cause
    problems in some parts of the code.

    Params
    ------
    lst: list with arbitrary data

    Returns
    -------
    list: list with unique elements in the original order


    """

    seen = set()
    seen_add = seen.add
    return [x for x in lst if not (x in seen or seen_add(x))]
