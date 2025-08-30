import traceback


def display_traceback():
    """Display the traceback"""

    print("\n" + "=" * 34 + " Traceback " + "=" * 35 + "\n")
    print(traceback.format_exc())
    print("=" * 80 + "\n")
