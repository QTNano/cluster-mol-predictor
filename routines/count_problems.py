import csv
import re
import sys
from collections import defaultdict
from os.path import join as ospj


def get_data(a_file, b_file):
    rows = []

    with open(a_file, mode="r") as a, open(b_file, mode="r") as b:
        a_reader = csv.reader(a)
        b_reader = csv.reader(b)

        next(a_reader)
        next(b_reader)

        for a_row, b_row in zip(a_reader, b_reader):
            rows.append([a_row[0], b_row[1]])

    return rows


def parsef(s):
    p = r"([A-Z][a-z]*)(\d*)"
    matches = re.findall(p, s)

    elems = defaultdict(int)

    for elem, c in matches:
        c = int(c) if c else 1
        elems[elem] += c

    return dict(elems)


def fmt_elems(elems_d):
    s_elems = sorted(elems_d.items())
    return " ".join(f"{elem}{count}" for elem, count in s_elems)


def count_problems(output_folder, mode):

    rows = get_data(ospj(output_folder, f"{mode}_chem.csv"), ospj(output_folder, f"{mode}_paths.csv"))

    count = 0
    for i, r in enumerate(rows[1:]):
        r0 = fmt_elems(parsef(r[0]))

        fmt_r1 = r[1].split("/")[-1].split("_")[:2]
        r1 = fmt_elems(parsef(fmt_r1[0] + fmt_r1[1]))

        if r0 != r1:
            count += 1

    return count


def main():
    output_folder = sys.argv[1]
    train = count_problems(output_folder, "train")
    test = count_problems(output_folder, "test")
    print(train + test)


if __name__ == "__main__":
    main()
