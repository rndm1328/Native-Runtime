"""Compare two `pixrecords dump` folders (the card's replay and the software renderer's, or the
capture-time records against a replay): the argument buffers before each ExecuteIndirect, word by
word, in the capture's own order (queue, event). Prints the first call whose words differ, with
the differing words, and a count of all.

    python compare.py <dump A> <dump B> [--words N] [--limit-check M]

--words: how many words around each difference to print (default 8).
--limit-check M: also name, in A, the first call whose record holds a word above M in its
first three words (a dispatch's group counts are at most 65535; a draw's counts have their own
bound): a word no writer's formula gives.
"""
import argparse
import csv
import os
import struct
import sys


def index(d):
    with open(os.path.join(d, 'index.tsv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    return {(int(r['queue']), int(r['event'])): r for r in rows}


def words(d, row):
    with open(os.path.join(d, row['file']), 'rb') as f:
        b = f.read()
    return struct.unpack('<%dI' % (len(b) // 4), b[:len(b) // 4 * 4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--words', type=int, default=8)
    ap.add_argument('--limit-check', type=int)
    o = ap.parse_args()
    ia, ib = index(o.a), index(o.b)
    keys = sorted(set(ia) & set(ib))
    only = sorted(set(ia) ^ set(ib))
    if only:
        print(f'{len(only)} calls in one dump only (first: {only[:4]})')
    differ, lengths = 0, []
    for k in keys:
        wa, wb = words(o.a, ia[k]), words(o.b, ib[k])
        # Words both dumps hold (dumps made with other windows hold more or fewer).
        diff = [i for i in range(min(len(wa), len(wb))) if wa[i] != wb[i]]
        if len(wa) != len(wb):
            lengths.append(k)
        if not diff:
            continue
        differ += 1
        if differ == 1:
            print(f'first call that differs: queue {k[0]} event {k[1]}, buffer {ia[k]["buffer"]}: {len(diff)} words')
            print(f'  call: {ia[k]["call"]}')
            for i in diff[:o.words]:
                print(f'  word {i} (+{i * 4:#x}): {wa[i] if i < len(wa) else None!r:>12} | {wb[i] if i < len(wb) else None!r:>12}')
    print(f'{differ} of {len(keys)} calls differ in the words both hold')
    if lengths:
        print(f'{len(lengths)} calls hold a different number of bytes in the two dumps (first: {lengths[0]}): dumps made with other --window values or buffers of other sizes')
    if o.limit_check is not None:
        for k in sorted(ia):
            w = words(o.a, ia[k])
            if any(x > o.limit_check for x in w[:3]):
                print(f'first record in {o.a} with a word above {o.limit_check}: queue {k[0]} event {k[1]}: {list(w[:8])}')
                break
    return 1 if differ else 0


if __name__ == '__main__':
    sys.exit(main())
