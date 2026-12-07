"""Exact-time directional aggregation; no interpolation across missing bins."""
from collections import defaultdict
import numpy as np

def lag_context(links, times, states, edges, minutes=5):
    """states=(speed,flow,density); direction means require ALL mapped neighbors.

    Input must be sorted in unique link/time blocks. Missing graph direction is
    represented by presence=False, separately from missing observations on a
    mapped edge. Only connected focal links can enter the common cohort.
    """
    links = np.asarray(links)
    clock = np.asarray(times).astype('datetime64[ns]').astype(np.int64)
    states = np.asarray(states)
    if states.shape != (len(links), 3) or len(clock) != len(links) or not len(links):
        raise ValueError('Invalid link/time/state shapes')
    pairs = list(map(tuple, edges))
    if len(set(pairs)) != len(pairs) or any(a == b for a, b in pairs):
        raise ValueError('Duplicate/self graph edges')
    blocks = {}
    boundaries = np.r_[0, np.flatnonzero(links[1:] != links[:-1]) + 1, len(links)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        link = int(links[a])
        if link in blocks or (np.diff(clock[a:b]) <= 0).any():
            raise ValueError('Unsorted or duplicate link/time block')
        blocks[link] = int(a), int(b)
    upstream, downstream = defaultdict(list), defaultdict(list)
    for a, b in pairs:
        upstream[b].append(a)
        downstream[a].append(b)
    values = np.zeros((len(links), 6), np.float32)
    present = np.zeros((len(links), 6), bool)
    complete = np.zeros(len(links), bool)
    for link in sorted(set(upstream) | set(downstream)):
        if link not in blocks:
            continue
        lo, hi = blocks[link]
        wanted = clock[lo:hi] - int(minutes) * 60 * 10**9
        valid = np.ones(hi - lo, bool)
        for direction, mapping in enumerate([upstream, downstream]):
            neighbors = mapping.get(link, [])
            if not neighbors:
                continue
            total = np.zeros((hi - lo, 3), float)
            columns = slice(direction * 3, direction * 3 + 3)
            present[lo:hi, columns] = True
            for other in neighbors:
                if other not in blocks:
                    valid[:] = False
                    continue
                start, stop = blocks[other]
                other_clock = clock[start:stop]
                position = np.searchsorted(other_clock, wanted)
                safe = np.minimum(position, stop - start - 1)
                found = (position < stop - start) & (other_clock[safe] == wanted)
                observed = states[start + safe]
                found &= np.isfinite(observed).all(axis=1) & (observed >= 0).all(axis=1)
                valid &= found
                total += np.where(found[:, None], observed, 0)
            values[lo:hi, columns] = total / len(neighbors)
        complete[lo:hi] = valid
    return values, present, complete


def contiguous_previous(frame):
    links = frame.Link_ID.to_numpy()
    times = frame.Time.to_numpy(dtype='datetime64[ns]')
    valid = np.r_[False, (links[1:] == links[:-1]) &
                  (np.diff(times) == np.timedelta64(5, 'm'))]
    mismatches = {}
    for current, previous in [('Speed', 'Previous_Speed'), ('Flow', 'Previous_Flow'),
                              ('Density', 'Previous_Density')]:
        mismatches[previous] = int(np.sum(valid[1:] & ~np.isclose(
            frame[previous].to_numpy()[1:], frame[current].to_numpy()[:-1],
            rtol=1e-5, atol=1e-5)))
    return valid, mismatches



def partial_context(links, times, states, edges, minutes=5):
    links = np.asarray(links)
    clock = np.asarray(times).astype('datetime64[ns]').astype(np.int64)
    states = np.asarray(states)
    if not len(links) or states.shape != (len(links), 3) or len(clock) != len(links):
        raise ValueError('Invalid link/time/state shapes')
    pairs = list(map(tuple, edges))
    if len(set(pairs)) != len(pairs) or any(a == b for a, b in pairs):
        raise ValueError('Duplicate/self graph edges')
    blocks = {}
    boundaries = np.r_[0, np.flatnonzero(links[1:] != links[:-1]) + 1, len(links)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        link = int(links[a])
        if link in blocks or (np.diff(clock[a:b]) <= 0).any():
            raise ValueError('Unsorted/repeated link or timestamp')
        blocks[link] = int(a), int(b)
    upstream, downstream = defaultdict(list), defaultdict(list)
    for a, b in pairs:
        upstream[b].append(a)
        downstream[a].append(b)
    values = np.zeros((len(links), 6), np.float32)
    coverage = np.zeros_like(values)
    degree = np.zeros((len(links), 2), np.int32)
    for link in sorted(set(upstream) | set(downstream)):
        if link not in blocks:
            continue
        lo, hi = blocks[link]
        wanted = clock[lo:hi] - int(minutes) * 60 * 10**9
        for side, mapping in enumerate([upstream, downstream]):
            neighbors = mapping.get(link, [])
            degree[lo:hi, side] = len(neighbors)
            if not neighbors:
                continue
            total = np.zeros((hi - lo, 3), float)
            count = np.zeros((hi - lo, 3), int)
            for other in neighbors:
                if other not in blocks:
                    continue
                a, b = blocks[other]
                position = np.searchsorted(clock[a:b], wanted)
                safe = np.minimum(position, b - a - 1)
                found = (position < b - a) & (clock[a:b][safe] == wanted)
                observed = states[a + safe]
                valid = found[:, None] & np.isfinite(observed) & (observed >= 0)
                count += valid
                total += np.where(valid, observed, 0)
            columns = slice(side * 3, side * 3 + 3)
            values[lo:hi, columns] = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            coverage[lo:hi, columns] = count / len(neighbors)
    return values, coverage, degree


def availability(coverage, degree):
    coverage, degree = np.asarray(coverage), np.asarray(degree)
    if coverage.shape != (len(degree), 6) or degree.shape[1] != 2:
        raise ValueError('Wrong context coverage/degree shapes')
    if not np.isfinite(coverage).all() or ((coverage < 0) | (coverage > 1)).any():
        raise ValueError('Coverage outside [0,1]')
    any_observed = (coverage > 0).any(axis=1)
    required = np.repeat(degree > 0, 3, axis=1)
    complete = any_observed & np.all((coverage == 1) | ~required, axis=1)
    return dict(neighbor_any=any_observed, neighbor_complete=complete,
                neighbor_partial=any_observed & ~complete)
