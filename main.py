"""Sudoku as exact cover, with 324 constraints packed into one integer."""

import os


# Each 11-bit field holds an active flag, nine candidate bits and a spare
# low bit. The first 81 fields are cells. Each digit then has 27 fields
# for its rows, columns and boxes. A solved field is zero.
CELL_BITS = 81 * 11
DIGIT_BITS = 27 * 11
TOTAL_BITS = 324 * 11
LOW = ((1 << TOTAL_BITS) - 1) // 2047
HIGH = LOW << 10
BIAS = HIGH - (LOW << 1)
FULL = HIGH | BIAS


def build_tables():
    # Each candidate has four bits, one for its cell and one per house.
    # First collect the cell and house bits for digit 1 only.
    members = [0] * 27
    exclusions = [1024 << offset for offset in range(0, DIGIT_BITS, 11)]
    geometry = []
    starts = []
    selectors = [0] * (TOTAL_BITS + 1)
    for cell in range(81):
        row, col = divmod(cell, 9)
        column_unit = 9 + col
        band, stack = row // 3, col // 3
        box = 18 + 3 * band + stack
        local = 3 * (row % 3) + col % 3
        house_bits = (2 << (11 * row + col) |
                      2 << (11 * column_unit + row) |
                      2 << (11 * box + local))

        # Spread early guesses across the grid. Each group of nine cell
        # fields visits every row, column and box once.
        group = (row - stack) % 3 * 3 + (band - col) % 3
        offset = 11 * (9 * group + 3 * stack + band)
        # ASCII '1' (49) selects the move at offset + 2.
        starts.append(offset - 47)
        first = 2 << offset
        for unit in (row, column_unit, box):
            members[unit] |= first
            exclusions[unit] |= house_bits
        selectors[offset + 11] = 1022 << offset
        geometry.append((offset, row, column_unit, box, house_bits))

    # A flag's bit_length() selects its nine possible placements directly.
    digit_offsets = tuple(enumerate(range(CELL_BITS, TOTAL_BITS, DIGIT_BITS)))
    spread = 0
    for digit, base in digit_offsets:
        spread |= 1 << base
        selectors[base + 11:base + DIGIT_BITS + 1:11] = [m << digit for m in members]

    placements = [None] * CELL_BITS
    for cell, (offset, row, column, box, house_bits) in enumerate(geometry):
        # Remove this cell for all digits. The two remaining masks affect
        # only its peers and the three house flags for the chosen digit.
        allowed = FULL ^ (2046 << offset) ^ (house_bits * spread)
        peers = (members[row] | members[column] | members[box]) ^ (2 << offset)
        affected = (exclusions[row] | exclusions[column] | exclusions[box]) ^ house_bits
        start = offset + 2
        for digit, base in digit_offsets:
            keep = allowed ^ ((peers << digit) | (affected << base))
            placements[start + digit] = keep, cell, digit + 49
    return selectors, placements, starts


def search(board, output, links, moves):
    while board:
        # Strip one candidate per field. With a borrow we subtract two
        # instead of one, which clears the same bit since slots start at 2.
        rest = (board - LOW) & board
        # Adding 1022 leaves the flag set only if it was the last bit
        # left in the field. The spare low bit absorbs incoming carries.
        pending = HIGH & (rest + BIAS)
        if pending:
            while pending:
                candidates = links[pending.bit_length()] & board
                if not candidates:
                    return None
                keep, position, digit = moves[candidates.bit_length()]
                output[position] = digit
                board &= keep
                # One placement can satisfy up to four pending singles.
                pending &= keep
            continue

        # An empty field loses its active flag when stripping the first
        # bit. We only need to check for these before branching.
        if HIGH & (board ^ rest):
            return None

        # Strip a second candidate to find pairs. The lowest flag prefers
        # a cell over a house. A puzzle without pairs can still branch.
        after_two = rest & (rest - LOW)
        flags = HIGH & (after_two + BIAS) or board & HIGH
        options = links[(flags & -flags).bit_length()] & board

        # Stale digits after backtracking are always in open cells and
        # will be overwritten before returning a complete solution.
        while options:
            candidate = options & -options
            keep, position, digit = moves[candidate.bit_length()]
            output[position] = digit
            if search(board & keep, output, links, moves):
                return output
            options ^= candidate
        return None
    return output


def solve_batch(data):
    links, moves, starts = build_tables()
    # Normalize before lookup so both blank conventions share a cache key.
    grids = data.replace(b'.', b'0').split()[1:]
    solutions = dict.fromkeys(grids)
    for grid in solutions:
        board = FULL
        for digit, start in zip(grid, starts):
            if digit != 48:
                board &= moves[start + digit][0]
        solutions[grid] = search(board, bytearray(grid), links, moves)
    return b'\n'.join(map(solutions.get, grids)) + b'\n'


if __name__ == '__main__':
    inputs = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outputs = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    filename, = os.listdir(inputs)
    with open(inputs + '/' + filename, 'rb') as source:
        answers = solve_batch(source.read())
    with open(outputs + '/' + filename[:-3] + '.out', 'wb') as destination:
        destination.write(answers)
    # Both files are closed. This one-shot process has no cleanup left to run.
    os._exit(0)
