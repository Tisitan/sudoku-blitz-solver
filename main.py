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
CELL_FLAGS = HIGH & ((1 << CELL_BITS) - 1)


def build_tables():
    # Each candidate has four bits, one for its cell and one per house.
    # First collect the cell and house bits for digit 1 only.
    members = [0] * 27
    exclusions = [1024 << offset for offset in range(0, DIGIT_BITS, 11)]
    geometry = []
    selectors = [0] * (TOTAL_BITS + 1)
    for cell in range(81):
        r, c = divmod(cell, 9)
        column = 9 + c
        box = 18 + 3 * (r // 3) + c // 3
        local = 3 * (r % 3) + c % 3
        house_bits = (2 << (11 * r + c) |
                      2 << (11 * column + r) |
                      2 << (11 * box + local))
        offset = 11 * cell
        first = 2 << offset
        for unit in (r, column, box):
            members[unit] |= first
            exclusions[unit] |= house_bits
        selectors[offset + 11] = 1022 << offset
        geometry.append((offset, r, column, box, house_bits))

    # A flag's bit_length() selects its nine possible placements directly.
    digit_offsets = tuple(enumerate(range(CELL_BITS, TOTAL_BITS, DIGIT_BITS)))
    spread = 0
    for digit, base in digit_offsets:
        spread |= 1 << base
        for unit, positions in enumerate(members, 1):
            selectors[base + 11 * unit] = positions << digit

    placements = [None] * CELL_BITS
    for cell, (offset, row, column, box, house_bits) in enumerate(geometry):
        # Multiplication copies the three bits to all nine digit blocks.
        clear_cell = (2046 << offset) | house_bits * spread
        neighbors = members[row] | members[column] | members[box]
        affected = exclusions[row] | exclusions[column] | exclusions[box]
        for digit, base in digit_offsets:
            remove = clear_cell | (neighbors << digit) | (affected << base)
            placements[offset + 2 + digit] = FULL ^ remove, cell, digit + 49
    return selectors, placements


# Complete grids can pass through without building either lookup table.
LINKS = MOVES = ()


def search(board, output):
    while board:
        # Only an active field with zero candidates keeps its flag after
        # adding 1022. The spare bit absorbs a carry from the field below.
        if HIGH & (board + BIAS):
            return None
        # Strip one candidate per field. With a borrow we subtract two
        # instead of one, which clears the same bit since slots start at 2.
        rest = (board - LOW) & board
        pending = HIGH & (rest + BIAS)
        if pending:
            while pending:
                candidates = LINKS[pending.bit_length()] & board
                if not candidates:
                    return None
                keep, position, digit = MOVES[candidates.bit_length()]
                output[position] = digit
                board &= keep
                # One placement can satisfy up to four pending singles.
                pending &= keep
            continue

        # Strip a second candidate to find two-way branches. Prefer cells
        # over houses, falling back to any open constraint if none is a pair.
        after_two = rest & (rest - LOW)
        pairs = HIGH & (after_two + BIAS)
        flags = (pairs & CELL_FLAGS) or pairs or (board & HIGH)
        options = LINKS[flags.bit_length()] & board

        # Try the low bit first. A failed branch can leave stale digits
        # only in open cells, all of which a solution must fill again.
        remaining = options & (options - 1)
        while remaining:
            candidate = options ^ remaining
            keep, position, digit = MOVES[candidate.bit_length()]
            output[position] = digit
            if search(board & keep, output):
                return output
            options = remaining
            remaining &= remaining - 1

        # The last option needs no recursive call or saved board.
        keep, position, digit = MOVES[options.bit_length()]
        output[position] = digit
        board &= keep
    return output


def solve_grid(grid):
    global LINKS, MOVES
    if b'0' not in grid:
        return grid
    if not MOVES:
        LINKS, MOVES = build_tables()
    state = FULL
    for position, digit in enumerate(grid):
        if digit != 48:
            # A cell's digit slots have one-based indices 2 through 10.
            index = 11 * position + digit - 47
            state &= MOVES[index][0]
    return search(state, bytearray(grid))


def solve_batch(data):
    # Normalize before lookup so both blank conventions share a cache key.
    count, *grids = data.replace(b'.', b'0').split()
    solutions = {}
    lines = []
    for grid in grids:
        answer = solutions.get(grid)
        if answer is None:
            answer = solve_grid(grid)
            solutions[grid] = answer
        lines.append(answer)
    lines.append(b'')
    return b'\n'.join(lines)


def main():
    filename, = os.listdir('/input')
    case_id = filename.removesuffix('.in')
    with open('/input/' + filename, 'rb') as source:
        data = source.read()
    answers = solve_batch(data)
    with open('/output/' + case_id + '.out', 'wb') as destination:
        destination.write(answers)


if __name__ == '__main__':
    main()
