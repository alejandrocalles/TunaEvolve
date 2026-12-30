import math
from typing import Callable

import galois
import numpy as np

LENGTH: int = 50
DIMENSION: int = 12
DISTANCE_CAP: int = 18
REFINEMENT_ROUNDS: int = 5
REFINEMENT_STEPS: int = 10
RANDOM_SEED: int = 0

GF2 = galois.GF(2)


# EVOLVE-BLOCK-START
def gf2_rank(matrix: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(GF2(matrix)))


def drop_one_row_keeping_rank(matrix: np.ndarray, target_rank: int) -> np.ndarray:
    for row in range(matrix.shape[0]):
        candidate = np.delete(matrix, row, axis=0)
        if gf2_rank(candidate) == target_rank:
            return candidate
    return matrix


def augment_and_prune(generator: np.ndarray, extra_rows: int = 3) -> np.ndarray:
    dimension, length = generator.shape
    augmented = np.vstack([generator, np.random.choice(2, (extra_rows, length))])
    pruned = augmented[np.random.permutation(dimension + extra_rows)]
    for target_rank in range(dimension + extra_rows - 1, dimension - 1, -1):
        pruned = drop_one_row_keeping_rank(pruned.astype(np.uint8), target_rank)
    if pruned.shape[0] != dimension:
        return generator.astype(np.uint8)
    return pruned.astype(np.uint8)


def random_permutation_with_cycles(length: int, cycle_length: int) -> np.ndarray:
    order = np.random.permutation(length)
    permutation = np.arange(length)
    for start in range(0, length // cycle_length * cycle_length, cycle_length):
        cycle = order[start:start + cycle_length]
        permutation[cycle] = np.roll(cycle, -1)
    return permutation


def symmetrize(generator: np.ndarray, cycle_length: int = 3, attempts: int = 10) -> np.ndarray:
    dimension, length = generator.shape
    for _ in range(attempts):
        permutation = random_permutation_with_cycles(length, cycle_length)
        symmetrized = generator.copy()
        permuted = generator.copy()
        for _ in range(cycle_length - 1):
            permuted = permuted[:, permutation]
            symmetrized = (symmetrized + permuted) % 2
        if gf2_rank(symmetrized) == dimension:
            return symmetrized.astype(np.uint8)
    return generator.astype(np.uint8)


def flip_random_bits(generator: np.ndarray, max_flips: int = 3) -> np.ndarray:
    dimension, length = generator.shape
    mutated = generator.copy()
    for row in range(dimension):
        candidate = mutated.copy()
        flips = np.random.choice(length, size=np.random.randint(1, max_flips + 1), replace=False)
        candidate[row, flips] ^= 1
        if gf2_rank(candidate) == dimension:
            mutated = candidate
    return mutated.astype(np.uint8)


def mutate_self_orthogonal(generator: np.ndarray, support_size: int = 4) -> np.ndarray:
    length = generator.shape[1]
    support = np.random.choice(length, support_size, replace=False)
    transform = np.identity(length, dtype=int)
    transform[np.ix_(support, support)] ^= 1
    return (generator @ transform) % 2


def cyclic_generator(polynomial: galois.Poly, length: int) -> np.ndarray:
    coefficients = np.zeros(length, dtype=int)
    coefficients[:polynomial.degree + 1] = polynomial.coefficients()
    shifts = np.array([np.roll(coefficients, -shift) for shift in range(length)])
    return np.array(GF2(shifts).row_space(), dtype=np.uint8)


def factor_product(factors: list[galois.Poly], indices: list[int]) -> galois.Poly:
    product = galois.Poly([1], field=GF2)
    for index in indices:
        product = product * factors[index]
    return product


def next_cyclic_code(
    factor_indices: list[int], factors: list[galois.Poly], dimension: int, length: int
) -> tuple[np.ndarray, list[int]]:
    factor_count = len(factors)
    pair_moves = factor_count * (factor_count + 1) // 2
    for attempt in range(pair_moves + 100):
        exact_dimension_only = attempt < pair_moves
        if attempt < factor_count:
            toggled = [attempt]
        elif attempt < pair_moves:
            toggled = [attempt % factor_count, (attempt + attempt // factor_count) % factor_count]
        else:
            toggled = np.random.choice(factor_count, 2, replace=False)
        candidate_indices = factor_indices.copy()
        for index in toggled:
            if index in candidate_indices:
                candidate_indices.remove(index)
            else:
                candidate_indices.append(index)
        polynomial = factor_product(factors, candidate_indices)
        if (exact_dimension_only and polynomial.degree < length - dimension) or polynomial.degree == length:
            continue
        generator = cyclic_generator(polynomial, length)
        if exact_dimension_only and generator.shape[0] == dimension:
            return generator, candidate_indices
        if not exact_dimension_only and generator.shape[0] >= dimension:
            rows = np.random.choice(generator.shape[0], dimension, replace=False)
            return generator[rows], candidate_indices
    return cyclic_generator(factor_product(factors, factor_indices), length), factor_indices


mutation_operators: list[Callable[[np.ndarray], np.ndarray]] = [augment_and_prune, symmetrize, flip_random_bits]
# EVOLVE-BLOCK-END


def weight_distribution(generator: np.ndarray) -> np.ndarray:
    dimension, length = generator.shape
    messages = (np.arange(2**dimension)[:, None] >> np.arange(dimension)[::-1]) & 1
    weights = (messages @ generator % 2).sum(axis=1)
    return np.bincount(weights, minlength=length + 1)


def score(generator: np.ndarray) -> float:
    distribution = weight_distribution(generator)
    base = 2**DIMENSION
    total = 1 + sum(int(distribution[weight]) * base ** (DISTANCE_CAP - weight) for weight in range(1, DISTANCE_CAP + 1))
    return -math.log(total, base)


def self_orthogonal_seed(dimension: int, length: int) -> np.ndarray:
    block = length // dimension
    seed = np.zeros((dimension, length), dtype=int)
    for row in range(dimension):
        if block % 2 == 0:
            seed[row, row * block:(row + 1) * block] = 1
        else:
            start = row * block - row % 2
            seed[row, start:start + block + (-1) ** row] = 1
    first_leftover = dimension * block if block % 2 == 0 or dimension % 2 == 0 else dimension * block + 1
    for column in range(first_leftover, length):
        seed[(length - column - 1) // 2, column] = 1
    return seed


def cyclic_code_factors(length: int) -> list[galois.Poly]:
    factors, multiplicities = galois.factors(galois.Poly.Degrees([length, 0], field=GF2))
    return [factor for factor, multiplicity in zip(factors, multiplicities) for _ in range(multiplicity)]


def run_codes() -> tuple[np.ndarray, np.ndarray]:
    factors = cyclic_code_factors(LENGTH)
    np.random.seed(RANDOM_SEED)
    factor_count = len(factors)
    initial_indices = list(np.random.choice(factor_count, np.random.choice(factor_count, 1), replace=False))

    ortho_code = mutate_self_orthogonal(self_orthogonal_seed(DIMENSION, LENGTH))
    ortho_score = score(ortho_code)
    cyclic_code, cyclic_indices = next_cyclic_code(initial_indices, factors, DIMENSION, LENGTH)
    cyclic_score = score(cyclic_code)
    best_code, best_score = (ortho_code, ortho_score) if ortho_score >= cyclic_score else (cyclic_code, cyclic_score)

    for _ in range(REFINEMENT_ROUNDS):
        for _ in range(REFINEMENT_STEPS):
            candidate = mutate_self_orthogonal(ortho_code.copy())
            candidate_score = score(candidate)
            if candidate_score >= ortho_score:
                ortho_code, ortho_score = candidate, candidate_score
            candidate, candidate_indices = next_cyclic_code(cyclic_indices, factors, DIMENSION, LENGTH)
            candidate_score = score(candidate)
            if candidate_score >= cyclic_score:
                cyclic_code, cyclic_score, cyclic_indices = candidate, candidate_score, candidate_indices
        mutated = [operator(best_code.copy()) for operator in mutation_operators]
        candidates = [(code, score(code)) for code in mutated] + [(ortho_code, ortho_score), (cyclic_code, cyclic_score)]
        for code, code_score in candidates:
            if code_score >= best_score:
                best_code, best_score = code, code_score
    return best_code, weight_distribution(best_code)
