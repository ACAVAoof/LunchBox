import numpy as np
from scipy.linalg import eigh, eig
from src.base import FZERO
import matplotlib.pyplot as plt


def test_direction_vector(test_element):
    assert np.array_equal(
        np.array([1 / np.sqrt(2), 1 / np.sqrt(2)]),
        test_element.direction_vector,
    )


def test_stiffness_matrix(test_element):
    entry = test_element.stiffness * (1 / np.sqrt(2)) ** 2 * np.ones((2, 2))
    K_element = np.block([[entry, -entry], [-entry, entry]])
    assert np.array_equal(K_element, test_element.stiffness_matrix)


def test_global_stiffness_matrix(structural_problem):
    K_test = structural_problem.K
    K_truth = np.array(
        [
            [1.5, 0.5, -0.5, -0.5, -1, 0],
            [0.5, 0.5, -0.5, -0.5, 0, 0],
            [-0.5, -0.5, 1, 0, -0.5, 0.5],
            [-0.5, -0.5, 0, 1, 0.5, -0.5],
            [-1, 0, -0.5, 0.5, 1.5, -0.5],
            [0, 0, 0.5, -0.5, -0.5, 0.5],
        ]
    )
    assert np.allclose(K_test, K_truth)

    M_test = structural_problem.M
    M_truth = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0, 2],
        ]
    )
    assert np.allclose(M_test, M_truth)

    eigenvalues_truth, eigenvectors_truth = eigh(K_truth, M_truth)
    eigenvalues_truth[eigenvalues_truth < FZERO] = 0
    assert np.allclose(eigenvalues_truth, structural_problem.eigenvalues)

    modal_K_truth = np.diag(eigenvalues_truth)

    fig, ax = plt.subplots()
    plt.plot(structural_problem.time_vector, structural_problem.pos.T)
    plt.show()
