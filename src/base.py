import numpy as np
from scipy.linalg import eigh
from functools import cached_property

FZERO = 1e-8
SIM_TIME = 10
DT = 0.01


class Node:
    def __init__(self, id, x, y, mass, color="red"):
        self.id = id
        self.x = x
        self.y = y
        self.mass = mass
        self.color = color

    def _set_neighbors(self, neighbors):
        self.neighbors = neighbors


class Element:
    def __init__(self, id, stiffness, node_a, node_b, color="black"):
        self.id = id
        self.stiffness = stiffness
        self.color = color
        self.node_a = node_a
        self.node_b = node_b

    @property
    def direction_vector(self):
        """Returns the direction vector of an element."""
        dx = self.node_b.x - self.node_a.x
        dy = self.node_b.y - self.node_a.y
        mag = np.sqrt(dx**2 + dy**2)
        return np.array([dx / mag, dy / mag])

    @cached_property
    def stiffness_entry(self):
        return self.stiffness * np.outer(
            self.direction_vector, self.direction_vector.T
        )

    @property
    def stiffness_matrix(self):
        """Returns the stiffness matrix of a single spring element."""
        entry = self.stiffness_entry
        return np.block([[entry, -entry], [-entry, entry]])

    def _is_a_node(self, node_id):
        return node_id == self.node_a.id

    def _node_is_in_element(self, node_id):
        return node_id == self.node_a.id or node_id == self.node_b.id


class Elements:
    def __init__(self, elements):
        self.elements = elements

    def _elements_with_node(self, node):
        elements_with_node = []
        for e in self.elements:
            if e._node_is_in_element(node):
                elements_with_node.append(e)
        return elements_with_node

    def _nodes_are_connected(self, node_a, node_b):
        elements_with_node_a = set(self._elements_with_node(node_a))
        elements_with_node_b = set(self._elements_with_node(node_b))
        intersection = elements_with_node_a & elements_with_node_b
        if len(intersection) > 0:
            return True
        else:
            return False

    def _element_that_connects_node(self, node_a, node_b):
        elements_with_node_a = set(self._elements_with_node(node_a))
        elements_with_node_b = set(self._elements_with_node(node_b))
        intersection = elements_with_node_a & elements_with_node_b
        if len(intersection) > 0:
            return intersection.pop()
        else:
            return None


# class StructuralMatrix:
#     def __init__(self, nrows, ncols, matrix=None):
#         if matrix is None:
#             self.mat = np.zeros((nrows, ncols))
#         else:
#             self.mat = np.asarray(matrix)

#     @classmethod
#     def from_matrix(cls, matrix):
#         matrix = np.asarray(matrix)
#         nrows, ncols = matrix.shape
#         return cls(nrows, ncols, matrix)

#     def __mul__(self, argument):
#         if isinstance(argument, StructuralMatrix):
#             return self.__class__.from_matrix(self.mat * argument.mat)
#         elif isinstance(argument, (int, float, np.number, np.ndarray)):
#             return self.__class__.from_matrix(self.mat * argument)
#         return NotImplemented

#     def __rmul__(self, argument):
#         return self.__mul__(argument)


class StructuralProblem:
    def __init__(
        self, nodes: dict, elements: Elements, initial_positions, initial_velos
    ):
        self.nodes = nodes
        self.node_ids = [id for id in nodes.keys()]
        self.elements = elements
        self.dofs = 2 * len(self.nodes)
        eigenvalues, eigenvectors = self._solve_eigen_problem()
        self.eigenvalues = eigenvalues
        self.phi = eigenvectors
        self.initial_positions = initial_positions
        self.initial_velos = initial_velos
        self.modal_K = np.diag(self.eigenvalues)
        self.q_initial, self.q_dot_initial = (
            self._transform_initial_conditions()
        )
        self.time_vector = np.arange(0, SIM_TIME, DT)
        self.q = np.zeros((self.dofs, len(self.time_vector)))
        q_dot = np.zeros_like(self.q)
        for i in range(self.dofs):
            cosine_term = self.q_initial[i] * np.cos(
                self.eigenvalues[i] ** (1 / 2) * self.time_vector
            )
            if self.eigenvalues[i] == 0:
                sine_term = self.q_dot_initial[i] * self.time_vector
            else:
                sine_term = (
                    self.q_dot_initial[i]
                    / self.eigenvalues[i] ** (1 / 2)
                    * np.sin(self.eigenvalues[i] ** (1 / 2) * self.time_vector)
                )
            self.q[i] = cosine_term + sine_term
        self.pos = self.phi @ self.q

        ##normalize the eigenvectors
        ## make the matrix generalized stiffness
        ## get inital modal coordinates
        ## solve the n equations
        ## convert displacements back into the modal domain

    @cached_property
    def M(self):
        M = np.zeros((self.dofs, self.dofs))
        for i, node_id in enumerate(self.node_ids):
            M[2 * i, 2 * i] = self.nodes[node_id].mass
            M[2 * i + 1, 2 * i + 1] = self.nodes[node_id].mass
        return M

    @cached_property
    def K(self):
        K = np.zeros((self.dofs, self.dofs))
        for i, node_id in enumerate(self.node_ids):
            diag_entry = 0
            elements_with_node = self.elements._elements_with_node(
                int(node_id)
            )
            for e in elements_with_node:
                diag_entry += e.stiffness_entry
            K[2 * i : 2 * (i + 1), 2 * i : 2 * (i + 1)] = diag_entry
        for i in list(range(0, self.dofs, 2)):
            for j in list(range(0, self.dofs, 2)):
                if i == j:
                    continue

                node_a = self.nodes[str(int(i / 2) + 1)]
                node_b = self.nodes[str(int(j / 2) + 1)]
                connector_element = self.elements._element_that_connects_node(
                    node_a.id,
                    node_b.id,
                )

                if connector_element is None:
                    continue
                elif i < j:
                    off_diag = -connector_element.stiffness_entry
                else:
                    off_diag = -connector_element.stiffness_entry.T

                K[i : i + 2, j : j + 2] = off_diag

        return K

    def _solve_eigen_problem(self):
        eigenvalues, eigenvectors = eigh(self.K, self.M)
        eigenvalues[eigenvalues < FZERO] = 0
        return eigenvalues, eigenvectors

    def _transform_initial_conditions(self):
        q_initial = self.phi.T @ self.M @ self.initial_positions
        q_dot_initial = self.phi.T @ self.M @ self.initial_velos
        return q_initial, q_dot_initial
