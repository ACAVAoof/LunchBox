import pytest
from src.base import Node, Element, Elements, StructuralProblem
import numpy as np


@pytest.fixture()
def node_a():
    return Node(id=1, x=0, y=0, mass=1)


@pytest.fixture
def node_b():
    return Node(id=2, x=1, y=1, mass=1)


@pytest.fixture
def node_c():
    return Node(id=3, x=2, y=0, mass=2)


@pytest.fixture
def element_1(node_a, node_b):
    return Element(id=1, stiffness=1, node_a=node_a, node_b=node_b)


@pytest.fixture
def element_2(node_b, node_c):
    return Element(id=2, stiffness=1, node_a=node_b, node_b=node_c)


@pytest.fixture
def element_3(node_a, node_c):
    return Element(id=3, stiffness=1, node_a=node_a, node_b=node_c)


@pytest.fixture
def structural_problem(
    node_a, node_b, node_c, element_1, element_2, element_3
):

    elements = Elements([element_1, element_2, element_3])

    return StructuralProblem(
        nodes={"1": node_a, "2": node_b, "3": node_c},
        elements=elements,
        initial_positions=np.array([1, 0, 0, 0, 0, 0]),
        initial_velos=np.array([0, 0, 0, 0, 0, 0]),
    )


@pytest.fixture
def test_element(node_a, node_b):
    return Element(
        id=1,
        stiffness=10,
        node_a=node_a,
        node_b=node_b,
    )
