from src.base import Node, Element, Elements, StructuralProblem
import numpy as np

DT = 0.01

node_a = Node(id=1, x=0, y=0, mass=1)
node_b = Node(id=2, x=1, y=1, mass=1)
node_c = Node(id=3, x=2, y=0, mass=1)

elements = Elements(
    [
        Element(id=1, stiffness=4, node_a=node_a, node_b=node_b),
        Element(id=2, stiffness=4, node_a=node_b, node_b=node_c),
        Element(id=3, stiffness=200, node_a=node_a, node_b=node_c),
    ],
)

p = StructuralProblem(
    nodes={"1": node_a, "2": node_b, "3": node_c},
    elements=elements,
    initial_positions=np.array([0.1, 0, 0, 0, -0.1, 0]),
    initial_velos=np.array([0, 0.1, 0, 0, -0.1, 0]),
)

time = p.time_vector
pos = p.pos

import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt


# Generate zigzag coordinates between two endpoints.
def spring_shape(x1, y1, x2, y2, coils=8, amplitude=0.04):
    start = np.array([x1, y1])
    end = np.array([x2, y2])

    direction = end - start
    length = np.linalg.norm(direction)

    if length == 0:
        return np.array([x1, x2]), np.array([y1, y2])

    unit = direction / length
    perpendicular = np.array([-unit[1], unit[0]])

    # Keep the ends straight.
    t = np.linspace(0.1, 0.9, 2 * coils + 1)

    points = [start]

    for i, fraction in enumerate(t):
        point = start + fraction * direction

        if i != 0 and i != len(t) - 1:
            offset = amplitude * length
            offset *= 1 if i % 2 else -1
            point += offset * perpendicular

        points.append(point)

    points.append(end)

    points = np.array(points)

    return points[:, 0], points[:, 1]


fig, ax = plt.subplots()
ax.set_aspect("equal")

# Create nodes.
nodes = [node_a, node_b, node_c]

circles = []

for node in nodes:
    circle = patches.Circle(
        (node.x, node.y),
        radius=0.025,
        color=node.color,
        zorder=2,
    )
    ax.add_patch(circle)
    circles.append(circle)


# Create springs.
springs = []

for e in elements.elements:
    x, y = spring_shape(
        e.node_a.x,
        e.node_a.y,
        e.node_b.x,
        e.node_b.y,
    )

    (spring,) = ax.plot(
        x,
        y,
        color=e.color,
        linewidth=1.5,
        zorder=1,
    )

    springs.append(spring)


ax.set_xlim([-0.5, 2.5])
ax.set_ylim([-0.5, 2.0])


def update(frame):
    # Calculate current node coordinates.
    current_positions = []

    for i, node in enumerate(nodes):
        x = node.x + pos[2 * i, frame]
        y = node.y + pos[2 * i + 1, frame]

        current_positions.append((x, y))

        circles[i].center = (x, y)

    # Update spring shapes.
    for e, spring in zip(elements.elements, springs):
        i = nodes.index(e.node_a)
        j = nodes.index(e.node_b)

        x1, y1 = current_positions[i]
        x2, y2 = current_positions[j]

        x, y = spring_shape(x1, y1, x2, y2)

        spring.set_data(x, y)

    return (*circles, *springs)


anim = animation.FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=DT * 1000,
    blit=True,
)

plt.show()
