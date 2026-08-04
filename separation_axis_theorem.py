# This code performs collision testing of convex 2D polyedra by means
# of the Hyperplane separation theorem, also known as Separating axis theorem (SAT).
#
# For more information visit:
# https://en.wikipedia.org/wiki/Hyperplane_separation_theorem
#
# Copyright (C) 2016, Juan Antonio Aldea Armenteros
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.


# -*- coding: utf8 -*-

from math import sqrt
from matplotlib import pyplot as plt
def draw_polygon(vertices, edge_color='green', vertex_color='orange', vertex_size=15):
    """
    绘制任意多边形
    :param vertices: 顶点坐标列表，格式为 [(x1,y1), (x2,y2), ..., (xn,yn)]
    """
    # 提取坐标并闭合路径
    x = [v[0] for v in vertices] + [vertices[0][0]]
    y = [v[1] for v in vertices] + [vertices[0][1]]
    
    # # 创建画布
    # plt.figure(figsize=(6, 6))
    
    # 绘制边线
    plt.plot(x, y, 
             color=edge_color, 
             linestyle='-', 
             linewidth=1, 
             marker='*',  # 关闭默认顶点标记
             label='Edges')
    
    # 绘制顶点标记
    plt.scatter(x[:-1], y[:-1], 
                color=vertex_color, 
                s=vertex_size, 
                edgecolors='black', 
                label='Vertices')
    
    # 自动计算坐标轴范围
    # margin = 0.5
    # plt.xlim(min(x) - margin, max(x) + margin)
    # plt.ylim(min(y) - margin, max(y) + margin)
    
    # # 标题和网格
    # plt.title("Polygon", fontsize=14)
    # plt.xlabel("X", fontsize=12)
    # plt.ylabel("Y", fontsize=12)
    # plt.grid(True, linestyle=':', alpha=0.5)
    # plt.axis('equal')
    # plt.legend()

def normalize(vector):
    """
    :return: The vector scaled to a length of 1
    """
    norm = sqrt(vector[0] ** 2 + vector[1] ** 2)
    return vector[0] / norm, vector[1] / norm


def dot(vector1, vector2):
    """
    :return: The dot (or scalar) product of the two vectors
    """
    return vector1[0] * vector2[0] + vector1[1] * vector2[1]


def edge_direction(point0, point1):
    """
    :return: A vector going from point0 to point1
    """
    return point1[0] - point0[0], point1[1] - point0[1]


def orthogonal(vector):
    """
    :return: A new vector which is orthogonal to the given vector
    """
    return vector[1], -vector[0]


def vertices_to_edges(vertices):
    """
    :return: A list of the edges of the vertices as vectors
    """
    return [edge_direction(vertices[i], vertices[(i + 1) % len(vertices)])
            for i in range(len(vertices))]


def project(vertices, axis):
    """
    :return: A vector showing how much of the vertices lies along the axis
    """
    dots = [dot(vertex, axis) for vertex in vertices]
    return [min(dots), max(dots)]


def overlap(projection1, projection2):
    """
    :return: Boolean indicating if the two projections overlap
    """
    return min(projection1) <= max(projection2) and \
           min(projection2) <= max(projection1)


def separating_axis_theorem(vertices_a, vertices_b):
    #注意给的四边形顶掉的顺序！不要交错，不然不是
    #注意四边形只需要判断一半就好了
    edges = vertices_to_edges(vertices_a) + vertices_to_edges(vertices_b)
    axes = [normalize(orthogonal(edge)) for edge in edges]

    for axis in axes:
        projection_a = project(vertices_a, axis)
        projection_b = project(vertices_b, axis)

        overlapping = overlap(projection_a, projection_b)

        if not overlapping:
            return False

    return True


    
def main():
    a_vertices = [(0, 0), (70, 0), (0, 70)]
    b_vertices = [(10,20),(30,20),(30,50),(10,50)]
    c_vertices = [(40,60),(70,60),(70,90),(40,90)]
    plt.figure(figsize=(6, 6))
    
    draw_polygon(b_vertices, edge_color='blue')
    draw_polygon(c_vertices, edge_color='yellow')
    # margin = 0.5
    # plt.xlim(min(x) - margin, max(x) + margin)
    # plt.ylim(min(y) - margin, max(y) + margin)
    


    # print(separating_axis_theorem(a_vertices, b_vertices))
    # print(separating_axis_theorem(a_vertices, c_vertices))
    print(separating_axis_theorem(b_vertices, c_vertices))
    plt.show()

if __name__ == "__main__":
    main()
