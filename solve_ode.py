import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols
import streamlit as st
from eigen_lud import (lu_decomposition_with_partial_pivoting,
                       forward_substitution, backward_substitution, solve_lu_decomposition)

# ANALYTICAL SOLUTION
y = symbols('y')
P = symbols('P')
u = y * (1 + P / 2 - (P * y) / 2)
P_array = [-4, 0, 2, 5, 10]

def plot_analytical_solution():
    plt.figure(figsize=(7, 5))

    y_val = np.linspace(0, 1, 100)

    for P_val in P_array:
        u_val = y_val * (1 + P_val / 2 - (P_val * y_val) / 2)
        plt.plot(u_val, y_val, label=f'P = {P_val}')

    plt.xlabel('u')
    plt.ylabel('y')
    plt.title('Analytical Solution')
    plt.legend()
    plt.grid(True)

    return plt.gcf()


# CONVERTING BVP INTO IVP USING SHOOTING METHOD AND FINDING THE OPTIMAL ASSUMPTION FOR U'(0) USING EXPLICIT EULER
def eeshooting(u0, ud0, n, P):
    for i in range(n):
        un = u0 + (1 / n) * ud0
        udn = ud0 + (1 / n) * (-1 * P)
        u0 = un
        ud0 = udn

    return un


def test_ee(ud1_1, ud1_2, u1, p):
    un_1 = eeshooting(0, ud1_1, 100, p)
    un_2 = eeshooting(0, ud1_2, 100, p)

    if (un_1 > u1 and un_2 > u1):
        while (un_1 > u1 and un_2 > u1):
            if (ud1_1 < ud1_2):
                ud1_1 = ud1_1 - 10
            else:
                ud1_2 = ud1_2 - 10
            un_1 = eeshooting(0, ud1_1, 100, p)
            un_2 = eeshooting(0, ud1_2, 100, p)


    elif (un_1 < u1 and un_2 < u1):
        while (un_1 < u1 and un_2 < u1):
            if (ud1_1 > ud1_2):
                ud1_1 = ud1_1 + 10
            else:
                ud1_2 = ud1_2 + 10
            un_1 = eeshooting(0, ud1_1, 100, p)
            un_2 = eeshooting(0, ud1_2, 100, p)

    return ud1_1, un_1, ud1_2, un_2


def bisect2ee(ud1_1, ud1_2, u1, p):
    a0, a1, b0, b1 = test_ee(ud1_1, ud1_2, u1, p)

    if (a1 > u1):
        c0 = (a0 + b0) / 2
        c1 = eeshooting(0, c0, 100, p)
        if (np.abs(c1 - u1) < 1e-9):
            return c0, c1
        else:
            if (c1 > u1):
                return bisect2ee(b0, c0, u1, p)
            else:
                return bisect2ee(c0, a0, u1, p)

    elif (b1 > u1):
        c0 = (a0 + b0) / 2
        c1 = eeshooting(0, c0, 100, p)
        if (np.abs(c1 - u1) < 1e-9):
            return c0, c1
        else:
            if (c1 > u1):
                return bisect2ee(a0, c0, u1, p)
            else:
                return bisect2ee(c0, b0, u1, p)


def ee(u0, ud0, n, P):
    u = [u0]
    ud = [ud0]
    for i in range(n):
        un = u0 + (1 / n) * ud0
        udn = ud0 + (1 / n) * (-1 * P)
        u0 = un
        ud0 = udn
        u.append(un)
        ud.append(udn)

    return u, ud


def plot_explicit_euler():
    plt.figure(figsize=(7, 5))
    for p in P_array:
        ud1_1, ud1_2 = 0, 10
        asmp, usls = bisect2ee(ud1_1, ud1_2, 1, p)
        x, y = ee(0, asmp, 100, p)
        l = np.arange(0, 1 + (1 / 100), 1 / 100)
        plt.plot(x, l, label=f"P = {p}")
    plt.xlabel("u")
    plt.ylabel("y")
    plt.title("Explicit Euler")
    plt.legend()
    plt.grid(True)
    # plt.show()

    fig = plt.gcf()
    return fig


# CONVERTING BVP INTO IVP USING SHOOTING METHOD AND FINDING THE OPTIMAL ASSUMPTION FOR U'(0) USING IMPLICIT EULER

def ieshooting(u0, ud0, n, P):
    for i in range(n):
        udn = ud0 + (1 / n) * (-1 * P)
        un = u0 + (1 / n) * udn
        u0 = un
        ud0 = udn

    return un


def test_ie(ud1_1, ud1_2, u1, p):
    un_1 = ieshooting(0, ud1_1, 100, p)
    un_2 = ieshooting(0, ud1_2, 100, p)

    if (un_1 > u1 and un_2 > u1):
        while (un_1 > u1 and un_2 > u1):
            if (ud1_1 < ud1_2):
                ud1_1 = ud1_1 - 10
            else:
                ud1_2 = ud1_2 - 10
            un_1 = ieshooting(0, ud1_1, 100, p)
            un_2 = ieshooting(0, ud1_2, 100, p)

    elif (un_1 < u1 and un_2 < u1):
        while (un_1 < u1 and un_2 < u1):
            if (ud1_1 > ud1_2):
                ud1_1 = ud1_1 + 10
            else:
                ud1_2 = ud1_2 + 10
            un_1 = ieshooting(0, ud1_1, 100, p)
            un_2 = ieshooting(0, ud1_2, 100, p)

    return ud1_1, un_1, ud1_2, un_2


def bisect1ie(ud1_1, ud1_2, u1, p):
    a0, a1, b0, b1 = test_ie(ud1_1, ud1_2, u1, p)
    need = a0 + ((b0 - a0) / (b1 - a1)) * (u1 - a1)
    return need


def bisect2ie(ud1_1, ud1_2, u1, p):
    a0, a1, b0, b1 = test_ie(ud1_1, ud1_2, u1, p)

    if (a1 > u1):
        c0 = (a0 + b0) / 2
        c1 = ieshooting(0, c0, 100, p)
        if (np.abs(c1 - u1) < 1e-9):
            return c0, c1
        else:
            if (c1 > u1):
                return bisect2ie(b0, c0, u1, p)
            else:
                return bisect2ie(c0, a0, u1, p)

    elif (b1 > u1):
        c0 = (a0 + b0) / 2
        c1 = ieshooting(0, c0, 100, p)
        if (np.abs(c1 - u1) < 1e-9):
            return c0, c1
        else:
            if (c1 > u1):
                return bisect2ie(a0, c0, u1, p)
            else:
                return bisect2ie(c0, b0, u1, p)


def ie(u0, ud0, n, P):
    u = [u0]
    ud = [ud0]
    for i in range(n):
        udn = ud0 + (1 / n) * (-1 * P)
        un = u0 + (1 / n) * udn
        u0 = un
        ud0 = udn
        u.append(un)
        ud.append(udn)

    return u, ud


def plot_implicit_euler():
    plt.figure(figsize=(7, 5))
    for p in P_array:
        ud1_1, ud1_2 = 0, 10
        asmp, usls = bisect2ie(ud1_1, ud1_2, 1, p)
        x, y = ie(0, asmp, 100, p)
        l = np.arange(0, 1 + (1 / 100), 1 / 100)
        plt.plot(x, l, label=f"P = {p}")
    plt.xlabel("u")
    plt.ylabel("y")
    plt.title("Implicit Euler")
    plt.legend()
    plt.grid(True)
    # plt.show()

    fig = plt.gcf()
    return fig


# Solving the BVP using Finite Differences
def bvp_fd(P, N, A, b):
    h = 1/(N-1)
    b[0] = 0
    b[N-1] = 1
    A[0, 0] = 1
    A[N-1, N-1] = 1

    #defining A and b matrices to solve for N data-points
    for i in range(1, N - 1):
        A[i, i - 1] = 1
        A[i, i] = -2
        A[i, i + 1] = 1
        b[i] = -P* h**2

    u = solve_lu_decomposition(A,b)

    return u

def plot_finite_difference():
    plt.figure(figsize=(7, 5))
    N = 100
    h = 1 / (N - 1)
    y0 = 0
    yn = 1
    y_val = np.linspace(y0, yn, N)
    A = np.zeros((N, N))
    b = np.zeros(N)
    for i in P_array:
        u = bvp_fd(i, 100, A, b)
        plt.plot(u, y_val, label=f'P = {i}')
    plt.xlabel("u")
    plt.ylabel("y")
    plt.title("Solution of BVP using Finite Differences")
    plt.legend()
    plt.grid(True)
    # plt.show()

    fig = plt.gcf()
    return fig

st.title("PART 2")

st.header("To solve the given ODE using different methods - IVP/BVP")
st.latex(r"\frac{d^2 u}{dy^2} = -P")

st.divider()

methods = ["Analytical Solution", "Finite Differences", "Implicit Euler", "Explicit Euler"]
selected_option = st.select_slider("Pick a method to display y vs u graph", options=methods)

if selected_option == "Analytical Solution":
    st.pyplot(plot_analytical_solution())

elif selected_option == "Finite Differences":
    st.pyplot(plot_finite_difference())

elif selected_option == "Implicit Euler":
    st.pyplot(plot_implicit_euler())

elif selected_option == "Explicit Euler":
    st.pyplot(plot_explicit_euler())
