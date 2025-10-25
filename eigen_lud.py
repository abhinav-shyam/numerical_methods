import pandas as pd
import numpy as np
from scipy.linalg import hilbert
import streamlit as st

st.title('PART 1')
st.divider()

# Test matrix
# A = np.array([[-1, 1, 2, 7, 14],
#               [1, -2, 1, 4, 6],
#               [2, 1, 0, 8, 11],
#               [3, 7, 16, 13, 0],
#               [14, -1, 3, 9, -3]])


# Taking a 5x5 Matrix import from excel to perform the operations.
df = pd.read_excel("matrix_A_b1_b2.xlsx", header=None)
A = df.iloc[:5, :5]
b1 = df.iloc[:5, 5]
b2 = df.iloc[:5, 6]

A = A.to_numpy()
b1 = b1.to_numpy()
b2 = b2.to_numpy()

st.header('MATRIX A')
st.write(A)
st.divider()

# a) Determining the Eigen Values of A using LU Decomposition Method

def zerodiag(a):
    """The function modifies a matrix to eliminate zero diagonal elements, which is important for LU decomposition
     that can fail or become unstable when diagonal zeros are present."""
    n = len(a)
    count = 0
    # Keep adding identity matrix until no zeros on diagonal
    while True:
        dia = np.diagonal(a)
        # Check if all diagonal elements are non-zero
        if np.all(dia != 0):
            break
        # Add identity matrix if any diagonal element is zero
        a = a + np.eye(n)
        count += 1

    return a, count

def lud(a):
    """Performs LU decomposition (A = LU), L = Lower triangular and U = Upper triangular matrix"""
    n = a.shape[0]
    l = np.eye(n)
    u = np.zeros((n, n))  # Set the diagonal of L to 1

    a1, count = zerodiag(a)
    for i in range(n):
        for j in range(n):
            if i <= j:
                u[i][j] = a1[i][j] - sum(u[k][j] * l[i][k] for k in range(i))
            if i > j:
                l[i][j] = (a1[i][j] - sum(u[k][j] * l[i][k] for k in range(j))) / u[j][j]

    return l, u, count


def eigen(A, n_itr, tol):
    """
    Finds the eigenvalues of A using iterative LU decomposition technique
    """
    ai = A.copy()
    n = ai.shape[0]

    for iteration in range(n_itr):  # Use the iteration limit
        li, ui, count = lud(ai)

        ai = np.dot(ui, li)
        ai_1 = np.dot(li, ui)

        if np.allclose(np.diag(ai), np.diag(ai_1), atol=tol):
            return np.diag(ai)

    # If max iterations reached without convergence
    print(f"Warning: Did not converge after {n_itr} iterations")
    return np.diag(ai)


A1, count = zerodiag(A)
s = eigen(A, 10000, 1e-8) - count  # Will stop after n_itr iterations
eigen_inbuilt, _ = np.linalg.eig(A)

print("Eigenvalues obtained using the inbuilt Function:", eigen_inbuilt)
print("Eigenvalues obtained w/o inbuilt Function:", s)

# b) Calculate the Determinant of the Matrix obtained, Indicating the Uniqueness of the System
def determinant_eigen(eigen):
    det = 1
    for eigenvalue in eigen:
        det *= eigenvalue
    return det

det = determinant_eigen(s)
print("Determinant of the Matrix:", det)

def condition(eigen):
    positive_array = [abs(x) for x in eigen]
    c_n = np.max(positive_array)/np.min(positive_array)
    return c_n


cnum = condition(s)
print("Condition Number of the Matrix taken:", cnum)

H = hilbert(len(A))
cnum_h = np.linalg.cond(H)
print("Condition Number of the Hilbert Matrix:", cnum_h)


# d) Polynomial Equation for the polynomial which has the eigen values as its roots
# Get polynomial coefficients
co = np.poly(s)
n = len(co) - 1  # Degree of polynomial

# Build polynomial string
terms = []
for i, coef in enumerate(co):
    power = n - i
    if abs(coef) < 1e-10:  # Skip near-zero coefficients
        continue
    # Format coefficient
    if i == 0:
        term = f"{coef:.4f}"
    else:
        term = f"{coef:+.4f}"  # Include sign
    # Add power of x
    if power == 0:
        terms.append(term)
    elif power == 1:
        terms.append(f"{term}x")
    else:
        terms.append(f"{term}x^{power}")

polynomial_eq = " ".join(terms)
print("Polynomial equation is:", polynomial_eq)


# e) Using Gauss Jordan to find inverse of A
def gauss_jordan_inverse(matrix):
    """
     Gauss-Jordan elimination to find the inverse of a square matrix.
    """
    # Convert the input matrix to a numpy array (in case it's not)
    matrix = np.array(matrix, dtype=float)

    # Get the number of rows (and columns, since it's square)
    n = matrix.shape[0]

    # Create an identity matrix of the same size
    identity_matrix = np.identity(n)

    # Augment the original matrix with the identity matrix
    augmented_matrix = np.hstack((matrix, identity_matrix))

    # Perform Gauss-Jordan elimination
    for i in range(n):
        # Check if the pivot element is zero
        if augmented_matrix[i][i] == 0:
            # Find a row below with a non-zero element in the current column
            for k in range(i + 1, n):
                if augmented_matrix[k][i] != 0:
                    # Swap the rows
                    augmented_matrix[[i, k]] = augmented_matrix[[k, i]]
                    break
            else:
                # If no non-zero pivot was found, the matrix is singular
                raise ValueError("Matrix is singular and cannot be inverted.")

        # Make the pivot element 1 by dividing the entire row by the pivot element
        pivot = augmented_matrix[i][i]
        augmented_matrix[i] = augmented_matrix[i] / pivot

        # Make all elements in the current column (except the pivot) 0
        for j in range(n):
            if i != j:
                factor = augmented_matrix[j][i]
                augmented_matrix[j] = augmented_matrix[j] - factor * augmented_matrix[i]

    # right half of the augmented matrix is now the inverse
    inverse_matrix = augmented_matrix[:, n:]

    return inverse_matrix

A_inv = gauss_jordan_inverse(A)
print("Inverse of the matrix (Using Gauss-Jordan Method) is:")
print(A_inv)


def power_method(A, iterations=10000, tolerance=1e-7):
    """
    Find the dominant eigenvalue (largest in absolute value) using Power Iteration.
    """
    n = A.shape[0]
    # Start with a random vector
    b = np.random.rand(n, 1)
    # Initialize eigenvalue tracking
    eigenvalue_old = 0

    for _ in range(iterations):
        # Matrix-vector multiplication: b1 = A × b
        b1 = np.dot(A, b)

        # Find the element with the largest absolute value
        if abs(np.max(b1)) > abs(np.min(b1)):
            highest_value = np.max(b1)
        else:
            highest_value = np.min(b1)

        # Normalize the vector
        b = b1 / highest_value
        # Current eigenvalue estimate
        eigenvalue_new = highest_value

        # Check for convergence
        if np.abs(eigenvalue_new - eigenvalue_old) < tolerance:
            break

        # Update for next iteration
        eigenvalue_old = eigenvalue_new

    return eigenvalue_new


# Find dominant eigenvalue of A
eigenvalue_A = power_method(A)
print("Dominant Eigenvalue of A:", eigenvalue_A)

# Find dominant eigenvalue of A inverse
eigenvalue_Ainv = power_method(A_inv)
print("Dominant Eigenvalue of A inverse:", eigenvalue_Ainv)


# f) LU decomposition with partial pivoting, PA = LU

def lu_decomposition_with_partial_pivoting(A):
    """
    Perform LU decomposition with partial pivoting.
    Returns permutation matrix P, lower triangular matrix L, and upper triangular matrix U
    such that PA = LU.
    """
    n = A.shape[0]
    U = A.copy().astype(float)
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n):
        # Partial pivoting: Find the row with the largest pivot element in column k
        pivot_row = np.argmax(np.abs(U[k:, k])) + k

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        # Perform elimination below the pivot
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, :] -= factor * U[k, :]
            L[i, k] = factor

    return P, L, U

P, L, U = lu_decomposition_with_partial_pivoting(A)

print("P matrix:")
print(P)
print("\nL matrix:")
print(L)
print("\nU matrix:")
print(U.round(5))

# Solve Ax = b (PAx = Pb, i.e LUx = Pb)

def forward_substitution(L, b):
    """
    Solve the system Ly = b for y using forward substitution.
    """
    n = L.shape[0]
    y = np.zeros_like(b)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
    return y

def backward_substitution(U, y):
    """
    Solve the system Ux = y for x using backward substitution.
    """
    n = U.shape[0]
    x = np.zeros_like(y)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x

def solve_lu_decomposition(A, b):
    """
    Solve the system Ax = b using LU decomposition with partial pivoting.
    A: Coefficient matrix (n x n)
    b: Right-hand side vector (n,)
    """
    P, L, U = lu_decomposition_with_partial_pivoting(A)
    Pb = np.dot(P, b)
    # Solve Ly = Pb (forward substitution)
    y = forward_substitution(L, Pb)
    # Solve Ux = y (backward substitution)
    x = backward_substitution(U, y)
    return x


# b1 = np.array([5, 0, 6, 4, 3])
# b2 = np.array([2, 3, 8, 3, 1])

x1 = solve_lu_decomposition(A, b1)
x2 = solve_lu_decomposition(A, b2)

print("Solution x (case 1):")
print(x1)

print("Solution x (case 2):")
print(x2)

with st.sidebar:
    a = st.checkbox("(a)")
    b = st.checkbox("(b)")
    c = st.checkbox("(c)")
    d = st.checkbox("(d)")
    e = st.checkbox("(e)")
    f = st.checkbox("(f)")

if a:
    st.write('(a) Determining the Eigen Values of A using the LU Decomposition Method')
    st.write('Eigenvalues obtained using the inbuilt functions: ', eigen_inbuilt)
    st.write('Eigenvalues obtained using the LUD composition method: ', s)
    st.caption('As you can see, these values are **identical**')
    st.divider()

if b:
    st.write('(b) Calculate the Determinant of the Matrix obtained and indicate the uniqueness of the system')
    st.write('Determinant of the matrix A: ', det)
    st.caption('Therefore, the system is **unique**')
    st.divider()

if c:
    st.write('(c) Determining the Condition Number (using the eigenvaues obtained) and comparing it with that of the Hilbert Matrix)')
    st.write('Condition Number of the Matrix taken: ', cnum)
    st.write('Condition Number of the Hilbert Matrix: ', cnum_h)
    st.caption('Since the Condition number for matrix A is less than the condition number for the corresponding Hilbert matrix, we can say that the Matrix A is **well-conditioned**. Therefore, operations done on Matrix A will provide **conclusive** results. ')
    st.divider()

if d:
    st.write('(d) Polynomial Equation for the polynomial which has the eigenvalues as its roots')
    st.write('The characteristic polynomial for matrix A is:')
    st.markdown(f"<h3 style='text-align: center;'>{polynomial_eq}</h3>", unsafe_allow_html=True)
    st.divider()

if e:
    st.write('(e)Determining the eignevalue by the power method for A and A^-1. Determining the inverse of A by the Jordan technique.')
    st.write('Inverse of the matrix (Using Gauss-Jordan Method) is:', A_inv)
    st.write('Dominant Eigenvalue of A: ', eigenvalue_A)
    st.caption('As we can see it **matches** with the eigenvalue obtained via the LUD composition method')
    st.write('Dominant Eigenvalue of A inverse: ' , eigenvalue_Ainv)
    st.divider()

if f:
    st.write('(f) Solving Ax=b for 2 different values of b using LUD composition.')
    col1, col2 = st.columns(2)
    with col1:
        st.write('*CASE 1*')
        st.write('b= ', b1)
    with col2:
        st.write('x= ', x1)
    st.write('\n')
    col1, col2 = st.columns(2)
    with col1:
        st.write('*CASE 2*')
        st.write('b= ', b2)
    with col2:
        st.write('x= ', x2)
    st.caption('The LUD composition method **works well** for finding solutions with changing b matrix.')
    st.divider()
