@page tutorial_vectors Vectors and Matrices

@brief Vectors, the dot product, and matrices as machines that move vectors.

[TOC]

@section tutorial_vectors_vector What is a vector?

It depends on who you ask:

- For a **physicist**, a vector is an arrow with a length and a direction.
- For a **computer scientist**, it is a list of numbers.
- For a **mathematician**, it is an element of a set that satisfies 8 axioms. Briefly, the axioms say
  that vectors are *linear*: they can be added to each other and multiplied by numbers, and the usual
  rules of calculation hold.

Arrows and lists of numbers satisfy the axioms, so all three can talk about the same thing. The list @f$ (3, 2) @f$ is the arrow that goes 3 steps
to the right and 2 steps up. We write a vector as a column, with an arrow above its name:

@f[
\vec{a} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \qquad
\vec{b} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \qquad
\vec{c} = \begin{bmatrix} -3 \\ 2 \\ 5 \end{bmatrix}.
@f]

The numbers are the **components** of the vector. @f$ \vec{a} @f$ has two components, so it lies in
the plane; @f$ \vec{c} @f$ has three, so it lies in space. A list of 100 numbers is a vector too. We
cannot draw it, but we can calculate with it in exactly the same way.

Three vectors of the plane have their own names: the two **unit vectors** along the axes, and the
**zero vector**.

@f[
\vec{e}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \qquad
\vec{e}_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \qquad
\vec{0} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}.
@f]

@section tutorial_vectors_operations Adding, stretching and measuring

Vectors are added component by component. Multiplying by a number multiplies every component, which
makes the arrow longer or shorter. A negative number also turns it around.

@f[
\begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 3 \\ -1 \end{bmatrix}
= \begin{bmatrix} 4 \\ 1 \end{bmatrix}, \qquad
2 \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}, \qquad
-1 \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} -1 \\ -2 \end{bmatrix}.
@f]

The **length** of a vector comes from the Pythagorean theorem. It is written with double bars:

@f[
\lVert \vec{v} \rVert = \sqrt{v_1^2 + v_2^2 + \dots + v_n^2}, \qquad
\left\lVert \begin{bmatrix} 3 \\ 4 \end{bmatrix} \right\rVert = \sqrt{9 + 16} = 5.
@f]

A vector of length 1 is a **unit vector**. Any vector except @f$ \vec{0} @f$ becomes one when we
divide it by its length. For example, @f$ (3, 4) @f$ becomes @f$ (0.6, 0.8) @f$, which points in the
same direction.

@section tutorial_vectors_dot The dot product

The **dot product** multiplies two vectors with the same number of components, and gives one
*number*. Multiply the matching components and add up the results:

@f[ \vec{a} \cdot \vec{b} = a_1 b_1 + a_2 b_2 + \dots + a_n b_n. @f]

For example:

@f[
\begin{bmatrix} 2 \\ 3 \end{bmatrix} \cdot \begin{bmatrix} 4 \\ -1 \end{bmatrix}
= 2 \cdot 4 + 3 \cdot (-1) = 8 - 3 = 5.
@f]

It can be shown that the same number also tells the angle @f$ \varphi @f$ between the two arrows:

@f[ \vec{a} \cdot \vec{b} = \lVert \vec{a} \rVert \, \lVert \vec{b} \rVert \cos \varphi. @f]

The lengths are positive, so the sign of the dot product is the sign of the cosine:

@image html tutorial-dot-product.svg "The sign of the dot product tells whether the angle is acute, right or obtuse."

The middle case matters most for us: **the dot product of two perpendicular vectors is zero**.

@subsection tutorial_vectors_rule A dot product can test a rule

Take the rule "the third number is the sum of the first two", @f$ x_1 + x_2 = x_3 @f$. Move
everything to one side:

@f[
x_1 + x_2 - x_3 = 0, \qquad \text{that is,} \qquad
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} \cdot
\begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = 0.
@f]

So the vector @f$ (1, 1, -1) @f$ *is* the rule. To test three numbers, take their dot product with
it:

- @f$ (2, 3, 5) @f$ gives @f$ 2 + 3 - 5 = 0 @f$: the rule holds.
- @f$ (2, 3, 6) @f$ gives @f$ 2 + 3 - 6 = -1 @f$: the rule is broken, but not by much.
- @f$ (2, 3, 50) @f$ gives @f$ -45 @f$: the rule is badly broken.

This is the main idea of the whole method. The rest is about *finding* the vector when nobody tells
us the rule.

@section tutorial_vectors_matrix What is a matrix?

A **matrix** is a table of numbers with rows and columns. This one has 2 rows and 3 columns, so it is
a @f$ 2 \times 3 @f$ matrix:

@f[ A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}. @f]

The number in row @f$ i @f$ and column @f$ j @f$ is written @f$ A_{ij} @f$, so here
@f$ A_{12} = 2 @f$ and @f$ A_{21} = 4 @f$.

A matrix with as many rows as columns is a **square** matrix. A square matrix is **symmetric** if it
does not change when it is mirrored across the diagonal that starts in the top left corner, so
@f$ A_{ij} = A_{ji} @f$. The first of these is symmetric, the second is not:

@f[
\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}, \qquad
\begin{bmatrix} 1 & 2 \\ 5 & 3 \end{bmatrix}.
@f]

@section tutorial_vectors_product Multiplying a matrix by a vector

Take the dot product of **each row** of the matrix with the vector. Every row gives one component of
the result:

@f[
\begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix} \begin{bmatrix} 2 \\ 1 \end{bmatrix}
= \begin{bmatrix} 1 \cdot 2 + 2 \cdot 1 \\ 3 \cdot 2 + 4 \cdot 1 \\ 5 \cdot 2 + 6 \cdot 1 \end{bmatrix}
= \begin{bmatrix} 4 \\ 10 \\ 16 \end{bmatrix}.
@f]

The rows must be as long as the vector, otherwise the product does not exist.

With this we can test a rule many times at once. Write one triple of numbers into each row, and
multiply by the vector of the rule:

@f[
\begin{bmatrix} 1 & 1 & 2 \\ 1 & 2 & 3 \\ 2 & 3 & 5 \end{bmatrix}
\begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix}
= \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}.
@f]

All three rows obey the rule @f$ x_1 + x_2 = x_3 @f$, so the result is the zero vector.

@section tutorial_vectors_transformations Matrices move vectors

Multiplying by a square matrix turns every vector of the plane into another vector of the plane. The
matrix is a machine: an arrow goes in, and another arrow comes out. Four simple machines:

| Name | Matrix | What it does |
| --- | --- | --- |
| Stretching | @f$ \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} @f$ | Doubles the length of every vector |
| Rotation | @f$ \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} @f$ | Turns every vector by 90° counterclockwise |
| Reflection | @f$ \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix} @f$ | Mirrors every vector across the horizontal axis |
| Projection | @f$ \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} @f$ | Flattens every vector onto the horizontal axis |

@image html tutorial-transformations.svg "The letter F and the vectors (1, 0), in blue, and (0, 1), in red, after each transformation. The projection sends the red vector to zero."

There is a quick way to read a matrix: its first column is where @f$ \vec{e}_1 @f$ goes, and its
second column is where @f$ \vec{e}_2 @f$ goes. Check it with the rotation:

@f[
\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix}
= \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} -1 \\ 0 \end{bmatrix}.
@f]

These transformations are called **linear**: they keep straight lines straight and leave the origin
in place. Every linear transformation can be written as a matrix.

@section tutorial_vectors_matmul Multiplying two matrices

To multiply @f$ A @f$ by @f$ B @f$, multiply @f$ A @f$ by each **column** of @f$ B @f$, and write the
results next to each other. So the number in row @f$ i @f$ and column @f$ j @f$ of the result is the
dot product of row @f$ i @f$ of @f$ A @f$ and column @f$ j @f$ of @f$ B @f$:

@f[
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}
= \begin{bmatrix}
1 \cdot 2 + 2 \cdot 1 & 1 \cdot 0 + 2 \cdot 2 \\
3 \cdot 2 + 4 \cdot 1 & 3 \cdot 0 + 4 \cdot 2
\end{bmatrix}
= \begin{bmatrix} 4 & 4 \\ 10 & 8 \end{bmatrix}.
@f]

The first matrix must have as many columns as the second has rows, because the rows of @f$ A @f$ and
the columns of @f$ B @f$ have to be equally long. <b>An @f$ m \times n @f$ matrix times an
@f$ n \times k @f$ matrix is an @f$ m \times k @f$ matrix.</b> To see it, draw @f$ A @f$ to the left of
the result and @f$ B @f$ above it:

@image html tutorial-matrix-product.svg "The result fills the corner: it has as many rows as A and as many columns as B. Its dark cell is the dot product of the dark row of A and the dark column of B."

In the example, a @f$ 2 \times 2 @f$ matrix times a @f$ 2 \times 2 @f$ matrix is again
@f$ 2 \times 2 @f$. A @f$ 2 \times 3 @f$ matrix times a @f$ 3 \times 4 @f$ matrix, as in the figure, is
@f$ 2 \times 4 @f$. A @f$ 2 \times 3 @f$ matrix cannot be multiplied by another @f$ 2 \times 3 @f$
matrix.

If the rows of @f$ A @f$ are pieces of a time series, and the columns of @f$ B @f$ are rules, then
@f$ A B @f$ tests **every piece against every rule** in one multiplication. That is how the method
uses it.

@warning The order matters. In general @f$ A B @f$ and @f$ B A @f$ are different, and often only one
of them exists.

@section tutorial_vectors_exercises Exercises

1. Calculate the two dot products. Is the angle acute, right or obtuse?

   @f[ \begin{bmatrix} 1 \\ -2 \\ 3 \end{bmatrix} \cdot \begin{bmatrix} 4 \\ 0 \\ -1 \end{bmatrix}, \qquad \begin{bmatrix} 2 \\ 1 \end{bmatrix} \cdot \begin{bmatrix} -1 \\ 2 \end{bmatrix}. @f]

2. Where do the four transformations above send the vector @f$ (1, 1) @f$?

3. Multiply the vector @f$ (1, 1) @f$ by each matrix. What is interesting about the results?

   @f[ M_1 = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}, \qquad M_2 = \begin{bmatrix} -2 & -2 \\ -2 & -2 \end{bmatrix}, \qquad M_3 = \begin{bmatrix} 1 & -1 \\ 2 & -2 \end{bmatrix}. @f]

4. Calculate the product of the two matrices.

   @f[ \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} @f]

5. Which vector describes the rule "the third number is twice the second minus the first"? Test it on
   @f$ (4, 7, 10) @f$.

@section tutorial_vectors_solutions Solutions

1. The first is @f$ 4 + 0 - 3 = 1 @f$. It is positive, so the angle is acute. The second is
   @f$ -2 + 2 = 0 @f$, so the vectors are perpendicular.

2. Stretching gives @f$ (2, 2) @f$, rotation @f$ (-1, 1) @f$, reflection @f$ (1, -1) @f$ and
   projection @f$ (1, 0) @f$.

3. The results are @f$ (2, 2) @f$, @f$ (-4, -4) @f$ and @f$ (0, 0) @f$. Each is a multiple of the
   original vector: 2 times, −4 times and 0 times. The next page is about such vectors.

4. The result is a @f$ 2 \times 2 @f$ matrix:

   @f[ \begin{bmatrix} 4 & 5 \\ 10 & 11 \end{bmatrix}. @f]

5. The rule is @f$ x_3 = 2 x_2 - x_1 @f$, or @f$ x_1 - 2 x_2 + x_3 = 0 @f$, so the vector is
   @f$ (1, -2, 1) @f$. The test gives @f$ 4 - 14 + 10 = 0 @f$, so the rule holds. It holds for any
   three numbers that grow by equal steps.

Next: @ref tutorial_eigenvectors.
