@page tutorial_eigenvectors Eigenvalues and Eigenvectors

@brief The special directions of a matrix, how to calculate them, and why the one with the smallest
eigenvalue is a rule.

This page builds on @ref tutorial_vectors.

[TOC]

@section tutorial_eigenvectors_definition Vectors that keep their direction

A matrix usually changes both the length and the direction of a vector. A few vectors are special.
Look at what the matrix below does to @f$ (1, 1) @f$ and to @f$ (1, -1) @f$:

@f[
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix}
= \begin{bmatrix} 3 \\ 3 \end{bmatrix} = 3 \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \qquad
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ -1 \end{bmatrix}
= \begin{bmatrix} 1 \\ -1 \end{bmatrix} = 1 \begin{bmatrix} 1 \\ -1 \end{bmatrix}.
@f]

The first became three times longer, the second did not change at all, and both stayed on their own
line. If for a square matrix @f$ A @f$ and a vector @f$ \vec{v} \neq \vec{0} @f$

@f[ A \vec{v} = \lambda \vec{v}, @f]

then @f$ \vec{v} @f$ is an **eigenvector** of @f$ A @f$, and the number @f$ \lambda @f$ (the Greek
letter lambda) is its **eigenvalue**. The word *eigen* is German and means "own".

@image html tutorial-eigenvectors.svg "The matrix above turns the unit circle into an ellipse. The red and the blue vectors stay on their lines: they are eigenvectors, with eigenvalues 3 and 1. The gray vectors turn."

The eigenvalue tells what happens along that direction:

| Eigenvalue | What happens to the eigenvector |
| --- | --- |
| Greater than 1 | It gets longer |
| Between 0 and 1 | It gets shorter |
| **0** | **It becomes the zero vector** |
| Negative | It turns around, and its length changes by the absolute value |

@section tutorial_eigenvectors_properties What is good to know

- **The length of an eigenvector is free.** If @f$ \vec{v} @f$ is an eigenvector, so is
  @f$ 2 \vec{v} @f$ or @f$ -\vec{v} @f$, with the same eigenvalue. Only the line matters. To have
  one answer, we choose the eigenvector of length 1. Even then two remain, @f$ \vec{v} @f$ and
  @f$ -\vec{v} @f$, so a computer may give the opposite sign to yours. Both are right.
- **Not every matrix has real eigenvectors.** A rotation by 90° turns every vector, so nothing stays
  on its line.
- **Symmetric matrices always have them.** A symmetric @f$ n \times n @f$ matrix has @f$ n @f$ real
  eigenvalues, some of which may be equal, and @f$ n @f$ eigenvectors that are perpendicular to each
  other. This is why the method uses symmetric matrices only. The same is true for *Hermitian*
  matrices, the counterpart of symmetric ones among matrices of complex numbers: their eigenvalues
  are real too.
- **In a diagonal matrix they can be read off.** If only the diagonal has nonzero numbers, these are
  the eigenvalues, and the unit vectors along the axes are eigenvectors.

@section tutorial_eigenvectors_calculation Calculating them for a 2 × 2 matrix

For a symmetric @f$ 2 \times 2 @f$ matrix all we need is a quadratic equation. Write
@f$ A \vec{v} = \lambda \vec{v} @f$ row by row for

@f[
A = \begin{bmatrix} a & b \\ b & d \end{bmatrix}, \quad
\vec{v} = \begin{bmatrix} x \\ y \end{bmatrix}: \qquad
\begin{aligned}
a x + b y &= \lambda x \\
b x + d y &= \lambda y
\end{aligned}
\qquad \Longrightarrow \qquad
\begin{aligned}
b y &= (\lambda - a) \, x \\
b x &= (\lambda - d) \, y
\end{aligned}
@f]

Suppose that @f$ b \neq 0 @f$; otherwise the matrix is diagonal and we are done. Then neither
@f$ x @f$ nor @f$ y @f$ can be zero, because the other would be zero as well. Multiply the two
equations on the right and divide by @f$ x y @f$:

@f[ (\lambda - a)(\lambda - d) = b^2. @f]

The two solutions of this equation are the two eigenvalues. The first equation then gives the
direction: choose @f$ x = 1 @f$, so @f$ y = (\lambda - a) / b @f$.

@subsection tutorial_eigenvectors_example An example

Take a matrix that we will meet again on the next page:

@f[ S = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}. @f]

**The eigenvalues.** The equation is @f$ (\lambda - 1)(\lambda - 2) = 1 @f$, which is
@f$ \lambda^2 - 3 \lambda + 1 = 0 @f$. Its solutions are

@f[
\lambda = \frac{3 \pm \sqrt{5}}{2}, \qquad \text{so} \qquad
\lambda_1 \approx 0.382, \quad \lambda_2 \approx 2.618.
@f]

**The eigenvector of the smaller one.** With @f$ x = 1 @f$ we get
@f$ y = (0.382 - 1) / 1 = -0.618 @f$. The length of @f$ (1, -0.618) @f$ is
@f$ \sqrt{1 + 0.382} \approx 1.1756 @f$. Dividing by it gives the unit vector

@f[ \vec{v}_1 \approx \begin{bmatrix} 0.8507 \\ -0.5257 \end{bmatrix}. @f]

**Check.** The two sides should agree:

@f[
S \vec{v}_1 \approx \begin{bmatrix} 0.8507 - 0.5257 \\ 0.8507 - 2 \cdot 0.5257 \end{bmatrix}
= \begin{bmatrix} 0.3250 \\ -0.2007 \end{bmatrix}, \qquad
0.382 \, \vec{v}_1 \approx \begin{bmatrix} 0.3250 \\ -0.2008 \end{bmatrix}.
@f]

They do, up to rounding. Larger matrices are left to computers.

@section tutorial_eigenvectors_smallest The smallest one in absolute value

Which unit vector does a symmetric matrix make the *shortest*? For an eigenvector of length 1 the
answer is easy: the length of @f$ A \vec{v} = \lambda \vec{v} @f$ is @f$ |\lambda| @f$. It can be
shown that no other unit vector does better:

<b>Among all vectors of length 1, @f$ A \vec{v} @f$ is shortest for the eigenvector whose eigenvalue is
smallest in absolute value.</b>

The absolute value matters. With eigenvalues −5 and 2 the answer belongs to 2, because the other
eigenvector becomes five times longer while turning around.

Now remember the previous page, where a rule was a vector, and @f$ A \vec{v} = \vec{0} @f$ meant that
every row of @f$ A @f$ obeys it. If no vector gives exactly zero, the best we can do is the vector
that gets closest to it. So **the eigenvector of the smallest absolute eigenvalue is the rule that
the rows of the matrix obey best**. If that eigenvalue is 0, they obey it exactly.

@note **For the curious: why is it true?** Take the @f$ 2 \times 2 @f$ case. The two unit
eigenvectors @f$ \vec{v}_1, \vec{v}_2 @f$ are perpendicular, so we can use them as axes and write any
unit vector as @f$ \vec{u} = c_1 \vec{v}_1 + c_2 \vec{v}_2 @f$, where @f$ c_1^2 + c_2^2 = 1 @f$. Then
@f$ A \vec{u} = \lambda_1 c_1 \vec{v}_1 + \lambda_2 c_2 \vec{v}_2 @f$, and by the Pythagorean theorem
@f$ \lVert A \vec{u} \rVert^2 = \lambda_1^2 c_1^2 + \lambda_2^2 c_2^2 @f$. This is a weighted average
of @f$ \lambda_1^2 @f$ and @f$ \lambda_2^2 @f$, so it cannot be less than the smaller of them.

@section tutorial_eigenvectors_exercises Exercises

1. Is @f$ (1, 1) @f$ an eigenvector of this matrix? Is @f$ (1, 0) @f$? If so, what is the eigenvalue?

   @f[ \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix} @f]

2. Find both eigenvalues of the matrix in the first exercise with the quadratic equation, and an
   eigenvector for each.

3. Find the eigenvalues of the matrix below. Which one is smallest in absolute value? Calculate its
   unit eigenvector, and compare it with the example on this page.

   @f[ \begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix} @f]

4. The matrix below is the reflection from the previous page. Physicists call it the **Pauli z
   matrix**, and use it to describe the spin of an electron. What are its eigenvalues and
   eigenvectors? Explain the answer without calculating.

   @f[ \sigma_z = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix} @f]

@section tutorial_eigenvectors_solutions Solutions

1. The vector @f$ (1, 1) @f$ becomes @f$ (4, 4) @f$, so it is an eigenvector with eigenvalue 4. The
   vector @f$ (1, 0) @f$ becomes @f$ (3, 1) @f$, which is not a multiple of it, so it is not an
   eigenvector.

2. The equation @f$ (\lambda - 3)^2 = 1 @f$ gives @f$ \lambda = 2 @f$ and @f$ \lambda = 4 @f$. For 2,
   @f$ y = (2 - 3) / 1 = -1 @f$, so the eigenvector is @f$ (1, -1) @f$. For 4, @f$ y = 1 @f$, so it
   is @f$ (1, 1) @f$.

3. The equation @f$ (\lambda - 1)(\lambda - 3) = 4 @f$ is
   @f$ \lambda^2 - 4 \lambda - 1 = 0 @f$, so @f$ \lambda = 2 \pm \sqrt{5} @f$, which is about −0.236
   and 4.236. The smallest in absolute value is −0.236. Then
   @f$ y = (-0.236 - 1) / 2 = -0.618 @f$, the same as in the example, so the unit eigenvector is
   again @f$ (0.8507, -0.5257) @f$. This is no accident, as we will see in @ref tutorial_examples.

4. A mirror leaves the vectors on its own line alone, so @f$ (1, 0) @f$ is an eigenvector with
   eigenvalue 1. It turns around the vectors perpendicular to that line, so @f$ (0, 1) @f$ is one
   with eigenvalue −1. In physics these belong to the two
   possible results of measuring the spin, "up" and "down".

Next: @ref tutorial_method.
