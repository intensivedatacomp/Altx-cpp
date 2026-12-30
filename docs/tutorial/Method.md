@page tutorial_method The Method Step by Step

@brief Adaptive Law-Based Transformation worked through by hand on series of five numbers, then with
all its parameters.

This page builds on @ref tutorial_vectors and @ref tutorial_eigenvectors.

[TOC]

@section tutorial_method_task The task

We have one example of each of two classes, and a new series:

| Series | Class |
| --- | --- |
| @f$ a = [1, 1, 2, 3, 5] @f$ | a |
| @f$ b = [2, 1, 5, 7, 17] @f$ | b |
| @f$ x = [2, 3, 5, 8, 13] @f$ | unknown |

Which class does @f$ x @f$ belong to? You may have noticed that in @f$ a @f$ every number is the sum
of the two before it. In @f$ b @f$ the rule is harder to see: every number is the one before it plus
*twice* the one before that, such as @f$ 17 = 7 + 2 \cdot 5 @f$. The method knows none of this. It
has to find the rules from the numbers.

The goal of the transformation is to **assign numbers to each instance, one for each class**. The
number tells how badly the instance fits the class, so the instance belongs to the class with the
**smaller** number. If all goes well, the result looks like this:

| Instance | Number for class a | Number for class b | Belongs to |
| --- | --- | --- | --- |
| 1st series of class a | **0.2** | 3 | a |
| 2nd series of class a | **0.03** | 5 | a |
| 3rd series of class a | **0.1** | 7 | a |
| 1st series of class b | 4 | **0.1** | b |
| 2nd series of class b | 6 | **0.15** | b |
| 3rd series of class b | 2 | **0.3** | b |
| The unknown @f$ x @f$ | ? | ? | ? |

The numbers in this table are made up. We will calculate the two in its last row.

The method has two phases. **Training** finds the laws of each class. **Transformation** measures how well a
new series obeys them.

@section tutorial_method_training Training: finding the laws

@subsection tutorial_method_embedding Step 1: from a series to matrices

Cut the series into overlapping pieces of three numbers, called **windows**. From @f$ a @f$ we get

@f[ [1, 1, 2], \qquad [1, 2, 3], \qquad [2, 3, 5]. @f]

Write each window into a @f$ 2 \times 2 @f$ matrix: the first two numbers go into the first row, and
the last two into the second row.

@f[
[x_0, x_1, x_2] \;\longrightarrow\; \begin{bmatrix} x_0 & x_1 \\ x_1 & x_2 \end{bmatrix}
\qquad \text{gives} \qquad
\begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad
\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}, \quad
\begin{bmatrix} 2 & 3 \\ 3 & 5 \end{bmatrix}.
@f]

This is called **embedding**. The middle number appears twice, so the matrix is always symmetric, and
a symmetric matrix always has real eigenvalues. Each row is a small piece of the series, one step
later than the row above it.

@subsection tutorial_method_laws Step 2: from matrices to laws

A law should be a vector that gives nearly zero with every row of the matrix. As we saw on the
previous page, the best one is the eigenvector whose eigenvalue is smallest in absolute value. For
the three matrices these are

| Matrix | Eigenvalues | Law |
| --- | --- | --- |
| @f$ \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix} @f$ | **0.382** and 2.618 | @f$ (0.8507, -0.5257) @f$ |
| @f$ \begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix} @f$ | **−0.236** and 4.236 | @f$ (0.8507, -0.5257) @f$ |
| @f$ \begin{bmatrix} 2 & 3 \\ 3 & 5 \end{bmatrix} @f$ | **0.146** and 6.854 | @f$ (0.8507, -0.5257) @f$ |

What does this law say? If
@f$ 0.8507 \, x_0 - 0.5257 \, x_1 \approx 0 @f$, then

@f[ x_1 \approx \frac{0.8507}{0.5257} \, x_0 \approx 1.618 \, x_0. @f]

Each number is about 1.618 times the one before it. This is the golden ratio, and the numbers of the
Fibonacci sequence really do grow roughly this way. Nobody told the method about it.

But this is **not the exact rule**. A law of two numbers connects only two neighbors, while our rule,
"the sum of the two before it", connects three. So the law can hold only approximately, and none of
the eigenvalues is exactly 0. Longer laws will fix this [below](@ref tutorial_method_longer).

We do the same with @f$ b @f$, and collect the laws of each class into the columns of a matrix:

@f[
L_a = \begin{bmatrix} 0.8507 & 0.8507 & 0.8507 \\ -0.5257 & -0.5257 & -0.5257 \end{bmatrix}, \qquad
L_b = \begin{bmatrix} 0.9571 & 0.8702 & 0.9085 \\ -0.2898 & -0.4927 & -0.4179 \end{bmatrix}.
@f]

The laws of @f$ b @f$ even differ from each other. That those of @f$ a @f$ agree is a peculiarity of the
Fibonacci rule, explained in @ref tutorial_examples. Training is now finished. The laws are all we keep.

@section tutorial_method_transformation Transformation: testing a new series

@subsection tutorial_method_rows Step 3: cut up the new series

A law has two numbers, so we need pieces of two numbers. Write all neighboring pairs of
@f$ x = [2, 3, 5, 8, 13] @f$ into the rows of a matrix:

@f[ E = \begin{bmatrix} 2 & 3 \\ 3 & 5 \\ 5 & 8 \\ 8 & 13 \end{bmatrix}. @f]

@subsection tutorial_method_projection Step 4: test every piece against every law

One matrix multiplication for each class does all the tests. Every row of the result is a piece of
the series, and every column is a law:

@f[
E L_a = \begin{bmatrix}
0.124 & 0.124 & 0.124 \\ -0.077 & -0.077 & -0.077 \\ 0.047 & 0.047 & 0.047 \\ -0.029 & -0.029 & -0.029
\end{bmatrix}, \qquad
E L_b = \begin{bmatrix}
1.045 & 0.262 & 0.564 \\ 1.422 & 0.147 & 0.636 \\ 2.467 & 0.409 & 1.200 \\ 3.890 & 0.557 & 1.836
\end{bmatrix}.
@f]

The laws of class a give numbers close to zero, those of class b do not.

@subsection tutorial_method_features Step 5: from a table to a few numbers

Square every number, so that −0.077 and 0.077 count the same and large misses count more. Then take
the average of each table. We get one number for each class, called a **feature**:

| Feature | Value for @f$ x @f$ |
| --- | --- |
| Class a | 0.006 |
| Class b | 2.536 |

**The smaller the number, the better the series obeys the laws of the class.** So @f$ x @f$ belongs to
class a, and indeed, in @f$ x @f$ every number is the sum of the two before it.

@section tutorial_method_longer Longer laws

The rule of class b connects *three* neighboring numbers, so let us look for laws of length 3. For a
@f$ 3 \times 3 @f$ matrix each row starts one number later, and five numbers fill it exactly:

@f[
S_a = \begin{bmatrix} 1 & 1 & 2 \\ 1 & 2 & 3 \\ 2 & 3 & 5 \end{bmatrix}, \qquad
S_b = \begin{bmatrix} 2 & 1 & 5 \\ 1 & 5 & 7 \\ 5 & 7 & 17 \end{bmatrix}.
@f]

Both have an eigenvalue of exactly 0. Their eigenvectors, before dividing by the length, are

@f[
\vec{v}_a = \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix}, \qquad
\vec{v}_b = \begin{bmatrix} 2 \\ 1 \\ -1 \end{bmatrix}.
@f]

You can check with three dot products each that @f$ S_a \vec{v}_a = \vec{0} @f$ and
@f$ S_b \vec{v}_b = \vec{0} @f$. Read as equations, they are precisely the two rules:

@f[
x_0 + x_1 - x_2 = 0 \;\Rightarrow\; x_2 = x_1 + x_0, \qquad
2 x_0 + x_1 - x_2 = 0 \;\Rightarrow\; x_2 = x_1 + 2 x_0.
@f]

The method has found both rules **exactly**, from five numbers each. The lengths of the vectors are
@f$ \sqrt{3} @f$ and @f$ \sqrt{6} @f$, so the laws themselves are
@f$ \vec{v}_a / \sqrt{3} @f$ and @f$ \vec{v}_b / \sqrt{6} @f$.

@section tutorial_method_parameters The parameters r, l and k

So far the windows were made of neighboring numbers. Real measurements often change slowly, and then
neighbors are almost equal and say little. The method has three parameters for this:

- @f$ r @f$ is the **length of the window**.
- @f$ l @f$ is the **length of a law**, so the matrix is @f$ l \times l @f$. It needs
  @f$ 2l - 1 @f$ numbers, which are taken from the window at equal distances.
- @f$ k @f$ is **how far the window moves** each time.

The distance between the numbers that are used is

@f[ s = \frac{r - 1}{2l - 2}, @f]

which must be a whole number. For example, @f$ r = 5 @f$ and @f$ l = 2 @f$ give @f$ s = 2 @f$, so
every second number is used:

@image html tutorial-windows.svg "The windows of a series of ten numbers for r = 5, l = 2, k = 1."

With @f$ r = 7 @f$, @f$ l = 2 @f$ and @f$ k = 2 @f$, the distance is 3, and the windows start at the
first and at the third number. In general, a series of @f$ N @f$ numbers has
@f$ (N - r) / k + 1 @f$ windows, rounded down. When a new series is transformed, its rows are taken
with the same distance @f$ s @f$ and the same step @f$ k @f$.

In the first example we used @f$ (r, l, k) = (3, 2, 1) @f$, and for the longer laws
@f$ (5, 3, 1) @f$. The method can use several triplets at once. A short window sees fast changes and a
long one sees slow changes, so together they describe the series better.

@section tutorial_method_real From the example to real data

Real data differ from our example in a few ways:

- **There are many training series and many laws.** A class can have hundreds of thousands of laws,
  and a series may obey only some of them, just as not every moment of a heartbeat looks the same.
  A plain average would be spoiled by the laws that do not fit. So for each row we take a
  **quantile** of the squared values over the laws of the class. The 5% quantile is a value that 5% of
  the numbers do not exceed, so it tells how well the best-fitting laws do.
- **The rows are then summarized** by a statistic, for example their average or their variance, which
  tells how much they vary. In our example, using the 50% quantile, which is the median, for class b
  gives the rows 0.318, 0.405, 1.439 and 3.371, and their average is 1.383.
- **An instance can have several channels**, such as the three directions of an accelerometer. Every
  channel has its own laws.
- **The class is not always the one with the smallest feature.** There is one feature for each
  combination of triplet, class, statistic and channel. A separate program, called a classifier,
  learns from the training data how to decide from all of them.
- **Real data are noisy**, so the smallest eigenvalue is never exactly 0, and the laws hold only
  approximately.

@note In some descriptions, including the slides of the camp, every row of @f$ E @f$ is divided by its
length before the multiplication, so that large and small numbers count equally. That changes the
features: our example would give 0.00035 for class a and 0.029 for class b. The comparison is the
same. The `transform` function of the Python package and this program do not divide.

The [main page](@ref mainpage_method) has a short summary of the method, and altx::algo is the part of
the program that cuts up the series.

@section tutorial_method_exercises Exercises

1. Which class does @f$ x = [3, -1, 5, 3, 13] @f$ belong to? Use the laws of length 3.

2. Do the same for @f$ x = [2, 3, 5, 8, 13] @f$. What are the two features?

3. Let @f$ z = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] @f$ and @f$ (r, l, k) = (5, 2, 2) @f$. Which numbers
   does each window use?

4. In the series @f$ [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] @f$ the first window uses 10, 40 and
   70, and the second and last one uses 40, 70 and 100. What are @f$ r @f$, @f$ l @f$ and @f$ k @f$?

5. Is @f$ (r, l) = (6, 3) @f$ allowed? What is the shortest window for @f$ l = 3 @f$?

@section tutorial_method_solutions Solutions

1. The rows are @f$ (3, -1, 5) @f$, @f$ (-1, 5, 3) @f$ and @f$ (5, 3, 13) @f$. Their dot products
   with @f$ (1, 1, -1) @f$ are −3, 1 and −5. Squaring them, dividing by 3 for the length of the
   vector, and averaging gives @f$ (9 + 1 + 25) / 3 / 3 \approx 3.89 @f$. With @f$ (2, 1, -1) @f$ all
   three are 0, so the feature is 0. The series belongs to **class b**.

2. For class a all three dot products are 0, so the feature is 0. For class b they are 2, 3 and 5, so
   it is @f$ (4 + 9 + 25) / 6 / 3 \approx 2.11 @f$. The series belongs to **class a**, as before.

3. The distance is @f$ s = 4 / 2 = 2 @f$. The windows use 1, 3, 5, then 3, 5, 7, then 5, 7, 9.

4. The window spans 7 numbers, so @f$ r = 7 @f$. It uses @f$ 2l - 1 = 3 @f$ numbers, so
   @f$ l = 2 @f$. The second window starts three numbers later, so @f$ k = 3 @f$.

5. No, because @f$ s = 5 / 4 @f$ is not a whole number. The shortest window has @f$ s = 1 @f$, so
   @f$ r = 2l - 1 = 5 @f$.

Next: @ref tutorial_examples.
