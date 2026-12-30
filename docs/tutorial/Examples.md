@page tutorial_examples Two Examples

@brief Which rules the method finds exactly, what a small error does to the laws, and why a sine wave
has an exact law.

This page builds on @ref tutorial_method.

[TOC]

@section tutorial_examples_recursions Laws and linear recursions

In a **linear recursion** every number is calculated from the few before it, by multiplying each of them
by a fixed number and adding up the results. The two classes of the previous page were like this:

@f[ x_2 = x_1 + x_0, \qquad x_2 = x_1 + 2 x_0. @f]

A law is the same thing in another form. Move everything to one side, and the multipliers become the
components of the vector:

@f[
x_2 = p \, x_1 + q \, x_0 \qquad \Longleftrightarrow \qquad
\begin{bmatrix} x_0 \\ x_1 \\ x_2 \end{bmatrix} \cdot \begin{bmatrix} q \\ p \\ -1 \end{bmatrix} = 0.
@f]

So if a series follows a linear recursion, each row of the matrix @f$ S @f$ gives 0 with this vector.
Then @f$ S \vec{v} = \vec{0} = 0 \, \vec{v} @f$: **the law is an eigenvector with eigenvalue exactly 0**.

@subsection tutorial_examples_exact When is the law exact?

It depends on the length of the law, @f$ l @f$. A recursion that uses the previous @f$ n @f$ numbers
connects @f$ n + 1 @f$ numbers, so:

| Length of the law | What happens |
| --- | --- |
| @f$ l < n + 1 @f$ | The law is too short to express the rule. It is only an approximation. |
| @f$ l = n + 1 @f$ | The law is exact, and it is the rule itself. |
| @f$ l > n + 1 @f$ | The law is exact, but several different vectors give 0, so there is no single answer. |

The middle row assumes that the series has no simpler rule. The series 1, 2, 4, 8, for example, obeys
@f$ x_2 = x_1 + 2 x_0 @f$, but also the shorter @f$ x_1 = 2 x_0 @f$, so for it @f$ l = 2 @f$ is enough.

This is why the first calculation of the previous page, with @f$ l = 2 @f$, was approximate, and the
second, with @f$ l = 3 @f$, was exact: both rules use the previous two numbers. Real data rarely follow
a linear recursion exactly. There the method finds the linear rule that fits each window best.

@note **For the curious: why were the short laws of class a all the same?** With the Fibonacci rule
@f$ x_2 = x_0 + x_1 @f$ the matrix of every window is
@f$ \begin{bmatrix} x_0 & x_1 \\ x_1 & x_0 + x_1 \end{bmatrix}
= x_0 \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} + x_1 \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix} @f$.
The first matrix leaves every vector alone, so the eigenvectors are always those of the second. For
class b the first one would be @f$ \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} @f$, which does not leave
every vector alone, and the law changes from window to window.

@section tutorial_examples_deviation Example 1: a small error in one number

Measurements are never perfect. What happens to the laws if one number is slightly wrong? Take the
recursion @f$ x_2 = x_1 - x_0 @f$, starting from 1 and 3:

@f[ 1, \; 3, \; 2, \; -1, \; -3, \; -2, \; 1, \; 3, \; 2, \; \dots @f]

It repeats after six numbers. The rule is @f$ x_0 - x_1 + x_2 = 0 @f$, so with
@f$ (r, l, k) = (5, 3, 1) @f$ the law of every window is

@f[
\vec{v} = \frac{1}{\sqrt{3}} \begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix}
\approx \begin{bmatrix} 0.577 \\ -0.577 \\ 0.577 \end{bmatrix}.
@f]

Now change the number −3 to @f$ {\color{#d0402b} -2.9} @f$. All five windows contain it:

| Window | Smallest eigenvalue | Law |
| --- | --- | --- |
| @f$ [1, 3, 2, -1, {\color{#d0402b} -2.9}] @f$ | 0.034 | @f$ (0.572, -0.575, 0.586) @f$ |
| @f$ [3, 2, -1, {\color{#d0402b} -2.9}, -2] @f$ | −0.067 | @f$ (0.569, -0.583, 0.580) @f$ |
| @f$ [2, -1, {\color{#d0402b} -2.9}, -2, 1] @f$ | 0.100 | @f$ (0.577, -0.577, 0.577) @f$ |
| @f$ [-1, {\color{#d0402b} -2.9}, -2, 1, 3] @f$ | −0.067 | @f$ (0.583, -0.580, 0.569) @f$ |
| @f$ [{\color{#d0402b} -2.9}, -2, 1, 3, 2] @f$ | 0.034 | @f$ (0.586, -0.572, 0.575) @f$ |

The eigenvalues are not exactly 0 any more, but they are small. **The laws are almost the same as the
normal one**; no component changed by more than 0.01.

The middle window can be checked by hand:

@f[
\begin{bmatrix} 2 & -1 & {\color{#d0402b} -2.9} \\ -1 & {\color{#d0402b} -2.9} & -2 \\ {\color{#d0402b} -2.9} & -2 & 1 \end{bmatrix}
\begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix}
= \begin{bmatrix} 0.1 \\ -0.1 \\ 0.1 \end{bmatrix}
= 0.1 \begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix}.
@f]

The transformation shows the error too. A row that contains the wrong number misses the normal law by
@f$ \pm 0.1 / \sqrt{3} @f$, which is about 0.0033 when squared. All other rows give exactly 0. This is
the idea behind @ref tutorial_anomalies.

@subsection tutorial_examples_condition How small is small?

The error has to be small **compared with the other eigenvalues**. In this example they are about
−4.6 and 4.6, far from 0, so an error of 0.1 cannot confuse them with the smallest one.

The Fibonacci series is more sensitive. In the window @f$ [2, 3, 5, 8, 13] @f$ the eigenvalues are 0,
0.151 and 19.849: the second one is almost 0 too. The reason is that the numbers grow by nearly the same
factor, 1.6, so the simpler rule @f$ x_1 \approx 1.6 \, x_0 @f$ almost holds as well. If 3 is changed to
3.1, the eigenvalues become 0.051, 0.069 and 19.880, and the law becomes
@f$ (0.486, -0.815, 0.316) @f$. This is nothing like the original
@f$ (0.577, 0.577, -0.577) @f$, although the error is the same 0.1. The new vector still gives nearly 0
with the rows, but it is a different rule.

@section tutorial_examples_sine Example 2: the sine wave

Pendulums, sounds and alternating current all lead to sine waves. The formula of a sine wave does not
look like a recursion, yet it has an exact law.

@subsection tutorial_examples_sine_rule The rule

Measure a sine wave at equal steps, so that the angle grows by @f$ \theta @f$ each time:

@image html tutorial-sine.svg "A sine wave measured at every 30°. The rule connects any three neighbors, such as the red ones."

Take three neighbors, with the angles @f$ \alpha - \theta @f$, @f$ \alpha @f$ and
@f$ \alpha + \theta @f$. By the addition formulas

@f[
\begin{aligned}
\sin(\alpha + \theta) &= \sin\alpha \cos\theta + \cos\alpha \sin\theta \\
\sin(\alpha - \theta) &= \sin\alpha \cos\theta - \cos\alpha \sin\theta
\end{aligned}
@f]

Add the two. The last terms cancel:

@f[
\sin(\alpha + \theta) + \sin(\alpha - \theta) = 2 \cos\theta \, \sin\alpha,
\qquad \text{that is,} \qquad x_2 = 2 \cos\theta \; x_1 - x_0.
@f]

This is a linear recursion, and it is exact, not an approximation. The number
@f$ 2 \cos\theta @f$ is fixed, because the step is always the same. So the law is

@f[ \vec{v} \; \text{ is a multiple of } \; \begin{bmatrix} 1 \\ -2 \cos\theta \\ 1 \end{bmatrix}. @f]

It does not depend on where the wave starts or how high it is, only on @f$ \theta @f$, that is, on its
**frequency**. Two waves of different frequency have different laws, so the method can tell them apart.

@subsection tutorial_examples_sine_calculation The calculation

Let @f$ \theta = 30^\circ @f$, so @f$ 2 \cos\theta = \sqrt{3} @f$. The first five values of the sine are exact
numbers that you may know by heart:

@f[ 0, \quad \frac{1}{2}, \quad \frac{\sqrt{3}}{2}, \quad 1, \quad \frac{\sqrt{3}}{2}. @f]

With @f$ (r, l, k) = (5, 3, 1) @f$ they make one matrix. Multiply it by the law:

@f[
\begin{bmatrix}
0 & \frac{1}{2} & \frac{\sqrt{3}}{2} \\
\frac{1}{2} & \frac{\sqrt{3}}{2} & 1 \\
\frac{\sqrt{3}}{2} & 1 & \frac{\sqrt{3}}{2}
\end{bmatrix}
\begin{bmatrix} 1 \\ -\sqrt{3} \\ 1 \end{bmatrix}
= \begin{bmatrix}
0 - \frac{\sqrt{3}}{2} + \frac{\sqrt{3}}{2} \\
\frac{1}{2} - \frac{3}{2} + 1 \\
\frac{\sqrt{3}}{2} - \sqrt{3} + \frac{\sqrt{3}}{2}
\end{bmatrix}
= \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}.
@f]

The eigenvalue is exactly 0. The length of the vector is @f$ \sqrt{1 + 3 + 1} = \sqrt{5} @f$, so the law is
@f$ (1, -\sqrt{3}, 1) / \sqrt{5} \approx (0.447, -0.775, 0.447) @f$. Every other window of the wave gives
the same one.

@subsection tutorial_examples_sine_derivative The law is a derivative

The **derivative** of a function tells how fast it changes. From measured values it can be estimated by
dividing the difference of two neighbors by the step @f$ h @f$ between them. Doing this twice gives the
**second derivative**, which tells how fast the change itself changes:

@f[
\text{first:} \quad \frac{x_1 - x_0}{h}, \qquad
\text{second:} \quad \frac{\frac{x_2 - x_1}{h} - \frac{x_1 - x_0}{h}}{h} = \frac{x_2 - 2 x_1 + x_0}{h^2}.
@f]

The second one contains the vector @f$ (1, -2, 1) @f$, which is almost the law of the sine. To get the
rest, subtract @f$ 2 x_1 @f$ from both sides of @f$ x_2 + x_0 = 2 \cos\theta \; x_1 @f$:

@f[ x_2 - 2 x_1 + x_0 = -(2 - 2 \cos\theta) \, x_1. @f]

In words: **the second derivative of a sine wave is a negative number times the wave itself**. This is
why a weight on a spring moves in a sine wave: the force that pulls it back is proportional to the
distance. If you have learned calculus, you know it as
@f$ (\sin t)'' = -\sin t @f$.

If @f$ \theta @f$ is small and measured in radians, then @f$ 2 - 2 \cos\theta \approx \theta^2 @f$, which is
exactly what calculus predicts. For 30° the two are 0.268 and 0.274. The difference is the error of the
numerical derivative. The law does not have this error, because the method does not assume
@f$ \theta^2 @f$; it finds the right number from the data.

@subsection tutorial_examples_sine_parameters For which parameters is it exact?

The recursion of the sine uses the previous two numbers, so @f$ l = 3 @f$ is the right length.

- With <b>@f$ l = 2 @f$</b> the law is only approximate, and it changes from window to window.
- With <b>@f$ l = 3 @f$</b> the law is exact for any step @f$ k @f$, and for longer windows as well. If the
  numbers used are @f$ s @f$ apart, the angle between them is @f$ s \theta @f$, so the law is
  @f$ (1, -2 \cos s\theta, 1) @f$. The only exception is when @f$ s \theta @f$ is a multiple of 180°. Then
  every measured number is the same up to its sign, and the wave cannot be seen.
- With <b>@f$ l > 3 @f$</b> the eigenvalue is still 0, but the law is not unique.

@section tutorial_examples_table A few exact laws

| Series | Rule | Law, up to its length | @f$ l @f$ |
| --- | --- | --- | --- |
| Constant | @f$ x_1 = x_0 @f$ | @f$ (1, -1) @f$ | 2 |
| Multiplied by @f$ q @f$ each time | @f$ x_1 = q \, x_0 @f$ | @f$ (q, -1) @f$ | 2 |
| Growing by equal steps | @f$ x_2 = 2 x_1 - x_0 @f$ | @f$ (1, -2, 1) @f$ | 3 |
| Fibonacci rule | @f$ x_2 = x_1 + x_0 @f$ | @f$ (1, 1, -1) @f$ | 3 |
| Sine wave | @f$ x_2 = 2 \cos\theta \; x_1 - x_0 @f$ | @f$ (1, -2 \cos\theta, 1) @f$ | 3 |

@section tutorial_examples_exercises Exercises

1. What is the law of a sine wave that is measured at every 90°? Check it on 0, 1, 0, −1, 0.

2. The series of the first example, 1, 3, 2, −1, −3, −2, is a sine wave too. What is
   @f$ \theta @f$?

3. A series follows the rule @f$ x_3 = x_2 - x_1 + x_0 @f$. What is the shortest law that can be exact?
   What is the shortest window?

4. In the first example, change −3 to −2.7 instead of −2.9. What is the smallest eigenvalue of the middle
   window now, and what is its law?

@section tutorial_examples_solutions Solutions

1. Since @f$ \cos 90^\circ = 0 @f$, it is a multiple of @f$ (1, 0, 1) @f$. The rows are @f$ (0, 1, 0) @f$,
   @f$ (1, 0, -1) @f$ and @f$ (0, -1, 0) @f$, and all three dot products are 0.

2. The rule @f$ x_2 = x_1 - x_0 @f$ means @f$ 2 \cos\theta = 1 @f$, so @f$ \theta = 60^\circ @f$. This agrees with
   the series repeating after six numbers, because @f$ 6 \cdot 60^\circ = 360^\circ @f$.

3. The rule connects four numbers, so @f$ l = 4 @f$. The shortest window is @f$ r = 2l - 1 = 7 @f$.

4. The same multiplication gives @f$ 0.3 \, (1, -1, 1) @f$, so the eigenvalue is 0.3. The law of this
   window is still the normal one.

Next: @ref tutorial_anomalies.
