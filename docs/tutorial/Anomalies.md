@page tutorial_anomalies Finding Anomalies

@brief How the laws of normal data show where a series goes wrong.

This page builds on @ref tutorial_method and @ref tutorial_examples.

[TOC]

@section tutorial_anomalies_idea The idea

An **anomaly** is a part of a series that does not fit the rest, such as an irregular heartbeat or a
broken sensor. Finding it looks like classification, but often we have examples of only one class:
the normal data. Nobody can collect every possible failure in advance.

Laws solve this. We learn them from normal data, then look for the places where they are broken. The
steps are the same as before, except for the last one: we do not average over the rows. Each row
keeps its own number, called a **score**, so we can see *where* the laws fail.

@note In the Python package, the function `multiply_only` does this: it returns the result of the
multiplication before it is summarized into features, so the scores can be calculated from it. By
default it also divides each row by its length first; `normalize_data=False` turns that off, and gives
the numbers of this page.

@section tutorial_anomalies_example An example

**The normal data** are @f$ [1, 1, 2, 3, 5, 8, 13] @f$. With @f$ (r, l, k) = (3, 2, 1) @f$ there are
five windows, and all five give the law that we already know:

@f[ \vec{v} = \begin{bmatrix} 0.8507 \\ -0.5257 \end{bmatrix}. @f]

**The series to check** is @f$ x = [{\color{#d0402b} 6}, 1, 2, {\color{#d0402b} 8}, 5, 8, 13] @f$. It is the
same, except that two numbers, shown in red, have been changed: those at positions 0 and 3, if we
count from 0. Cut it into pairs, multiply by the
law, and square the results:

@f[
\begin{bmatrix} {\color{#d0402b} 6} & 1 \\ 1 & 2 \\ 2 & {\color{#d0402b} 8} \\ {\color{#d0402b} 8} & 5 \\ 5 & 8 \\ 8 & 13 \end{bmatrix}
\begin{bmatrix} 0.8507 \\ -0.5257 \end{bmatrix}
= \begin{bmatrix} 4.578 \\ -0.201 \\ -2.505 \\ 4.177 \\ 0.047 \\ -0.029 \end{bmatrix}
\qquad \text{squared:} \qquad
\begin{bmatrix} 20.96 \\ 0.04 \\ 6.27 \\ 17.44 \\ 0.002 \\ 0.001 \end{bmatrix}.
@f]

All the laws are the same here, so one column is enough. With different laws we would take the average
or a low quantile of each row.

@section tutorial_anomalies_threshold Reading the scores

@image html tutorial-anomaly.svg "Top: the normal series (dashed) and the series to check, with the changed numbers in red. Bottom: the score of each row, and a threshold of 10."

To decide which scores are too high, we choose a **threshold**. With 10, rows 0 and 3 are marked, and
these are the rows that start at the changed numbers.

Row 2 has a higher score than the normal rows too, although the number at position 2 is correct. Its
row is @f$ (2, {\color{#d0402b} 8}) @f$, so it contains the wrong number at position 3. In general, with
@f$ s = k = 1 @f$:

- A series of @f$ N @f$ numbers has @f$ N - l + 1 @f$ scores.
- Row @f$ j @f$ contains the numbers at positions @f$ j, j + 1, \dots, j + l - 1 @f$. A high score says
  that something is wrong with **one of these** numbers.

So a score tells the place of an anomaly to within @f$ l - 1 @f$ positions.

The choice of the threshold is a compromise. If it is too low, normal rows are marked as well; if it
is too high, real anomalies are missed. In practice it is chosen by looking at the scores of data that
are known to be normal.

In real data the scores are noisy, and the peaks are not as clear as here. What is the best way to find
them is an **open research question**.

@section tutorial_anomalies_exercises Exercises

1. A series of 10 numbers is checked with laws of length 3, and @f$ s = k = 1 @f$. How many scores are
   there?

2. In the first exercise the only high scores are those of rows 4, 5 and 6. Exactly one number of the
   series is wrong. Which one?

3. In the example, which rows would be marked with a threshold of 5? What about 20?

@section tutorial_anomalies_solutions Solutions

1. There are @f$ 10 - 3 + 1 = 8 @f$ scores.

2. Row 4 contains positions 4, 5, 6; row 5 contains 5, 6, 7; row 6 contains 6, 7, 8. Only position
   **6** is in all three.

3. With 5, rows 0, 2 and 3 are marked. With 20 only row 0 is, and the anomaly at position 3 is missed.
