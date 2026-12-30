@page tutorial Understanding the Method

@brief An introduction to Adaptive Law-Based Transformation for high school students, starting from
the mathematics it needs.

These pages explain how the method works, with examples small enough to check by hand. You need no
linear algebra and no programming, only square roots, the Pythagorean theorem, quadratic equations and the cosine of an angle.
Every page ends with exercises and their solutions.

[TOC]

@section tutorial_pages The pages

Read them in this order:

1. @subpage tutorial_vectors — lists of numbers, how to multiply them, and what a matrix does to a
   vector.
2. @subpage tutorial_eigenvectors — the special directions of a matrix. The method is built on them.
3. @subpage tutorial_method — the whole method, worked through on series of five numbers.
4. @subpage tutorial_examples — which rules the method finds exactly, what a small error does to the
   laws, and the law of the sine wave.
5. @subpage tutorial_anomalies — using the same idea to find where a series goes wrong.

@section tutorial_question The question the method answers

A **time series** is a list of numbers measured one after another: the temperature in every hour,
the position of a hand in every hundredth of a second, or the voltage of a heartbeat. Often we have
many of them, sorted into **classes**, such as "healthy" and "ill". When a new series arrives, we
want to know which class it belongs to. This task is called **time series classification**.

Comparing the numbers one by one works badly, because two heartbeats never start at the same moment
or have the same height. The method looks for *rules* instead. Take this series:

@f[ 1, \; 1, \; 2, \; 3, \; 5, \; 8, \; 13 @f]

Every number is the sum of the two before it. The series @f$ 2, 3, 5, 8, 13 @f$ starts elsewhere,
but it follows the same rule, so we feel that the two belong together. The method finds such rules
by itself, and calls them **laws**.

@section tutorial_source Where this comes from

The pages follow the teaching material of the
[Wigner Summer Camp 2026](https://github.com/intensivedatacomp/WignerCamp2026), which also has
exercises in Python. The research articles are listed under
[Citation](@ref mainpage_citation).
