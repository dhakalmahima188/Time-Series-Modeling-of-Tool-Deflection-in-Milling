# Statistical Theory – Probability Theory

## Beginner-friendly explanation with simple examples

Your lecture covers one of the most important topics in Probability Theory: Expectation, Variance, Covariance, Independence, Moments, Quantiles and Random Vectors.

I will explain each topic from the beginning, assuming you are learning it for the first time. We will use simple real-life examples, explain the mathematical formulas step by step, and highlight what you should understand for the exam.

First, remember this simple idea:

- Expectation: What is the average value we expect?
- Variance: How spread out are the values?
- Covariance: How do two variables move together?
- Correlation: How strong is their relationship?
- Quantile: What value separates a given percentage of observations?

# 1. Expectation for continuous densities

### 1.1 What is expectation?

Expectation is the theoretical average value of a random variable.

Imagine you roll a fair six-sided dice many times.

Possible outcomes are:

\\[ X\in\\{1,2,3,4,5,6\\} \\]

Each outcome has probability \\(1/6\\).

The expectation is:

\\[ E[X]=\sum\_{i=1}^{6}x_iP(X=x_i) \\]

Substituting:

\\[ E[X]=\frac16(1+2+3+4+5+6) \\]

\\[ \boxed{E[X]=3.5} \\]

Important: You will not get 3.5 when you roll the dice once. It means that if you roll it many times, the average result will approach 3.5.

### 1.2 What about continuous random variables?

For a continuous random variable, we use an integral instead of a sum.

\\[ \boxed{E[X]=\int\_{-\infty}^{\infty}xf_X(x)\\,dx} \\]

Where:

- \\(X\\) = random variable.
- \\(f_X(x)\\) = probability density function (PDF).
- \\(x\\) = possible value.
- \\(dx\\) = very small interval.

Example: Uniform distribution

Suppose a bus arrives randomly between 0 and 10 minutes.

We assume every arrival time is equally likely.

Then:

\\[ X\sim U(0,10) \\]

The density is:

\\[ f_X(x)=\frac{1}{10},\quad 0\leq x\leq10 \\]

Expectation:

\\[ E[X]=\int_0^{10}x\frac{1}{10}\\,dx \\]

\\[ =\frac{1}{10}\left[\frac{x^2}{2}\right]\_0^{10} \\]

\\[ =\frac{100}{20} \\]

\\[ \boxed{E[X]=5\text{ minutes}} \\]

So, on average, the bus arrives after 5 minutes.

### 1.3 Understanding the approximation in your lecture

Your lecture introduces:

\\[ X_n=\frac{k}{n} \quad\text{when}\quad X\in\left[\frac{k}{n},\frac{k+1}{n}\right) \\]

What does this mean?

Imagine dividing the number line into very small intervals.

For example, if \\(n=10\\):

- 0 to 0.1
- 0.1 to 0.2
- 0.2 to 0.3
- 0.3 to 0.4
- and so on.

If \\(X\\) falls between 0.2 and 0.3, we approximate it as 0.2.

As \\(n\\) becomes larger, the intervals become smaller and the approximation becomes more accurate.

[The Unit of One: How Counting Governs Mathematical Dynamics | by Tomio Kobayashi | Medium](https://images.openai.com/static-rsc-4/LUXBZz5ErV0yAFFMD55yC8agrmVgfy4g7h3wmKauebjNBV_Y9jwdppn_pk6LkWTRlsT03zgRnyZaJhPTFpE2XS97kfh5u-9izkiKrpV93D8Ykhx6Lg4TjnJWKE6SEJZJys5e9QeGMASM9IOqtHcIl2rpBh2hf6G3Fi9XoHClXV0?purpose=inline)

[medium.com](https://medium.com/%40tomkob99_89317/the-unit-of-one-how-counting-governs-mathematical-dynamics-3753400a0140?utm_source=chatgpt.com)

The lecture gives:

\\[ E[X_n]=\sum\_{k=0}^{\infty} \frac{k}{n} P\left(X\in\left[\frac{k}{n},\frac{k+1}{n}\right)\right) \\]

This is simply a weighted average:

- \\(k/n\\) is the approximate value.
- The probability is its weight.
- We add all the weighted values.

As the intervals become smaller, this approximation approaches the expectation (possibly \\(+\infty\\)).

Why is this important?

It explains how mathematicians construct expectation rigorously, even for continuous random variables.

You normally calculate expectation using the integral formula in practical exercises.

### 1.4 When does expectation exist?

Your lecture says:

\\[ E[X]\text{ is finite} \iff E[|X|]<\infty \\]

In simple language:

The average must be mathematically well-defined and finite.

For example:

- \\(E[X]=5\\): finite expectation.
- \\(E[X]=+\infty\\): infinite expectation.
- \\(E[X]\\) undefined because positive and negative parts are both infinite: expectation does not exist.

Remember that a random variable can have an infinite expectation.

# 2. Properties of expectation (Theorem 1.43)

There are four important properties.

### Property 1: Boundedness

\\[ |E[X]|\leq\sup\_{\omega}|X(\omega)| \\]

In simple words:

The absolute value of the average cannot be greater than the maximum possible absolute value.

Example:

Suppose a random variable can only take values between 0 and 10.

Its expectation cannot be greater than 10 or smaller than 0.

### Property 2: Linearity of expectation

\\[ \boxed{E[aX+bY]=aE[X]+bE[Y]} \\]

This is extremely important.

Example:

Suppose:

- Average daily sales of coffee = 20 cups.
- Average daily sales of tea = 30 cups.

Then:

\\[ E[X+Y]=E[X]+E[Y] \\]

\\[ =20+30 \\]

\\[ \boxed{E[X+Y]=50} \\]

Notice something important:

For expectation, independence is NOT required.

Even if coffee and tea sales are related, the linearity formula still works (provided the expectations exist).

### Property 3: Monotonicity

\\[ X\leq Y\implies E[X]\leq E[Y] \\]

If one random variable is always smaller than another, its expectation must also be smaller.

Example:

Suppose:

- \\(X\\) = salary without a bonus.
- \\(Y\\) = salary with a bonus.

If the bonus is always nonnegative:

\\[ X\leq Y \\]

Therefore:

\\[ E[X]\leq E[Y] \\]

### Property 4: Independence and multiplication

If \\(X\\) and \\(Y\\) are independent and their expectations exist:

\\[ \boxed{E[XY]=E[X]E[Y]} \\]

Example:

Suppose:

- \\(X\\) = result of rolling dice A.
- \\(Y\\) = result of rolling dice B.

The dice rolls are independent.

If:

\\[ E[X]=3.5,\quad E[Y]=3.5 \\]

Then:

\\[ E[XY]=3.5\times3.5 \\]

\\[ \boxed{E[XY]=12.25} \\]

Exam warning: Independence is sufficient for this equality, but it is not necessary in general. Dependent variables can also satisfy the equality accidentally.

# 3. Product spaces

This topic looks complicated, but the basic idea is simple.

A product space is a mathematical way of combining two random experiments into one experiment.

### Example: Rolling two dice

Suppose we have:

- Experiment 1: Roll dice A.
- Experiment 2: Roll dice B.

For the first die:

\\[ \Omega_1=\\{1,2,3,4,5,6\\} \\]

For the second die:

\\[ \Omega_2=\\{1,2,3,4,5,6\\} \\]

The combined sample space is:

\\[ \Omega=\Omega_1\times\Omega_2 \\]

It contains ordered pairs:

\\[ \Omega=\\{(1,1),(1,2),\ldots,(6,6)\\} \\]

[7.5 Basic Concepts of Probability - Contemporary Mathematics | OpenStax](https://images.openai.com/static-rsc-4/Gy0tvkoihLVcBtJw6jHQNqp7-YnG41SkaJfrFx9kBOgq7Ygw5o0msPNBSAfocpiGYbKIcGfbswHzfdoZ4GNxfsFnIgHB_70wSObct9ouxcaYL9kYDoQ-VrH7gk2ZCMqIia8bkeJLbsLCjb2-FhtKnHMkw6b5snNIxPwu3D7Fp4M?purpose=inline)

[openstax.org](https://openstax.org/books/contemporary-mathematics/pages/7-5-basic-concepts-of-probability?utm_source=chatgpt.com)

There are:

\\[ 6\times6=36 \\]

possible outcomes.

For example:

- (1,1): first die = 1, second die = 1.
- (2,5): first die = 2, second die = 5.
- (6,3): first die = 6, second die = 3.

### What does the product probability mean?

Your lecture gives:

\\[ P_1\otimes P_2(A_1\times A_2) =P_1(A_1)\cdot P_2(A_2) \\]

This means that for independent experiments, we multiply the probabilities.

Example:

Probability that:

- First die gives 2 = \\(1/6\\).
- Second die gives 5 = \\(1/6\\).

Therefore:

\\[ P((2,5))=\frac16\times\frac16 \\]

\\[ \boxed{P((2,5))=\frac1{36}} \\]

### What is a sigma-field in this context?

You previously learned about sigma-fields.

Here:

\\[ A_1\otimes A_2 \\]

is the product sigma-field.

It describes the measurable events in the combined experiment.

You do not need to memorize all the abstract details immediately. Understand that:

- \\(\Omega_1\times\Omega_2\\) combines the outcomes.
- \\(A_1\otimes A_2\\) combines the measurable events.
- \\(P_1\otimes P_2\\) combines the probability measures.

# 4. Fubini's Theorem (Theorem 1.44)

This theorem is about calculating double integrals.

The main idea:

Instead of calculating a complicated double integral at once, we can calculate it in two steps.

Suppose:

\\[ X(\omega_1,\omega_2) \\]

depends on two variables.

Fubini's theorem allows us to calculate:

\\[ \boxed{ \int\_{\Omega_1\times\Omega_2}X\\,d(P_1\otimes P_2) = \int\_{\Omega_1} \left(\int\_{\Omega_2}X\\,dP_2\right)dP_1 } \\]

We can also reverse the order of integration, under the appropriate integrability conditions (or for nonnegative functions).

### Simple example

Suppose:

\\[ f(x,y)=x+y \\]

where:

\\[ 0\leq x\leq1,\quad 0\leq y\leq1 \\]

We want:

\\[ \int_0^1\int_0^1(x+y)\\,dy\\,dx \\]

Step 1: Integrate with respect to \\(y\\)

Treat \\(x\\) as a constant.

\\[ \int_0^1(x+y)\\,dy \\]

\\[ =\left[xy+\frac{y^2}{2}\right]\_0^1 \\]

\\[ =x+\frac12 \\]

Step 2: Integrate with respect to \\(x\\)

\\[ \int_0^1\left(x+\frac12\right)dx \\]

\\[ =\left[\frac{x^2}{2}+\frac{x}{2}\right]\_0^1 \\]

\\[ =\frac12+\frac12 \\]

\\[ \boxed{1} \\]

This is the basic idea of Fubini's theorem.

Why do we need it in probability?

It helps us calculate expectations involving two independent random variables, particularly:

\\[ E[XY]=E[X]E[Y] \\]

# 5. Variance and moments (Definition 1.45)

This is one of the most important topics for your exam.

### 5.1 What is variance?

Expectation tells us the average.

But it does not tell us whether the values are close to the average or far away from it.

Variance measures how spread out the values are around their mean.

\\[ \boxed{\operatorname{Var}(X)=E[(X-\mu)^2]} \\]

Where:

\\[ \mu=E[X] \\]

In simple words:

1. Calculate the average.
2. Subtract the average from each value.
3. Square the differences.
4. Calculate their expected value.

### Example: Two students' exam marks

Suppose two students have the following marks:

Student A

# 50

# 50

# 50

Marks: 50, 50, 50

Average = 50

Variance = 0

Student B

# 20

# 50

# 80

Marks: 20, 50, 80

Average = 50

Variance:

\\[ \frac{(20-50)^2+(50-50)^2+(80-50)^2}{3} \\]

\\[ =\frac{900+0+900}{3} \\]

\\[ \boxed{600} \\]

Both students have the same average, but their performances are different.

- Student A has consistent marks.
- Student B has highly varying marks.

Therefore, Student B has a higher variance.

### 5.2 Three types of moments

Your lecture introduces three important moments.

First: s-th moment

\\[ E[X^s] \\]

It is the expected value of \\(X\\) raised to power \\(s\\).

For example:

- First moment: \\(E[X]\\)
- Second moment: \\(E[X^2]\\)
- Third moment: \\(E[X^3]\\)

Second: Absolute moment

\\[ E[|X|^s] \\]

Here, we take the absolute value before raising it to the power.

Example:

If \\(X=-3\\):

\\[ |X|^2=(-3)^2=9 \\]

Third: Central moment

\\[ E[(X-\mu)^s] \\]

This measures moments around the mean rather than around zero.

For \\(s=2\\), it becomes variance.

\\[ \boxed{\operatorname{Var}(X)=E[(X-\mu)^2]} \\]

### 5.3 Normal distribution example

Your lecture gives:

\\[ X\sim N(\mu,\sigma^2) \\]

This is a normal distribution (bell-shaped curve).

[FlatWorld Online Reader](https://images.openai.com/static-rsc-4/3ch1Zlbp_kQ9Rgp_LC7nUeyRE0-RXqK1Vo_BJ3Scvpzo5Bz5dB1yEolRpMD6yQjU4HOxc7MY4rflnRm_YLEddbAwDpPyj3KebjBmVT9jUg-7Rk-C4upp8rixt-j7T_1121grD1jHpex8wrUIg3w4On9Cma6qET-lI7vUb33S6hQ?purpose=inline)

[scholar.flatworldknowledge.com](https://scholar.flatworldknowledge.com/books/35141/intro_to_psych_1_0-35142-20230124-150827-766522?utm_source=chatgpt.com)

For a normal distribution:

\\[ \boxed{E[X]=\mu} \\]

\\[ \boxed{\operatorname{Var}(X)=\sigma^2} \\]

Example:

Suppose exam marks follow:

\\[ X\sim N(70,100) \\]

Then:

- Mean = 70
- Variance = 100
- Standard deviation = 10

This means the average mark is 70, and the standard deviation is 10.

# 6. Equality and equality in distribution

This is a theoretical concept, but the example makes it easy.

Your lecture says:

If:

\\[ X\sim N(0,\sigma^2) \\]

Then:

\\[ X\text{ and }-X \\]

have the same distribution.

But they are not necessarily equal.

### Example

Suppose:

\\[ X=5 \\]

Then:

\\[ -X=-5 \\]

Clearly:

\\[ 5\neq-5 \\]

However, consider a normal distribution centred at zero.

It is symmetric around zero.

[The Standard Normal Distribution](https://images.openai.com/static-rsc-4/v31wptUuBy9JD1WQECdfDoKiCKvFjdTDDfsxBZ9WTF1kvi12GEEHs6gpks9Cgs-V2yVxxaFpEm13gpOTxtmQad9aF2pUDxhUc84wUIUD8ga_Tq1FP6oF1MqFZfHNP5byZ0DASvhMJPZhO0F7ULuhcqWWFik7CEjQlm4v4UF2Zrg?purpose=inline)

[saylordotorg.github.io](https://saylordotorg.github.io/text_introductory-statistics/s09-02-the-standard-normal-distributi.html?utm_source=chatgpt.com)

The probability of getting a positive value of a particular size is the same as getting its negative counterpart.

For example:

\\[ P(X\leq 2)=P(-X\leq2) \\]

More generally, \\(X\\) and \\(-X\\) have the same probability distribution.

### Important difference

| Concept                 | Meaning                                              |
| ----------------------- | ---------------------------------------------------- |
| \\(X=Y\\) almost surely | The variables have the same value with probability 1 |
| \\(X\overset{d}{=}Y\\)  | The variables have the same probability distribution |

Remember: Same distribution does not mean same actual value.

This is a common theoretical exam question.

# 7. Covariance and correlation (Definition 1.47)

Now we study the relationship between two random variables.

Imagine:

- \\(X\\) = hours studied.
- \\(Y\\) = exam marks.

Do students who study more generally receive higher marks?

Covariance and correlation help us understand this.

### 7.1 Covariance

The formula is:

\\[ \boxed{ \operatorname{Cov}(X,Y) =E[(X-E[X])(Y-E[Y])] } \\]

An alternative formula:

\\[ \boxed{ \operatorname{Cov}(X,Y)=E[XY]-E[X]E[Y] } \\]

Both formulas give the same result.

### Understanding covariance

There are three possible situations:

Positive

Positive covariance

[Lesson 9 — Correlation | High School Statistics Textbook](https://images.openai.com/static-rsc-4/8c3HCxHSR70HTYUFOxq03PqwxJbZ7HHeOXun7DKrsyHj6cX7eyClolBbjzxhGGOjyvrpWMNJzhxneejNbIzEpa92saV7ZhZE01m8AlzPq85eO2ez8-SwedUr0S2c0PXkrTqj7w-xRsmCcyxsTP5WtGX_DkfWrZ92gu5l96_0iX4?purpose=inline)

[statisticstextbook.com](https://statisticstextbook.com/node/77?utm_source=chatgpt.com)

When X increases, Y generally increases too.

Example: More study hours, higher marks.

Negative

Negative covariance

[9  Linear Regression Foundations – STAT 500 | Applied Statistics](https://images.openai.com/static-rsc-4/fosYO9XdXMdjn7JZj0hv0EsdGz5e9d0TgwIY0eDJprJpBjmNmGJzGg2oRzeB9k_3_xQ7oghaKRg0OmilYGK4GomdDETlkFvUWVPuiE5n9g5teYHYG6wmN6XLk0Fm0RGBm6Xn3VIrQ4MD1Z1SsZAaXpEd5giBOXKyy6RKPc9urDo?purpose=inline)

[online.stat.psu.edu](https://online.stat.psu.edu/stat500/Lesson09.html?utm_source=chatgpt.com)

When X increases, Y generally decreases.

Example: More product price, fewer units sold (in a typical demand relationship).

Zero

Zero covariance

[Covariance vs. Correlation: What’s the Difference and Why It Matters | by Suruchi | Medium](https://images.openai.com/static-rsc-4/SQpgxMG-gzpT7e6NnaEG4_dBtElp6UlqHX3yyzPJAEDZE8MyXgxKUaIVJHmKS5gGr7nhzEZztH5jG8KqWBsKKrClPtFz85AI80ABdiU72fYTaf3PJaALdb_GHsnELHIK2dNdiB7XpXtxlyoF9XmBCeg8BYtWzztsaRUrX2LS25Y?purpose=inline)

[medium.com](https://medium.com/%40suruchiarora257/covariance-vs-correlation-whats-the-difference-and-why-it-matters-bf69d6c02a4a?utm_source=chatgpt.com)

There is no linear relationship.

Example: Two unrelated measurements.

### 7.2 Numerical example

Suppose we have:

| Student | Study hours (X) | Marks (Y) |
| ------- | --------------- | --------- |
| A       | 1               | 40        |
| B       | 2               | 50        |
| C       | 3               | 60        |

First calculate the averages:

\\[ E[X]=\frac{1+2+3}{3}=2 \\]

\\[ E[Y]=\frac{40+50+60}{3}=50 \\]

Now calculate:

\\[ E[XY]=\frac{1(40)+2(50)+3(60)}{3} \\]

\\[ =\frac{320}{3}=106.67 \\]

Covariance:

\\[ \operatorname{Cov}(X,Y)=106.67-(2)(50) \\]

\\[ \boxed{\operatorname{Cov}(X,Y)=6.67} \\]

The covariance is positive. This indicates that the two variables move together.

### 7.3 Correlation

Covariance tells us the direction of the relationship, but its numerical size depends on the units of measurement.

Correlation solves this problem.

\\[ \boxed{ \rho(X,Y)= \frac{\operatorname{Cov}(X,Y)} {\sqrt{\operatorname{Var}(X)} \sqrt{\operatorname{Var}(Y)}} } \\]

Correlation always lies between:

\\[ \boxed{-1\leq\rho(X,Y)\leq1} \\]

Interpretation:

| Correlation | Meaning                        |
| ----------- | ------------------------------ |
| +1          | Perfect positive relationship  |
| +0.8        | Strong positive relationship   |
| +0.5        | Moderate positive relationship |
| 0           | No linear correlation          |
| -0.5        | Moderate negative relationship |
| -0.8        | Strong negative relationship   |
| -1          | Perfect negative relationship  |

For our example, the relationship is perfectly positive:

\\[ \boxed{\rho(X,Y)=1} \\]

Because marks increase by exactly 10 whenever study hours increase by one.

# 8. Variance-covariance formula (Theorem 1.48)

This theorem explains how to calculate the variance of a sum of random variables.

### Case 1: Independent random variables

If \\(X_1,X_2,\ldots,X_n\\) are independent:

\\[ \boxed{ \operatorname{Var}(X_1+\cdots+X_n) = \sum\_{i=1}^{n}\operatorname{Var}(X_i) } \\]

Example:

Suppose you roll two independent dice.

Each die has variance:

\\[ \operatorname{Var}(X)=\frac{35}{12} \\]

For two dice:

\\[ \operatorname{Var}(X+Y) =\frac{35}{12}+\frac{35}{12} \\]

\\[ \boxed{\operatorname{Var}(X+Y)=\frac{35}{6}} \\]

### Case 2: General random variables

When variables are not necessarily independent, we must include covariance.

Your lecture gives:

\\[ \boxed{ \begin{aligned} \operatorname{Var}\left(\sum\_{i=1}^n c_iX_i\right) ={}&\sum\_{i=1}^n c_i^2\operatorname{Var}(X_i)\\\ &+2\sum\_{i=1}^{n-1}\sum\_{j=i+1}^{n} c_ic_j\operatorname{Cov}(X_i,X_j) \end{aligned} } \\]

This looks complicated, but let's simplify it for two variables.

\\[ \boxed{ \operatorname{Var}(X+Y) = \operatorname{Var}(X)+\operatorname{Var}(Y) +2\operatorname{Cov}(X,Y) } \\]

If we have subtraction:

\\[ \boxed{ \operatorname{Var}(X-Y) = \operatorname{Var}(X)+\operatorname{Var}(Y) -2\operatorname{Cov}(X,Y) } \\]

Example:

Suppose:

\\[ \operatorname{Var}(X)=4 \\]

\\[ \operatorname{Var}(Y)=9 \\]

\\[ \operatorname{Cov}(X,Y)=2 \\]

Then:

\\[ \operatorname{Var}(X+Y)=4+9+2(2) \\]

\\[ \boxed{17} \\]

If they were independent, covariance would be zero, and the answer would be:

\\[ 4+9=13 \\]

# 9. Properties of variance and covariance

Your lecture gives Corollary 1.49 and Proposition 1.50.

Let's understand each one.

### Property 1: Independent variables are uncorrelated

\\[ X,Y\text{ independent} \implies \operatorname{Cov}(X,Y)=0 \\]

This means if two variables are independent, their covariance is zero (assuming finite second moments).

But the reverse is not always true.

\\[ \operatorname{Cov}(X,Y)=0 \centernot\implies X,Y\text{ independent} \\]

Example:

Let \\(X\\) be uniformly distributed between -1 and 1.

Define:

\\[ Y=X^2 \\]

Here, \\(Y\\) clearly depends on \\(X\\).

If you know \\(X\\), you know \\(Y\\).

But:

\\[ \operatorname{Cov}(X,Y)=0 \\]

because:

\\[ E[X^3]=0,\quad E[X]=0 \\]

Therefore:

\\[ \operatorname{Cov}(X,Y)=E[X^3]-E[X]E[X^2]=0 \\]

This demonstrates that zero covariance does not necessarily mean independence.

### Property 2: Zero variance

\\[ \boxed{ \operatorname{Var}(X)=0 \iff P(X=E[X])=1 } \\]

Meaning: If variance is zero, the random variable is constant with probability 1.

Example:

Suppose:

\\[ X=10 \\]

Every time.

Then:

\\[ E[X]=10 \\]

\\[ \operatorname{Var}(X)=0 \\]

There is no variation.

### Property 3: Variance of a multiplied variable

\\[ \boxed{\operatorname{Var}(aX)=a^2\operatorname{Var}(X)} \\]

Example:

Suppose:

\\[ \operatorname{Var}(X)=4 \\]

Then:

\\[ \operatorname{Var}(3X)=3^2\times4 \\]

\\[ \boxed{36} \\]

Remember: The constant must be squared.

### Property 4: Covariance with a constant

\\[ \boxed{\operatorname{Cov}(aX+b,Y)=a\operatorname{Cov}(X,Y)} \\]

Adding a constant does not affect covariance.

### Property 5: Covariance is distributive

\\[ \boxed{ \operatorname{Cov}(X+Y,Z) = \operatorname{Cov}(X,Z)+\operatorname{Cov}(Y,Z) } \\]

We can separate the covariance of a sum into two parts.

### Property 6: Cauchy-Schwarz inequality

\\[ \boxed{ |\operatorname{Cov}(X,Y)| \leq \sqrt{\operatorname{Var}(X)\operatorname{Var}(Y)} } \\]

This inequality gives us the important result:

\\[ \boxed{-1\leq\rho(X,Y)\leq1} \\]

So correlation can never be 2, 5, or -3.

# 10. Examples of expectation and variance for common distributions

This is very important for your examination. You should learn these formulas.

Your professor provides five common probability distributions.

| Distribution                   | Expected value      | Variance                 |
| ------------------------------ | ------------------- | ------------------------ |
| Binomial \\(B(n,p)\\)          | \\(np\\)            | \\(np(1-p)\\)            |
| Poisson \\(Po(\lambda)\\)      | \\(\lambda\\)       | \\(\lambda\\)            |
| Uniform \\(U(a,b)\\)           | \\(\frac{a+b}{2}\\) | \\(\frac{(b-a)^2}{12}\\) |
| Exponential \\(Exp(\lambda)\\) | \\(\frac1\lambda\\) | \\(\frac1{\lambda^2}\\)  |
| Normal \\(N(\mu,\sigma^2)\\)   | \\(\mu\\)           | \\(\sigma^2\\)           |

Let's understand each.

### 10.1 Binomial distribution

\\[ X\sim B(n,p) \\]

Used when:

- There are a fixed number of trials.
- Each trial has two possible outcomes (success or failure).
- Probability of success remains constant.
- Trials are independent.

Example: You answer 10 true/false questions randomly.

- Number of questions = 10.
- Probability of correct answer = 0.5.

\\[ E[X]=np \\]

\\[ =10(0.5)=5 \\]

Variance:

\\[ \operatorname{Var}(X)=np(1-p) \\]

\\[ =10(0.5)(0.5) \\]

\\[ \boxed{\operatorname{Var}(X)=2.5} \\]

### 10.2 Poisson distribution

\\[ X\sim Po(\lambda) \\]

Used to count how many times an event happens in a fixed interval.

Examples:

- Number of customers entering a shop per hour.
- Number of phone calls received per minute.
- Number of machine failures per month.

Suppose a shop receives an average of 5 customers per minute.

\\[ \lambda=5 \\]

Therefore:

\\[ E[X]=5 \\]

\\[ \operatorname{Var}(X)=5 \\]

### 10.3 Uniform distribution

\\[ X\sim U(a,b) \\]

Every value in the interval has the same density.

Example:

A bus arrives randomly between 0 and 20 minutes.

\\[ a=0,\quad b=20 \\]

Expectation:

\\[ E[X]=\frac{0+20}{2}=10 \\]

Variance:

\\[ \operatorname{Var}(X)=\frac{(20-0)^2}{12} \\]

\\[ =\frac{400}{12} \\]

\\[ \boxed{33.33} \\]

### 10.4 Exponential distribution

\\[ X\sim Exp(\lambda) \\]

Used to model waiting time between events.

Example:

Suppose the average time between customer arrivals is 5 minutes.

Since:

\\[ E[X]=\frac1\lambda \\]

We get:

\\[ 5=\frac1\lambda \\]

\\[ \lambda=0.2 \\]

Variance:

\\[ \operatorname{Var}(X)=\frac1{0.2^2} \\]

\\[ \boxed{25} \\]

### 10.5 Normal distribution

\\[ X\sim N(\mu,\sigma^2) \\]

Used in many statistical applications.

Examples:

- Heights of people.
- Measurement errors.
- Some examination scores.

Suppose:

\\[ X\sim N(100,25) \\]

Then:

\\[ E[X]=100 \\]

\\[ \operatorname{Var}(X)=25 \\]

\\[ \sigma=5 \\]

Remember the difference

- \\(\mu\\) = mean.
- \\(\sigma\\) = standard deviation.
- \\(\sigma^2\\) = variance.

If a normal distribution is written as \\(N(100,25)\\), the variance is 25, not 5.

# 11. Expectation of random vectors

So far, we have studied one random variable at a time.

Now imagine that we have several random variables together.

For example:

- \\(X_1\\) = study hours.
- \\(X_2\\) = exam marks.
- \\(X_3\\) = attendance percentage.

We can combine them into one random vector.

\\[ X= \begin{pmatrix} X_1\\\ X_2\\\ X_3 \end{pmatrix} \\]

The expectation of a random vector is simply the expectation of each component.

\\[ \boxed{ E[X]= \begin{pmatrix} E[X_1]\\\ E[X_2]\\\ E[X_3] \end{pmatrix} } \\]

### Example

Suppose:

\\[ E[X_1]=5 \\]

\\[ E[X_2]=70 \\]

\\[ E[X_3]=90 \\]

Then:

\\[ E[X]= \begin{pmatrix} 5\\\ 70\\\ 90 \end{pmatrix} \\]

The average study hours are 5, average marks are 70, and average attendance is 90%.

### 11.1 Linear transformation of random vectors

Your professor gives:

\\[ \boxed{E[a+BX]=a+B E[X]} \\]

Where:

- \\(a\\) is a constant vector.
- \\(B\\) is a constant matrix.
- \\(X\\) is a random vector.

Let's use a simple example.

Suppose:

\\[ X= \begin{pmatrix} X_1\\\ X_2 \end{pmatrix} ,\qquad E[X]= \begin{pmatrix} 2\\\ 3 \end{pmatrix} \\]

And:

\\[ B= \begin{pmatrix} 2&1\\\ 1&3 \end{pmatrix} ,\quad a= \begin{pmatrix} 1\\\ 2 \end{pmatrix} \\]

Then:

\\[ E[a+BX]=a+BE[X] \\]

Substitute:

\\[ = \begin{pmatrix}1\\\2\end{pmatrix} + \begin{pmatrix}2&1\\\1&3\end{pmatrix} \begin{pmatrix}2\\\3\end{pmatrix} \\]

Matrix multiplication:

\\[ = \begin{pmatrix}1\\\2\end{pmatrix} + \begin{pmatrix}7\\\11\end{pmatrix} \\]

Therefore:

\\[ \boxed{ E[a+BX]= \begin{pmatrix}8\\\13\end{pmatrix} } \\]

# 12. Covariance matrix

This is the extension of variance and covariance to multiple random variables.

For a random vector:

\\[ X= \begin{pmatrix} X_1\\\ X_2 \end{pmatrix} \\]

Its covariance matrix is:

\\[ \boxed{ \Sigma_X=E[(X-\mu_X)(X-\mu_X)'] } \\]

The result is:

\\[ \Sigma_X= \begin{pmatrix} \operatorname{Var}(X_1)&\operatorname{Cov}(X_1,X_2)\\\ \operatorname{Cov}(X_2,X_1)&\operatorname{Var}(X_2) \end{pmatrix} \\]

Notice:

- Diagonal elements contain variances.
- Off-diagonal elements contain covariances.

### Example

Suppose:

\\[ \operatorname{Var}(X_1)=4 \\]

\\[ \operatorname{Var}(X_2)=9 \\]

\\[ \operatorname{Cov}(X_1,X_2)=3 \\]

Then:

\\[ \boxed{ \Sigma_X= \begin{pmatrix} 4&3\\\ 3&9 \end{pmatrix} } \\]

Why are the two covariance values equal?

Because:

\\[ \operatorname{Cov}(X_1,X_2) = \operatorname{Cov}(X_2,X_1) \\]

Therefore, the covariance matrix is symmetric.

### Covariance matrix for more than two variables

For three random variables:

\\[ \Sigma_X= \begin{pmatrix} \operatorname{Var}(X_1)&\operatorname{Cov}(X_1,X_2)&\operatorname{Cov}(X_1,X_3)\\\ \operatorname{Cov}(X_2,X_1)&\operatorname{Var}(X_2)&\operatorname{Cov}(X_2,X_3)\\\ \operatorname{Cov}(X_3,X_1)&\operatorname{Cov}(X_3,X_2)&\operatorname{Var}(X_3) \end{pmatrix} \\]

### Covariance between two random vectors

Your professor also introduces:

\\[ \boxed{ \operatorname{Cov}(X,Y) = E[(X-\mu_X)(Y-\mu_Y)'] } \\]

This is a matrix containing the covariances between every component of \\(X\\) and every component of \\(Y\\).

For example, if \\(X\\) contains two variables and \\(Y\\) contains three variables, the covariance matrix has dimension \\(2\times3\\).

# 13. Two-dimensional Gaussian density

A two-dimensional Gaussian distribution is simply a normal distribution involving two random variables together.

Imagine:

- \\(X\\) = study hours.
- \\(Y\\) = exam marks.

We want to understand their joint probability distribution.

The distribution depends on:

1. Mean of \\(X\\).
2. Mean of \\(Y\\).
3. Variance of \\(X\\).
4. Variance of \\(Y\\).
5. Covariance between \\(X\\) and \\(Y\\).

The covariance determines how the two variables are related.

[24.2. Bivariate Normal Distribution — Data 140 Textbook](https://images.openai.com/static-rsc-4/-sE_xZOU4DfTTr_5dfuRU-9JY403FESz-nNLBhd7gg9-y6Bh3up-u8W5bIIx7tP4pYHL2UStW6prUePL3VITJN_7efmJpUvGTtLAl3IFWbJ7uCJ6uDonXijzDibNTyK7hU-ceDdTgDCOgg0J47EGCvT_am-zPzzTSASnIaIlOD8?purpose=inline)

[Gaussian Distribution: Why It Quietly Powers Almost Everything in Machine Learning | by Shakhzod Kakhramonov | Medium](https://images.openai.com/static-rsc-4/Q1gMrXjCI4nkX-GuBz3wbTMkeTSepiiOGAHg0g58n1MmgIVlEZoCVo2doE0nMfZZWUSmGJ62CNlJdek4sEvkTr8oIFo2qznDmITpEEx5nFqLoZw6CPEkjoRmY_3uGqs4f2tc3TcGQJzTSISorZuf1FpcyIOwriIKYb7C-PJyXIM?purpose=inline)

[Two properties of the Gaussian distribution | Fabian Dablander](https://images.openai.com/static-rsc-4/QmUqAxsDjo7LD98kj2keUD43yQyAZbTv86-LIgYWrCftssJsokyhgAb1ShFyknjtvgFaGDiaKrs_2HIRzYEAZgMtkdon-eb0q0ju7ufOX4u4w9wXPKs5lWHgqKre4ND0A8a24GzaoJDC1cKMsPyKsFZXnxKH-ST92HXMdBB4fTg?purpose=inline)

7

Interpretation:

- If correlation is zero, the contours are aligned with the coordinate axes.
- If correlation is positive, the distribution tends to stretch along an upward direction.
- If correlation is negative, it stretches along a downward direction.

For a bivariate Gaussian distribution, an important property is:

\\[ \boxed{\text{Uncorrelated}\iff\text{Independent}} \\]

This equivalence holds for jointly Gaussian random variables. It does not hold for arbitrary random variables.

# 14. Quantiles (Definition 1.51)

This topic is very useful in statistics.

### 14.1 What is a quantile?

A quantile is a value that divides a probability distribution into specified proportions.

For example:

- 25% quantile: 25% of observations are at or below this value.
- 50% quantile: 50% of observations are at or below this value.
- 75% quantile: 75% of observations are at or below this value.

### 14.2 What is a median?

The median is the middle value of a dataset when arranged in ascending order.

Example:

\\[ 10,\ 20,\ 30,\ 40,\ 50 \\]

The middle value is:

\\[ \boxed{\text{Median}=30} \\]

What if there are an even number of observations?

\\[ 10,\ 20,\ 30,\ 40 \\]

The median is:

\\[ \frac{20+30}{2}=25 \\]

### 14.3 Mathematical definition of median

Your lecture gives:

\\[ P(X\leq m)\geq\frac12 \\]

And:

\\[ P(X\geq m)\geq\frac12 \\]

This means at least 50% of the probability is on either side of the median.

### 14.4 General quantiles

For an \\(\alpha\\)-quantile:

\\[ \boxed{F(q\_\alpha)=\alpha} \\]

For a continuous distribution, the quantile is:

\\[ \boxed{q\_\alpha=F^{-1}(\alpha)} \\]

Where:

- \\(F\\) = cumulative distribution function.
- \\(F^{-1}\\) = inverse cumulative distribution function.
- \\(\alpha\\) = desired probability.

### Example

Suppose examination marks are uniformly distributed between 0 and 100.

\\[ X\sim U(0,100) \\]

The cumulative distribution function is:

\\[ F(x)=\frac{x}{100} \\]

For the 25% quantile:

\\[ F(q\_{0.25})=0.25 \\]

\\[ \frac{q\_{0.25}}{100}=0.25 \\]

\\[ \boxed{q\_{0.25}=25} \\]

Similarly:

| Quantile     | Value |
| ------------ | ----- |
| 25%          | 25    |
| 50% (median) | 50    |
| 75%          | 75    |
| 90%          | 90    |

[The compensation metrics every HR team should be tracking](https://images.openai.com/static-rsc-4/7OS2VaCL5G6x74MZWjpdFDY-v5XCQxzCmGGnFPeKvW2kCHMrATemhbIG_gwidCBM5C8aLeKaYwqe6hI6Ujg33YfPA0E5yGKR-xosuk7OUX8hDBvFy9S-8yl2-fXcQIsrcwOP8YoOZtARuy9qWWK1_0TenZ4Yw5pqXlF35hus4vU?purpose=inline)

[ravio.com](https://ravio.com/blog/the-compensation-metrics-every-hr-team-should-be-tracking?utm_source=chatgpt.com)

### 14.5 Value at Risk (VaR)

Your professor mentions Value at Risk in risk management.

Imagine you invest €10,000 in a financial portfolio.

Suppose the 95% VaR is €500 over one day.

This means:

Under the model, there is a 95% probability that the loss will not exceed €500 over that day, and a 5% probability that it will exceed €500.

VaR is therefore a quantile-based risk measure.

# 15. Mean absolute deviation (Proposition 1.53)

This is the final concept in your lecture.

Your professor compares two ways of measuring distance from a central value.

The function is:

\\[ \psi(x)=E[|X-x|^p] \\]

There are two important cases.

### Case 1: When p = 2

\\[ \psi(x)=E[(X-x)^2] \\]

This measures the average squared distance from \\(x\\).

The value that minimizes this function is:

\\[ \boxed{x=E[X]} \\]

In simple words:

The mean minimizes the sum or expected value of squared differences.

### Case 2: When p = 1

\\[ \psi(x)=E[|X-x|] \\]

This measures the average absolute distance from \\(x\\).

The value that minimizes this function is a median.

\\[ \boxed{x=\text{Median}} \\]

In simple words:

The median minimizes the average absolute distance.

### Example

Consider:

\\[ X=\\{10,20,30,40,100\\} \\]

Mean:

\\[ \bar X=\frac{10+20+30+40+100}{5}=40 \\]

Median:

\\[ \boxed{30} \\]

Notice that 100 is an unusually high value.

The mean is pulled upwards by this large value, while the median is less affected.

This is why the median is useful when a dataset contains extreme values.

Important comparison

| Measure | Minimizes           |
| ------- | ------------------- |
| Mean    | Squared deviations  |
| Median  | Absolute deviations |

\\[ \text{Mean}\rightarrow\min E[(X-x)^2] \\]

\\[ \text{Median}\rightarrow\min E[|X-x|] \\]

# 16. Complete chapter summary – What you must remember

Here is a formula sheet covering all the concepts we discussed.

## A. Expectation and variance

| Concept                | Formula                            |
| ---------------------- | ---------------------------------- |
| Discrete expectation   | \\(E[X]=\sum_x xf_X(x)\\)          |
| Continuous expectation | \\(E[X]=\int xf_X(x)\\,dx\\)       |
| Variance               | \\(E[(X-\mu)^2]\\)                 |
| Alternative variance   | \\(E[X^2]-(E[X])^2\\)              |
| Standard deviation     | \\(\sqrt{\operatorname{Var}(X)}\\) |
| Linearity              | \\(E[aX+bY]=aE[X]+bE[Y]\\)         |

## B. Covariance and correlation

| Concept                | Formula                                                                    |
| ---------------------- | -------------------------------------------------------------------------- |
| Covariance             | \\(E[XY]-E[X]E[Y]\\)                                                       |
| Correlation            | \\(\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}\\)                     |
| Variance of sum        | \\(\operatorname{Var}(X)+\operatorname{Var}(Y)+2\operatorname{Cov}(X,Y)\\) |
| Variance of difference | \\(\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y)\\) |

## C. Common distributions

| Distribution | Mean            | Variance          |
| ------------ | --------------- | ----------------- |
| Binomial     | \\(np\\)        | \\(np(1-p)\\)     |
| Poisson      | \\(\lambda\\)   | \\(\lambda\\)     |
| Uniform      | \\((a+b)/2\\)   | \\((b-a)^2/12\\)  |
| Exponential  | \\(1/\lambda\\) | \\(1/\lambda^2\\) |
| Normal       | \\(\mu\\)       | \\(\sigma^2\\)    |

## D. Other important formulas

| Concept                 | Formula                                                      |
| ----------------------- | ------------------------------------------------------------ |
| Expectation of vector   | \\(E[X]=(E[X_1],\ldots,E[X_k])'\\)                           |
| Linear transformation   | \\(E[a+BX]=a+BE[X]\\)                                        |
| Covariance matrix       | \\(E[(X-\mu)(X-\mu)']\\)                                     |
| Quantile                | \\(q\_\alpha=F^{-1}(\alpha)\\), for continuous distributions |
| Mean absolute deviation | \\(E[\|X-m\|]\\)                                             |
| Squared deviation       | \\(E[(X-\mu)^2]\\)                                           |

# 17. Test your understanding

Before moving to the next chapter, try these questions. They cover the main concepts from your lecture.

Probability Theory – Practice

8/8 answered

1\. A fair dice is rolled. What is its expected value?

3

3.5

4

6

Correct

E[X]=(1+2+3+4+5+6)/6=3.5.

2\. If E[X] = 5 and E[Y] = 10, what is E[X+Y]?

5

10

15

50

Correct

Linearity gives E[X+Y]=E[X]+E[Y]=15. Independence is not needed.

3\. What does variance measure?

Average value

Spread of values around the mean

Maximum value

Probability of an event

Correct

Variance measures how far values are spread around their expected value.

4\. If X and Y are independent, what is Cov(X,Y)?

1

-1

0

Always positive

Correct

Independent variables with finite second moments have zero covariance.

5\. Can uncorrelated variables be dependent?

Yes

No

Correct

Yes. Zero covariance does not generally imply independence.

6\. If Var(X)=4, what is Var(3X)?

12

7

36

16

Correct

Var(3X)=3² × 4 = 36.

7\. For a normal distribution N(70,100), what is the standard deviation?

100

70

10

5

Correct

The second parameter is variance, so standard deviation is √100=10.

8\. Which measure minimizes expected absolute deviation?

Mean

Median

Variance

Standard deviation

Incorrect – Answer: Median

The median minimizes E[|X-x|].

# Your score: 7/8

Try again

## My recommendation for studying this chapter

Study in this order:

1. Expectation – understand the meaning and calculation.
2. Variance and standard deviation – practise numerical problems.
3. Independence and product spaces – understand the theory.
4. Covariance and correlation – practise calculations.
5. Variance-covariance formula – very important for exercises.
6. Common distributions – memorize the formulas.
7. Random vectors and covariance matrices – practise matrix calculations.
8. Quantiles and median – understand definitions and examples.

One important tip: Don't try to memorize every mathematical definition immediately. First understand what the concept measures, then learn the formula, and finally solve numerical problems.

The goal is to understand why a formula works, not just remember it.